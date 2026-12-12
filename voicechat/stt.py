"""
STT worker — faster-whisper distil-large-v3 wrapped as an asyncio-callable.

Runs on a dedicated single-threaded executor so ctranslate2's state is not
shared across threads (CT2 is not thread-safe for concurrent `encode` calls).

Also sets LD_LIBRARY_PATH to our venv's pip-installed CUDA 12 libs because
ctranslate2 is built against CUDA 12 and we have CUDA 13 on the system.

Usage:
    stt = WhisperSTT()
    text = await stt.transcribe(audio_f32_16k)

For parity with the Mac/MLX backend (which runs Parakeet-TDT-0.6b-v2 via
parakeet-mlx), the CUDA server can opt into the same weights via the
onnxruntime-based `ParakeetSTT` below. Enable with `AF_STT=parakeet`.
Parakeet loads in ~2 s (vs Whisper's ~15 s) and emits streaming-friendly
RNN-T output — it's a startup + latency win.

Historical: an earlier attempt to use NVIDIA Parakeet via NeMo crashed the
CUDA-graph decoder with an illegal-memory-access on the second transcribe()
call after any empty_cache() (NeMo issue #16325, open PR #16330). The
onnx-asr + onnxruntime-gpu path sidesteps that entirely.

On Apple Silicon (AF_BACKEND=mlx) the server uses `ParakeetMLXSTT` instead: the same
Parakeet-TDT-0.6b-v2 weights on MLX via parakeet-mlx (8-bit encoder), as in macvoice.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_venv = _ROOT / ".venv/lib/python3.11/site-packages"
import ctypes


def _preload_whisper_cuda_libs():
    """Preload the venv's CUDA 12 cuBLAS + cuDNN via ctypes so ctranslate2's
    dlopen finds them in-process (setting os.environ['LD_LIBRARY_PATH'] here
    is a no-op — ld.so only reads the env at process start). Called from
    WhisperSTT.__init__ rather than module-load time so the cuBLAS 12 symbol
    isn't force-loaded for every process — onnxruntime-gpu (ParakeetSTT)
    also needs libcublas.so.12 but sets up its init differently."""
    for _p in [_venv / "nvidia/cublas/lib/libcublas.so.12",
               _venv / "nvidia/cudnn/lib/libcudnn.so.9"]:
        if _p.exists():
            ctypes.CDLL(str(_p), mode=ctypes.RTLD_GLOBAL)


def _preload_parakeet_cuda_libs():
    """Preload the venv's CUDA 12 cuBLAS, cuBLAS-Lt, and cuDNN 9 via ctypes
    so onnxruntime-gpu's dlopen finds them in-process. Without this, the
    first MatMul inside the Parakeet preprocessor session fails with
    `CUBLAS failure 1: the library was not initialized` because
    onnxruntime 1.32 was built against CUDA 12 cuBLAS but torch 2.11 ships
    CUDA 13 cuBLAS as its default — the dynamic loader resolves to the
    wrong version. Preloading the venv's cuBLAS-12 (torch-installed as a
    dependency) via RTLD_GLOBAL puts its symbols in the global namespace
    before ORT dlopen-s its CUDA execution provider library."""
    for _p in [_venv / "nvidia/cublas/lib/libcublasLt.so.12",
               _venv / "nvidia/cublas/lib/libcublas.so.12",
               _venv / "nvidia/cudnn/lib/libcudnn.so.9"]:
        if _p.exists():
            ctypes.CDLL(str(_p), mode=ctypes.RTLD_GLOBAL)

log = logging.getLogger("af-stt")

# --- Whisper hallucination boilerplate ---------------------------------------
# Whisper (large-v3 family) was trained on subtitled YouTube videos. On TV
# audio, music or background voices it "transcribes" credit/outro lines that
# were never spoken (observed in prod: 'Субтитры создавал DimaTorzok',
# '¡Suscríbete al canal!'). The silence-based guard (hallucination_silence_
# threshold) cannot catch these because the clip contains real sound.
# When the WHOLE transcript matches one of these boilerplate patterns it is
# dropped to "" — server.py already treats empty text as "no utterance" and
# stays silent.
_HALLUCINATION_RE = re.compile(
    r"^\s*("
    r"субтитры[^.!?]{0,40}"                       # Субтитры сделал/создавал/синхронизировал ...
    r"|dima\s*torzok"
    r"|¡?\s*suscr[ií]b(?:ete|ibe)\b.{0,40}"       # ¡Suscríbete al canal!
    r"|подписыв(?:ай|ай)тесь\s+на\s+канал.{0,30}"
    r"|ставь(?:те)?\s+лайк.{0,30}"
    r"|спасибо\s+за\s+просмотр.{0,30}"
    r"|переведено\s+сервисом.{0,40}"
    r"|subtitles?\s+(?:by|done).{0,40}"
    r")\s*[.!?]*\s*$",
    re.IGNORECASE,
)


def strip_hallucinations(text: str) -> str:
    """Return '' when the transcript is a known Whisper boilerplate hallucination."""
    if text and _HALLUCINATION_RE.match(text):
        log.info(f"stt: dropped hallucination {text!r}")
        return ""
    return text


class WhisperSTT:
    def __init__(self, model_id: str = "distil-large-v3", device: str = "cuda:0",
                 compute_type: str = "int8_float16"):
        _preload_whisper_cuda_libs()
        from faster_whisper import WhisperModel
        log.info(f"loading {model_id} on {device}/{compute_type}")
        t0 = time.perf_counter()
        # ctranslate2 wants device='cuda' and device_index for the GPU number
        if device.startswith("cuda:"):
            device_index = int(device.split(":")[1])
            self._model = WhisperModel(model_id, device="cuda",
                                        device_index=device_index,
                                        compute_type=compute_type)
        else:
            self._model = WhisperModel(model_id, device=device, compute_type=compute_type)
        log.info(f"loaded in {time.perf_counter()-t0:.2f}s")
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="af-stt")

    def _blocking_transcribe(self, audio: np.ndarray, language: str = "en") -> str:
        t0 = time.perf_counter()
        segs, info = self._model.transcribe(
            audio, language=language, beam_size=1, vad_filter=False,
        )
        text = "".join(s.text for s in segs).strip()
        dt = (time.perf_counter() - t0) * 1000
        log.info(f"stt: {audio.shape[0]/16000:.2f}s audio -> {dt:.1f}ms  text={text!r}")
        return strip_hallucinations(text)

    async def transcribe(self, audio: np.ndarray, language: str = "en") -> str:
        """Audio: f32 PCM mono at 16 kHz."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._blocking_transcribe, audio, language)


class ParakeetSTT:
    """Parakeet-TDT-0.6b-v2 via onnx-asr + onnxruntime-gpu.

    Same interface as WhisperSTT (`await stt.transcribe(audio_f32_16k)`).
    Loads in ~2 s (vs Whisper's ~15 s). Transcription latency on a 2 s
    clip is ~100-150 ms. Uses the same weights as the Mac/MLX backend.

    Requires: onnx-asr[gpu,hub]. Required CUDA libraries (cuBLAS 12 +
    cuDNN 9) are preloaded from the project venv at init time — no
    LD_LIBRARY_PATH gymnastics needed by the user.
    """
    DEFAULT_MODEL_ID = "nemo-parakeet-tdt-0.6b-v2"

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "cuda:0"):
        _preload_parakeet_cuda_libs()
        import onnx_asr
        log.info(f"loading {model_id} (onnx-asr) on {device}")
        t0 = time.perf_counter()
        # Let onnx-asr pick the provider — it enumerates installed onnxruntime
        # providers and uses CUDA when onnxruntime-gpu is installed. Passing
        # providers=[("CUDAExecutionProvider", {"device_id": N}), ...]
        # explicitly caused onnxruntime 1.32 to reject CUDA and silently fall
        # back to CPU. Control the GPU with CUDA_VISIBLE_DEVICES instead.
        self._model = onnx_asr.load_model(model_id)
        log.info(f"loaded in {time.perf_counter() - t0:.2f}s")
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="af-stt-parakeet")

    def _blocking_transcribe(self, audio: np.ndarray, language: str = "en") -> str:
        t0 = time.perf_counter()
        # onnx-asr accepts a float32 waveform at 16 kHz directly; language is
        # ignored (the TDT v2 model is English-only; v3 is multilingual).
        text = self._model.recognize(audio, sample_rate=16000).strip()
        dt = (time.perf_counter() - t0) * 1000
        log.info(f"stt: {audio.shape[0] / 16000:.2f}s audio -> {dt:.1f}ms  text={text!r}")
        return strip_hallucinations(text)

    async def transcribe(self, audio: np.ndarray, language: str = "en") -> str:
        """Audio: f32 PCM mono at 16 kHz."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, self._blocking_transcribe, audio, language)



class ParakeetMLXSTT:
    """Parakeet TDT 0.6B v2 on MLX (Apple Silicon), 8-bit encoder — the
    macvoice configuration. Same async API as WhisperSTT.

    ~45-100 ms for 2-7 s utterances on an M5 (vs ~350-450 ms for Whisper
    large-v3-turbo on MLX), ~1.1 GB. English only (`language` is ignored).

    MLX streams are thread-local, so the model is loaded and run on one
    dedicated executor thread. Used by the Apple Silicon backend (AF_BACKEND=mlx).
    """
    REPO = "johnrobinsn/parakeet-tdt-0.6b-v2-mlx-q8"
    REVISION = "aad991e02731e67298700cf1f2b86ddaa45dd18c"

    def __init__(self, repo: str = REPO, revision: str | None = REVISION):
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="af-stt")
        log.info(f"loading Parakeet ({repo})")
        t0 = time.perf_counter()
        self._model = self._executor.submit(self._load, repo, revision).result()
        log.info(f"loaded in {time.perf_counter()-t0:.2f}s")

    @staticmethod
    def _load(repo: str, revision: str | None):
        import json
        import mlx.core as mx
        import mlx.nn as nn
        from huggingface_hub import hf_hub_download
        from parakeet_mlx.utils import from_config
        cfg, weights = (hf_hub_download(repo, f, revision=revision)
                        for f in ("config.json", "model.safetensors"))
        with open(cfg) as f:
            model = from_config(json.load(f))
        # Quantize the freshly built encoder first so it has the saved
        # weights' shapes; its random init is lazy and never computed.
        nn.quantize(model.encoder, group_size=64, bits=8)
        model.load_weights(weights)
        mx.eval(model.parameters())
        # Warm-up: the first transcription builds the Metal kernels and takes ~1.2 s
        # (vs ~0.1 s after), which would delay the first reply of every session.
        from parakeet_mlx.audio import get_logmel
        noise = np.random.default_rng(0).standard_normal(32000).astype(np.float32) * 0.01
        model.generate(get_logmel(mx.array(noise), model.preprocessor_config))
        return model

    def _blocking_transcribe(self, audio: np.ndarray, language: str = "en") -> str:
        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel
        t0 = time.perf_counter()
        mel = get_logmel(mx.array(np.asarray(audio, dtype=np.float32)), self._model.preprocessor_config)
        results = self._model.generate(mel)
        text = results[0].text.strip() if results else ""
        dt = (time.perf_counter() - t0) * 1000
        log.info(f"stt: {audio.shape[0]/16000:.2f}s audio -> {dt:.1f}ms  text={text!r}")
        return strip_hallucinations(text)

    async def transcribe(self, audio: np.ndarray, language: str = "en") -> str:
        """Audio: f32 PCM mono at 16 kHz."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, self._blocking_transcribe, audio, language)


class WhisperMLXSTT:
    """Multilingual STT on Apple Silicon: mlx-whisper large-v3-turbo.

    Same interface as WhisperSTT/ParakeetSTT, but language is auto-detected
    (language=None). `last_language` keeps the detected ISO code of the most
    recent utterance so the caller can pick a matching TTS voice.
    """

    def __init__(self, repo: str = "mlx-community/whisper-large-v3-turbo"):
        import mlx_whisper  # noqa: F401  (fail fast if not installed)
        log.info(f"loading {repo} (mlx-whisper)")
        t0 = time.perf_counter()
        self._repo = repo
        self.last_language: str | None = None
        # AF_STT_LANG pins the ASR language. Per-utterance auto-detection keeps
        # misreading short Russian phrases as English, so the default is "ru";
        # set AF_STT_LANG=auto to restore detection.
        _lang = (os.environ.get("AF_STT_LANG") or "ru").strip().lower()
        self.language: str | None = None if _lang in ("", "auto", "none") else _lang
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="af-stt")
        # warm the weights so the first real utterance isn't a 40 s download/load
        import mlx.core as mx
        mlx_whisper.transcribe(
            np.zeros(16000, dtype=np.float32), path_or_hf_repo=repo,
            word_timestamps=False, condition_on_previous_text=False,
            language="en",
        )
        log.info(f"loaded in {time.perf_counter()-t0:.2f}s")

    def _blocking_transcribe(self, audio: np.ndarray, language: str | None = None) -> str:
        import mlx_whisper
        t0 = time.perf_counter()
        audio = np.asarray(audio, dtype=np.float32)
        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self._repo,
            language=language or self.language,   # None = auto-detect
            word_timestamps=False,
            condition_on_previous_text=False,
            # whisper's own anti-hallucination knob: with >=0.6 s of detected
            # silence inside the segment, skip decoding it as speech
            hallucination_silence_threshold=0.6,
        )
        text = (result.get("text") or "").strip()
        self.last_language = result.get("language") or self.last_language
        dt = (time.perf_counter() - t0) * 1000
        log.info(f"stt: {audio.shape[0]/16000:.2f}s audio -> {dt:.1f}ms  "
                 f"lang={self.last_language}  text={text!r}")
        return strip_hallucinations(text)

    async def transcribe(self, audio: np.ndarray, language: str | None = None) -> str:
        """Audio: f32 PCM mono at 16 kHz. language=None -> auto-detect."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, self._blocking_transcribe, audio, language)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import librosa
    async def main():
        stt = WhisperSTT()
        wav, _ = librosa.load(str(_ROOT / "data/user.wav"), sr=16000, mono=True)
        for i, (s, e) in enumerate([(0, 6.78), (6.9, 11.2)]):
            seg = wav[int(s*16000):int(e*16000)]
            t = await stt.transcribe(seg)
            print(f"turn {i}: {t!r}")
    asyncio.run(main())
