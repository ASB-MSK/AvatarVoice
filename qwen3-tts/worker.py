#!/usr/bin/env python
"""Qwen3-TTS worker (MLX) — stdin JSON lines in, wav path answers out.

Protocol (deliberately identical to the kokoro-ru worker so MultiTTS engines
stay symmetric):
  in : {"id": N, "text": "...", "voice": "vivian"}   one phrase per line
  out: {"id": N, "path": "/tmp/qwen3tts-*.wav", "ms": 1234}
  out: {"id": N, "error": "..."}
  in : {"cmd": "quit"}
  out: {"event": "ready", "load_ms": ..., "voices": [...]}

Runs under ~/.avatarvoice/ttstest/.venv (that is where mlx_audio is installed);
the app venv stays untouched. Weights come from the HF cache and load once —
the engine respawns a dead worker automatically.

Голоса: пресеты CustomVoice — модель грузится синхронно до ready. Клоны
описаны в CLONES: у каждого свой эталон (ref/text) в ~/.avatarvoice/voice-clones
и свой движок — "cb" (Chatterbox v3, параметр exagg) или "q3" (Qwen3 Base
voice-clone по ref_audio+ref_text). Модель движка грузится лениво в основном
потоке при первой фразе клона (mlx привязывает Metal-стримы к потоку загрузки).
Аса: clone_cb / clone_cb25 / clone_q3. Алина (клон по разрешению владельца
сгенерированного видео): clone_evcb / clone_evq3 (ref_evrika.* — их файлы).
"""
import json
import os
import sys
import tempfile
import time
import wave

import numpy as np

MODEL = os.environ.get(
    "AF_QWEN3_MODEL",
    "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-4bit")
BASE_MODEL = os.environ.get(
    "AF_QWEN3_BASE_MODEL",
    "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-4bit")
CB_MODEL_ID = os.environ.get(
    "AF_CHATTERBOX_MODEL",
    "mlx-community/chatterbox-multilingual-v3")
SR = 24000

CLONE_DIR = os.path.expanduser("~/.avatarvoice/voice-clones")

# id -> движок, эталон и его текстовая расшифровка (нужна только для q3),
# exagg — интонационная живость Chatterbox (0.0 спокойнее, выше — экспрессивнее).
CLONES = {
    "clone_cb":   {"engine": "cb", "exagg": 0.0,
                   "ref": "ref_clip.wav", "text": "ref_text.txt"},
    "clone_cb25": {"engine": "cb", "exagg": 0.25,
                   "ref": "ref_clip.wav", "text": "ref_text.txt"},
    "clone_q3":   {"engine": "q3",
                   "ref": "ref_clip.wav", "text": "ref_text.txt"},
    "clone_evcb": {"engine": "cb", "exagg": 0.25,
                   "ref": "ref_evrika.wav", "text": "ref_evrika.txt"},
    "clone_evq3": {"engine": "q3",
                   "ref": "ref_evrika.wav", "text": "ref_evrika.txt"},
}


def load_ref(spec):
    ref = os.path.join(CLONE_DIR, spec["ref"])
    if not os.path.exists(ref):
        return None
    text = ""
    tf = os.path.join(CLONE_DIR, spec.get("text", ""))
    if spec["engine"] == "q3":
        try:
            with open(tf, encoding="utf-8") as f:
                text = f.read().strip()
        except OSError:
            text = ""
    return ref, text


def save_wav(audio, sr=SR):
    audio = np.asarray(audio).reshape(-1)
    if audio.size == 0:
        return None
    if audio.dtype in (np.float32, np.float64):
        peak = float(np.max(np.abs(audio)))
        if peak > 1.0:
            audio = audio / peak
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    else:
        pcm = audio.astype(np.int16)
    fd, path = tempfile.mkstemp(prefix="qwen3tts-", suffix=".wav")
    os.close(fd)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def main():
    from mlx_audio.tts.utils import load_model
    t0 = time.time()
    model = load_model(MODEL)
    voices = sorted(str(v) for v in model.get_supported_speakers())

    clone_state = {"cb": None, "base": None}  # None = не грузилась, "err" = не вышло

    def get_clone(key):
        """Ленивая загрузка В ОСНОВНОМ потоке: mlx-модели привязываются к
        потоку, в котором загружены (Stream(gpu) иначе отсутствует)."""
        if clone_state[key] == "err":
            raise RuntimeError(f"модель клона {key} не загрузилась")
        if clone_state[key] is None:
            t = time.time()
            mid = CB_MODEL_ID if key == "cb" else BASE_MODEL
            try:
                clone_state[key] = load_model(mid)
            except Exception as e:  # noqa: BLE001
                clone_state[key] = "err"
                raise RuntimeError(f"модель клона {key}: {type(e).__name__}: {e}")
            print(f"clone model {key} loaded in {time.time() - t:.1f}s",
                  file=sys.stderr, flush=True)
        return clone_state[key]

    def synth_stream(m, text, voice=None, ref=None):
        """voice=None — Base-клон по ref=(путь, текст), иначе пресет."""
        kwargs = dict(text=text, lang_code="russian", stream=True,
                      streaming_interval=2.0)
        if voice is not None:
            kwargs["voice"] = voice
        else:
            kwargs.update(ref_audio=ref[0], ref_text=ref[1])
        parts = []
        for r in m.generate(**kwargs):
            a = getattr(r, "audio", None)
            if a is None:
                continue
            a = np.asarray(a)
            if a.size:
                parts.append(a.reshape(-1))
        if not parts:
            raise RuntimeError("empty audio from qwen3-tts")
        return save_wav(np.concatenate(parts))

    def synth_chatterbox(m, text, exagg, ref_audio):
        parts, sr = [], SR
        for r in m.generate(text=text, ref_audio=ref_audio, lang_code="ru",
                            exaggeration=exagg, cfg_weight=0.5,
                            temperature=0.5):
            a = getattr(r, "audio", None)
            if a is None:
                continue
            a = np.asarray(a)
            if a.size:
                parts.append(a.reshape(-1))
            sr = int(getattr(r, "sample_rate", sr))
        if not parts:
            raise RuntimeError("empty audio from chatterbox")
        return save_wav(np.concatenate(parts), sr)

    out_voices = list(voices)
    for vid, spec in CLONES.items():
        if load_ref(spec):
            out_voices.append(vid)
    print(json.dumps({"event": "ready",
                      "load_ms": int((time.time() - t0) * 1000),
                      "voices": out_voices}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        if msg.get("cmd") == "quit":
            break
        rid = msg.get("id")
        text = str(msg.get("text") or "").strip()
        voice = str(msg.get("voice") or "vivian")
        t0 = time.time()
        try:
            if not text:
                raise ValueError("пустой текст")
            if voice in CLONES:
                spec = CLONES[voice]
                ref = load_ref(spec)
                if not ref:
                    raise RuntimeError(f"нет эталона для {voice}")
                if spec["engine"] == "cb":
                    path = synth_chatterbox(
                        get_clone("cb"), text, spec["exagg"], ref[0])
                else:
                    path = synth_stream(get_clone("base"), text, ref=ref)
            else:
                if voice not in voices:
                    m = {v.lower(): v for v in voices}
                    voice = m.get(voice.lower(),
                                  voices[0] if voices else voice)
                path = synth_stream(model, text, voice)
            if not path:
                raise RuntimeError("worker вернул пустой путь")
            print(json.dumps({"id": rid, "path": path,
                              "ms": int((time.time() - t0) * 1000)}),
                  flush=True)
        except Exception as e:
            print(json.dumps({"id": rid,
                              "error": f"{type(e).__name__}: {e}"}),
                  flush=True)
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
