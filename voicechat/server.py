"""
Voice-chat demo WebRTC server — full session wiring (Step 9f/9g).

One session at a time (v1). On POST /offer:
  - Accept browser mic+webcam tracks → ring buffers
  - Start VAD/turn-detect task on mic ring
  - Start avatar worker thread (uses the FaceCropper & AvatarForcing singletons)
  - Mount outbound tracks: avatar video (from worker queue) + avatar audio (from pcm ring)
  - On turn-complete: run STT → reply_pipeline(LLM→Phonon→wav2vec→rings)
  - On start-of-speech while reply in flight: cancel reply_task (barge-in)

Usage:
    source .venv/bin/activate
    CUDA_VISIBLE_DEVICES=1 python voicechat/server.py --port 8082
Then open http://<host>:8082 in a browser.
"""
from __future__ import annotations

import os, sys, asyncio, time, logging, argparse, threading, queue, ctypes, json
from pathlib import Path
from fractions import Fraction

ROOT = Path(__file__).resolve().parent.parent
# Upstream AvatarForcing code is vendored as a git submodule. We insert its
# path so the `inference` and `models.avatarforcing.*` imports below resolve
# against the submodule's checkout.
AF_ROOT = ROOT / "avatarforcing"
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / ".inductor_cache"))
# Expandable segments — tolerates the per-specialization VRAM allocations that
# dynamo retains across recompiles. Without this we OOM after ~15 blocks.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Preload CUDA 12 libs for faster-whisper (ctranslate2 is CUDA-12-built)
_venv = ROOT / ".venv/lib/python3.11/site-packages"
for _p in [_venv / "nvidia/cublas/lib/libcublas.so.12",
           _venv / "nvidia/cudnn/lib/libcudnn.so.9"]:
    if _p.exists():
        try: ctypes.CDLL(str(_p), mode=ctypes.RTLD_GLOBAL)
        except OSError: pass

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(AF_ROOT))   # upstream AvatarForcing (inference.py, models/)

import av
import numpy as np
import torch
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, MediaStreamTrack, VideoStreamTrack, RTCConfiguration
from aiortc.mediastreams import MediaStreamError
from scipy import signal as _scipy_signal
from omegaconf import OmegaConf

from inference import InferenceAgent
from voicechat.rings import AudioRing, VideoRing, FeatureRing
from voicechat.face_crop import FaceCropper
from voicechat.vad import VADWorker, TurnDetectorConfig
from voicechat.denoise import MicDenoiser, get_engine as denoise_prewarm
from voicechat.stt import WhisperSTT, ParakeetSTT, WhisperMLXSTT
from voicechat.llm import VLLMClient
from voicechat.tts import PhononTTS, MultiTTS, resample_24k_to_48k
from voicechat.reply_pipeline import reply_pipeline
from voicechat.avatar_worker import AvatarWorker

# Inference backend: "torch" (CUDA, the original path) or "mlx" (Apple Silicon:
# MLX flow transformer + torch-MPS decoder, Parakeet STT, mlx_lm.server LLM).
# "tinygrad" (every model on tinygrad, in separate service processes) is opt-in only:
# it's never a default, and is started by `python -m tinygrad_backend.launch`.
BACKEND = os.environ.get("AF_BACKEND", "mlx" if sys.platform == "darwin" else "torch")

# Log to logs/server.log, truncated fresh on every server start. We set up
# the FileHandler explicitly (no basicConfig StreamHandler) so that launchers
# which do "2>&1 > logs/server.log" don't double-log each line.
_LOG_FMT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
_LOG_DIR.mkdir(exist_ok=True)
_file_handler = logging.FileHandler(_LOG_DIR / "server.log", mode="w")
_file_handler.setFormatter(logging.Formatter(_LOG_FMT))
_root = logging.getLogger()
_root.setLevel(logging.INFO)
_root.addHandler(_file_handler)
log = logging.getLogger("af-voice")


# ---------- Shared singletons (loaded once per process) ----------
AGENT: "InferenceAgent" = None          # AvatarForcing
STT: WhisperSTT = None
LLM: VLLMClient = None
TTS: PhononTTS = None
FACE_CROPPER: FaceCropper = None
AVATAR_REF_TENSOR: torch.Tensor = None  # [1, 3, 512, 512], preprocessed
AVATAR_WORKER: AvatarWorker = None      # persistent worker thread


def _extend_rope_tables(flow_transformer, new_max_len: int = 65536):
    """Extend RoPE freqs_cis tables so long continuous sessions don't overflow."""
    from models.avatarforcing.flow_transformer import precompute_freqs_cis
    replaced = 0
    for name, mod in flow_transformer.named_modules():
        if "freqs_cis" in getattr(mod, "_buffers", {}):
            old = mod._buffers["freqs_cis"]
            # Post real-valued rewrite: freqs_cis is [end, head_dim]. Previously
            # it was complex [end, head_dim/2]; handle either for safety.
            head_dim = old.shape[-1] * 2 if old.is_complex() else old.shape[-1]
            new_table = precompute_freqs_cis(head_dim, new_max_len).to(old.device)
            mod.register_buffer("freqs_cis", new_table, persistent=False)
            replaced += 1
    return replaced


def _load_opt():
    class Opt: pass
    opt = Opt()
    cfg = OmegaConf.load(str(AF_ROOT / "configs/inference.yaml"))
    for k, v in cfg.items(): setattr(opt, k, v)
    opt.infer_config = str(AF_ROOT / "configs/inference.yaml")
    opt.wav2vec_model_path = str(AF_ROOT / opt.wav2vec_model_path)
    opt.pretrained_dir = str(AF_ROOT / opt.pretrained_dir)
    return opt


def _preprocess_avatar(path) -> torch.Tensor:
    sample = AGENT.data_processor.preprocess(
        avatar_ref_path   = str(path),
        avatar_audio_path = str(AF_ROOT / "data/avatar.wav"),
        user_audio_path   = str(AF_ROOT / "data/user.wav"),
        user_video_path   = str(AF_ROOT / "data/user/"),
    )
    return sample["avatar_ref"]


def init_singletons_mlx(avatar_ref_path: str = None):
    """Apple-Silicon singletons: MLX avatar worker, Parakeet STT, Phonon TTS,
    and an OpenAI-compatible LLM client (mlx_lm.server by default)."""
    global AGENT, STT, LLM, TTS, FACE_CROPPER, AVATAR_REF_TENSOR, AVATAR_WORKER
    import types
    import inference
    from voicechat.stt import ParakeetMLXSTT
    from voicechat.avatar_worker_mlx import MLXAvatarWorker

    opt = _load_opt()
    # DataProcessor (portrait face-detect + crop) builds face_alignment with
    # its default device, CUDA. Build it on the CPU instead; it only runs at
    # startup and on /set-avatar.
    fa_cls = inference.face_alignment.FaceAlignment
    inference.face_alignment.FaceAlignment = lambda *a, **k: fa_cls(*a, **{**k, "device": "cpu"})
    try:
        dp = inference.DataProcessor(opt)
    finally:
        inference.face_alignment.FaceAlignment = fa_cls
    AGENT = types.SimpleNamespace(data_processor=dp, G=None)
    FACE_CROPPER = None

    log.info("loading Whisper large-v3-turbo STT (MLX, multilingual)")
    STT = WhisperMLXSTT()
    log.info("loading Phonon (en) + Piper (ru) TTS")
    TTS = MultiTTS()
    TTS.set_gender(CURRENT_AVATAR.get("gender", "female"))
    if hasattr(TTS, "set_ru_voice"):
        TTS.set_ru_voice(CURRENT_AVATAR.get("voice"))
    log.info("creating LLM client")
    LLM = VLLMClient(model=os.environ.get("AF_LLM_MODEL", "mlx-community/Qwen3-4B-Instruct-2507-4bit"),
                     base_url=os.environ.get("AF_LLM_BASE_URL", "http://localhost:8000/v1"))
    LLM.warmup()
    _apply_prompt()
    LLM.reset()
    # Долговременная память аватара с автосжатием (аналог памяти Hermes-агента):
    # ходы диалога копятся в буфере и уплотняются моделью в блок заметок с жёстким
    # лимитом; блок добавляется к системному промпту каждого ответа.
    global MEM
    from voicechat.memstore import AvatarMemory
    MEM = AvatarMemory(LLM)
    MEM.set_avatar(CURRENT_AVATAR["id"])
    LLM.memory_text = MEM.text
    LLM.on_turn = MEM.observe
    log.info(f"LLM ready, persona={CURRENT_AVATAR['name']}")

    ref_path = avatar_ref_path or str(ROOT / "data" / CURRENT_AVATAR["file"])
    log.info(f"preprocessing avatar ref: {ref_path}")
    AVATAR_REF_TENSOR = _preprocess_avatar(ref_path)

    log.info("starting persistent avatar worker (mlx; warmup will run now)")
    AVATAR_WORKER = MLXAvatarWorker(avatar_ref_tensor=AVATAR_REF_TENSOR)
    AVATAR_WORKER.start()
    AVATAR_WORKER._warmup_done.wait()
    if AVATAR_WORKER.pipe is None:
        raise RuntimeError("MLX avatar worker failed to warm up (see log)")
    log.info("avatar worker ready")
    _preload_avatar_tensors()


def init_singletons_tinygrad(avatar_ref_path: str = None):
    """tinygrad singletons (AF_BACKEND=tinygrad): clients for the tinygrad model services and
    tinygrad's own LLM server. See tinygrad_backend/README.md."""
    global AGENT, STT, LLM, TTS, FACE_CROPPER, AVATAR_REF_TENSOR, AVATAR_WORKER
    from tinygrad_backend import app as tg
    AGENT, STT, TTS = tg.connect()
    FACE_CROPPER = None
    LLM = VLLMClient(model=os.environ.get("AF_LLM_MODEL", "qwen3-4b"),
                     base_url=os.environ.get("AF_LLM_BASE_URL", "http://localhost:8000/v1"))
    LLM.warmup()
    ref_path = avatar_ref_path or str(ROOT / "data/rumi.jpg")
    AVATAR_REF_TENSOR = _preprocess_avatar(ref_path)
    AVATAR_WORKER = tg.avatar_worker(AVATAR_REF_TENSOR)
    AVATAR_WORKER.start()
    AVATAR_WORKER._warmup_done.wait()
    if AVATAR_WORKER.pipe is None:
        raise RuntimeError("tinygrad avatar worker failed to warm up (see log)")
    log.info("avatar worker ready")
    _preload_avatar_tensors()


def init_singletons(avatar_ref_path: str = None, single_gpu: bool = False):
    global AGENT, STT, LLM, TTS, FACE_CROPPER, AVATAR_REF_TENSOR
    if AGENT is not None:
        return
    if BACKEND == "mlx":
        return init_singletons_mlx(avatar_ref_path)
    if BACKEND == "tinygrad":
        return init_singletons_tinygrad(avatar_ref_path)

    # Load Parakeet STT FIRST so onnxruntime-gpu creates its CUDA/cuBLAS
    # context on a clean device. If torch initializes CUDA first, ORT's
    # first cuBLAS MatMul fails with "the library was not initialized".
    # We also warm it with a tiny dummy transcribe so cuBLAS is fully set up
    # before torch builds its parallel state. Whisper doesn't have this
    # issue (ctranslate2 uses a different path) so it stays after avatar.
    stt_backend = os.environ.get("AF_STT", "parakeet").lower()
    if stt_backend == "parakeet":
        log.info("loading Parakeet STT (before AvatarForcing to grab cuBLAS first)")
        STT = ParakeetSTT(device="cuda:0")
        try:
            import numpy as _np
            _warm = _np.zeros(int(0.5 * 16000), dtype=_np.float32)
            STT._blocking_transcribe(_warm)   # warms cuBLAS
            log.info("Parakeet STT warmed")
        except Exception as e:
            log.exception(f"Parakeet warmup failed: {e}")

    log.info("loading AvatarForcing")
    class Opt: pass
    opt = Opt()
    cfg = OmegaConf.load(str(AF_ROOT / "configs/inference.yaml"))
    for k, v in cfg.items(): setattr(opt, k, v)
    opt.infer_config = str(AF_ROOT / "configs/inference.yaml")
    opt.mae_ckpt_path = str(AF_ROOT / "pretrained_dir/motion_autoencoder.pth")
    opt.ckpt_path = str(AF_ROOT / "pretrained_dir/flow_transformer.pth")
    # Config file has these as relative paths assuming CWD == AvatarForcing
    # repo root; the submodule layout breaks that assumption, so re-root them.
    opt.wav2vec_model_path = str(AF_ROOT / opt.wav2vec_model_path)
    opt.pretrained_dir = str(AF_ROOT / opt.pretrained_dir)
    # GPU layout:
    #   single (default — or if only 1 card is visible, or AF_SINGLE_GPU=1):
    #     - cuda:0 = AvatarForcing + STT + FaceCropper (shares with vLLM)
    #   dual (opt-in via --dual-gpu or AF_SINGLE_GPU=0):
    #     - cuda:1 = AvatarForcing (GPU-heavy, isolated for throughput)
    #     - cuda:0 = STT, FaceCropper, vLLM (external process)
    import torch as _torch
    force_single = single_gpu or os.environ.get("AF_SINGLE_GPU", "0") == "1"
    if force_single or _torch.cuda.device_count() < 2:
        if force_single and _torch.cuda.device_count() >= 2:
            log.info("single-GPU mode forced — avatar + aux on cuda:0 (second card unused)")
        elif _torch.cuda.device_count() < 2:
            log.warning(f"only {_torch.cuda.device_count()} GPU visible — avatar + aux will share it")
        opt.rank = 0
        aux_device = "cuda:0" if _torch.cuda.device_count() >= 2 else "cuda"
    else:
        opt.rank = 1
        aux_device = "cuda:0"
    opt.ngpus = 1
    opt.result_dir = str(ROOT / "results/voicechat")
    opt.compile = True
    opt.warmup = 0
    os.makedirs(opt.result_dir, exist_ok=True)
    log.info(f"AvatarForcing on cuda:{opt.rank}")
    AGENT = InferenceAgent(opt)
    n = _extend_rope_tables(AGENT.G.flow_transformer, 65536)
    log.info(f"extended {n} RoPE tables to max_seq_len=65536")

    # FaceCropper intentionally disabled: with u_cfg_scale=0 the user-motion
    # CFG branch is zeroed out, so the webcam signal never affects the
    # avatar. Keeping cuda:0 free of concurrent GPU work with the cuda:1
    # worker also seems to eliminate the lingering CUDA illegal-memory-
    # access race. Re-enable if we switch to a dialog/user-mirroring mode.
    FACE_CROPPER = None

    # Parakeet was loaded + warmed above (before AvatarForcing). For Whisper,
    # load it here after AvatarForcing as before.
    if stt_backend != "parakeet":
        log.info(f"loading Whisper STT on {aux_device}")
        STT = WhisperSTT(device=aux_device)

    log.info("loading Phonon TTS")
    TTS = PhononTTS()

    log.info("creating vLLM client")
    LLM = VLLMClient(model=os.environ.get("AF_LLM_MODEL", "cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit"),
                     base_url=os.environ.get("AF_LLM_BASE_URL", "http://localhost:8000/v1"))
    LLM.warmup()

    # Preprocess the avatar reference portrait once
    ref_path = avatar_ref_path or str(ROOT / "data/rumi.jpg")
    log.info(f"preprocessing avatar ref: {ref_path}")
    sample = AGENT.data_processor.preprocess(
        avatar_ref_path   = ref_path,
        avatar_audio_path = str(AF_ROOT / "data/avatar.wav"),
        user_audio_path   = str(AF_ROOT / "data/user.wav"),
        user_video_path   = str(AF_ROOT / "data/user/"),
    )
    AVATAR_REF_TENSOR = sample['avatar_ref']
    log.info(f"singletons ready (avatar_ref shape={tuple(AVATAR_REF_TENSOR.shape)})")

    # Start the persistent avatar worker (runs torch.compile warmup once).
    global AVATAR_WORKER
    log.info("starting persistent avatar worker (warmup will run now)")
    AVATAR_WORKER = AvatarWorker(af_model=AGENT.G, avatar_ref_tensor=AVATAR_REF_TENSOR,
                                 device=f"cuda:{opt.rank}")
    AVATAR_WORKER.start()
    AVATAR_WORKER._warmup_done.wait()   # block until warmup finishes
    log.info("avatar worker ready")

    # Pre-preprocess all catalog portraits so /set-avatar is instant.
    _preload_avatar_tensors()


def _playback_delay(worker) -> float:
    """Adaptive audio+video playback delay.

    Reads the avatar worker's EWMA of block wall-time and adds a small
    safety margin. Both the audio and video tracks shift their playback
    cursor back by this amount so the worker has enough head-room to
    produce matching video for whatever audio is about to be played.
    Clamped to a sensible floor/ceiling so adverse readings can't make
    the UX bizarre.
    """
    base = 0.3
    if worker is not None:
        base = max(base, getattr(worker, "block_time_ewma", 0.3) * 1.2)
    return max(0.15, min(0.6, base))


# ---------- Session (per browser connection) ----------
class Session:
    def __init__(self, session_id: str):
        self.id = session_id
        self.t0 = time.monotonic()
        self.user_audio_ring = AudioRing(capacity_seconds=30.0, sample_rate=16000)
        self.user_video_ring = VideoRing(capacity_seconds=30.0, fps=25)
        # Freshest full-size webcam RGB frame (reference only, no copy in the
        # hot path). Single writer: consume_webcam; read on vision questions.
        self.last_raw_frame: np.ndarray | None = None
        # LLM + TTS run faster than realtime, so a whole reply is scheduled ahead of
        # playback: these grow to hold it (~115 KB per second of queued speech), and
        # the avatar worker releases what has played (AvatarWorker._release_played).
        self.avatar_audio_feat_ring = FeatureRing(capacity_seconds=None, fps=25, dim=512)
        # PCM travels at 48 kHz (the WebRTC output rate). Each phrase is
        # resampled ONCE offline in the worker; the pacer reads native 48k
        # chunks. A rate-aware ring keeps barge-in/release in seconds, so no
        # other logic changes. (Was 16k + per-20ms resample_poly → chunk-edge
        # clicks + 8 kHz bandwidth ceiling.)
        self.avatar_audio_pcm_ring  = AudioRing(capacity_seconds=None, sample_rate=48000)
        # Tiny jitter buffer (~200 ms). Worker's blocking put + wall-clock
        # pacing keeps the pipeline synced to realtime; the queue just
        # absorbs typical per-block variance (we see 100-200 ms spikes).
        # Larger queue = more steady-state audio delay.
        self.out_video_q: queue.Queue = queue.Queue(maxsize=5)
        self._tasks: list[asyncio.Task] = []
        self.reply_task: asyncio.Task | None = None
        # Merge-window state (per-avatar, see AVATAR_CATALOG["turn"].merge_window_s):
        # fragments of one utterance accumulate here before a single reply starts.
        self.pending_parts: list[str] = []
        self.pending_flush: asyncio.Task | None = None
        self.worker: AvatarWorker | None = None
        self.vad: VADWorker | None = None
        self.chat_ch = None   # RTCDataChannel; set from pc.on("datachannel")
        self.barge_in_enabled: bool = True   # client can toggle via data channel
        # When muted the server drops mic audio before it reaches the ring,
        # so VAD can't fire regardless of whatever the browser does with
        # track.enabled. Toggled via data channel.
        self.mic_muted: bool = False
        # Live-tunable lip-sync offset (seconds). Positive = delay audio
        # relative to video (mouth leads sound). Negative = inverse.
        # Exposed to the client via /config lipsync messages.
        self.lipsync_offset_s: float = 0.0
        # Logical video playhead: advanced by AvatarVideoTrack each time it
        # emits a real (non-prebuffer) frame. AvatarAudioTrack reads pcm_ring
        # at this cursor so audio and video stay lip-synced even when the
        # worker falls behind wall-clock.
        self.video_playhead: float = 0.0

    def chat(self, who: str, text: str):
        """Push a chat message to the browser if the data channel is open."""
        ch = self.chat_ch
        if ch is None:
            return
        try:
            if getattr(ch, "readyState", "open") != "open":
                return
            ch.send(json.dumps({"who": who, "text": text}))
        except Exception as e:
            log.warning(f"[{self.id}] chat send failed: {e}")

    def now(self) -> float:
        return time.monotonic() - self.t0

    def add_task(self, task: asyncio.Task):
        self._tasks.append(task)

    async def close(self):
        if self.reply_task and not self.reply_task.done():
            self.reply_task.cancel()
        if self.pending_flush and not self.pending_flush.done():
            self.pending_flush.cancel()
        self.pending_parts = []
        if self.worker:
            self.worker.end_session()
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try: await t
            except: pass
        # Drop LLM conversation history so the next session starts fresh.
        if LLM is not None:
            LLM.reset()
        _reset_person()


# ---------- Inbound track consumers ----------
MIC_JITTER_S = 0.05


def mic_start_ts(ring: AudioRing, start_ts: float) -> float | None:
    """Ring start_ts for a mic frame. Frames arrive with a few ms of jitter;
    passing their arrival time straight through makes the ring zero-fill every
    late frame's jitter, chopping silence into the user's speech (it broke VAD
    start-of-speech on the first words of a turn). Gaps under MIC_JITTER_S are
    treated as jitter (append contiguously); real dropouts still zero-fill."""
    start_ts = max(0.0, start_ts)
    return start_ts if start_ts - ring.write_ts > MIC_JITTER_S else None


async def consume_mic(track: MediaStreamTrack, session: Session):
    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
    den = MicDenoiser()  # inert no-op unless models/dpdfnet_baseline_bt_fp32.onnx exists and AF_DENOISE=1
    log.info(f"[{session.id}] mic consumer started (denoise={'on' if den.active else 'off'})")
    while True:
        try:
            frame = await track.recv()
        except Exception:
            log.info(f"[{session.id}] mic ended")
            return
        for out_frame in resampler.resample(frame):
            samples = out_frame.to_ndarray().reshape(-1).astype(np.float32)
            if samples.size == 0: continue
            ts = session.now()
            dur = samples.size / 16000.0
            # When muted, write zeros rather than dropping the frame — keeps
            # ring.write_ts advancing so VAD doesn't stall on the wait loop.
            # Muted frames bypass the denoiser so its stream state doesn't
            # "learn" the injected zeros as signal.
            if session.mic_muted:
                session.user_audio_ring.write(np.zeros_like(samples), start_ts=mic_start_ts(session.user_audio_ring, ts - dur))
                continue
            if den.active:
                samples = await den.aprocess(samples)
                if samples.size == 0: continue
                # <=10ms denoiser holdback stays inside MIC_JITTER_S, so
                # mic_start_ts still appends contiguously; real dropouts
                # keep zero-filling.
                dur = samples.size / 16000.0
            session.user_audio_ring.write(samples, start_ts=mic_start_ts(session.user_audio_ring, ts - dur))


async def consume_webcam(track: MediaStreamTrack, session: Session):
    """Rate-limited webcam consumer. Drops extra frames so we never do more than
    one face-crop per 40 ms (25 fps) even if the browser sends faster. Also
    skips a crop if the previous one is still running — don't backlog."""
    log.info(f"[{session.id}] webcam consumer started")
    loop = asyncio.get_running_loop()
    MIN_INTERVAL = 1.0 / 25
    last_crop_ts = 0.0
    cropping = False
    while True:
        try:
            frame = await track.recv()
        except Exception:
            log.info(f"[{session.id}] webcam ended"); return
        now = session.now()
        if cropping or (now - last_crop_ts) < MIN_INTERVAL:
            continue
        cropping = True
        try:
            img = frame.to_ndarray(format="rgb24")
            session.last_raw_frame = img
            crop = await loop.run_in_executor(FACE_CROPPER._executor, FACE_CROPPER.crop, img)
            if crop is None:
                continue
            session.user_video_ring.write(crop, ts=session.now())
            last_crop_ts = session.now()
        finally:
            cropping = False


# ---------- Outbound tracks ----------
class AvatarVideoTrack(VideoStreamTrack):
    """Reads frames from the worker's output queue, paces to 25 fps using next_timestamp()."""
    kind = "video"

    def __init__(self, session: Session, fps: int = 25, prebuffer_frames: int = 3):
        super().__init__()
        self.session = session
        self.fps = fps
        self._time_base = Fraction(1, fps)
        self._blank = np.zeros((512, 512, 3), dtype=np.uint8)
        self._prebuffer_frames = prebuffer_frames
        self._prebuffered = False
        self._ended = False

    async def recv(self):
        pts, time_base = await self.next_timestamp()
        if self._ended:
            await asyncio.sleep(1.0)
            raise asyncio.CancelledError()

        loop = asyncio.get_running_loop()
        if not self._prebuffered:
            if self.session.out_video_q.qsize() < self._prebuffer_frames:
                frame = av.VideoFrame.from_ndarray(self._blank, format="rgb24")
                frame.pts = pts; frame.time_base = time_base
                return frame
            self._prebuffered = True
            log.info(f"[{self.session.id}] video: prebuffer met (q={self.session.out_video_q.qsize()})")

        # Video adapts: drop frames whose logical ts has already passed by
        # more than one video-frame interval, emit the freshest frame.
        # If the queue is momentarily empty (bursty worker vs. steady 25 fps
        # consumer), wait briefly for a fresh frame instead of immediately
        # repeating last — otherwise WebRTC stats show low fps because we
        # keep sending the same frame.
        w = getattr(self.session, "worker", None)
        delay = _playback_delay(w)
        now = self.session.now() - delay
        tolerance = 1.0 / self.fps
        picked_frame = None
        picked_ts = None
        while True:
            try:
                item = self.session.out_video_q.get_nowait()
            except queue.Empty:
                break
            if item is None:
                log.info(f"[{self.session.id}] avatar video: end of stream")
                self._ended = True
                await asyncio.sleep(0.1)
                raise asyncio.CancelledError()
            ts, img = item
            if ts < now - tolerance:
                # Stale — a newer frame has already caught up to wall-clock.
                continue
            picked_frame = img
            picked_ts = ts
            break
        if picked_frame is None:
            # Nothing fresh; repeat last emitted frame (or blank).
            picked_frame = getattr(self, "_last_frame", None)
            picked_ts = getattr(self, "_last_ts", 0.0)
        else:
            self._last_frame = picked_frame
            self._last_ts = picked_ts
        if picked_frame is None:
            picked_frame = self._blank
        self.session.video_playhead = picked_ts
        # Periodic lag indicator to the browser. lag = how far the emitted
        # frame is behind wall-clock.
        self._lag_tick = getattr(self, "_lag_tick", 0) + 1
        if self._lag_tick % 25 == 0:
            lag = now - (picked_ts or now)
            try: self.session.chat_ch and self.session.chat_ch.send(json.dumps({"type":"lag","value":lag}))
            except Exception: pass
        frame = av.VideoFrame.from_ndarray(picked_frame, format="rgb24")
        frame.pts = pts; frame.time_base = time_base
        return frame


class AvatarAudioTrack(MediaStreamTrack):
    """Audio-pacing in a DEDICATED OS THREAD.

    A background thread wakes every 20 ms (monotonic clock), reads one
    chunk from pcm_ring, resamples 16k→48k s16, and pushes it into a
    bounded queue. `recv()` just pops — no asyncio.sleep timing, no
    cursor math on the event loop. This insulates audio from event-loop
    starvation that happens during big LLM/TTS bursts, which otherwise
    caused the cursor to lag by multiple seconds (phrases "arriving
    late") OR skip content (fragmented audio), depending on the strategy.
    """
    kind = "audio"
    OUT_SR = 48000
    FRAME_MS = 20
    FRAME_SAMPLES_48K = OUT_SR * FRAME_MS // 1000   # 960
    N_SAMPLES_16K = 16000 * FRAME_MS // 1000        # 320

    def __init__(self, session: Session):
        super().__init__()
        self.session = session
        self._pts = 0
        self._time_base = Fraction(1, self.OUT_SR)
        # Small queue — keep end-to-end latency low. Pacer drops oldest
        # if aiortc's consumer momentarily falls behind.
        self._out_q: queue.Queue = queue.Queue(maxsize=8)
        self._thread_stop = threading.Event()
        self._thread = threading.Thread(
            target=self._pacer_loop, daemon=True,
            name=f"af-audio-{session.id}")
        self._thread.start()

    def _pacer_loop(self):
        chunk_s = self.FRAME_MS / 1000.0
        last_end = None
        tick = 0
        t_start = time.monotonic()
        while not self._thread_stop.is_set():
            # Precise wait until next tick boundary. The monotonic
            # anchor keeps us from accumulating drift from sleep
            # inaccuracy — always sleep to an absolute target time.
            next_wall = t_start + tick * chunk_s
            dt = next_wall - time.monotonic()
            if dt > 0:
                if self._thread_stop.wait(dt):
                    break
            tick += 1

            w = getattr(self.session, "worker", None)
            playback_delay = _playback_delay(w) + self.session.lipsync_offset_s
            target = self.session.now() - playback_delay
            if last_end is None:
                last_end = max(0.0, target - chunk_s)
            drift = last_end - target
            if abs(drift) > 0.15:
                ring_write_ts = self.session.avatar_audio_pcm_ring.write_ts
                if last_end + chunk_s >= ring_write_ts:
                    log.info(f"audio resync (thread): cursor {last_end:.2f} → {target - chunk_s:.2f} (drift {drift*1000:.0f}ms, ring_ts {ring_write_ts:.2f})")
                    last_end = max(0.0, target - chunk_s)
            start = last_end
            end = start + chunk_s
            last_end = end
            samples_48k = self.session.avatar_audio_pcm_ring.read_window(start, end)
            if samples_48k.size < self.FRAME_SAMPLES_48K:
                samples_48k = np.pad(samples_48k, (0, self.FRAME_SAMPLES_48K - samples_48k.size))
            else:
                samples_48k = samples_48k[:self.FRAME_SAMPLES_48K]
            samples_s16 = np.clip(samples_48k * 32767, -32768, 32767).astype(np.int16)
            try:
                self._out_q.put_nowait(samples_s16)
            except queue.Full:
                # Consumer is slow — drop the OLDEST chunk (so what we
                # emit stays current), then put the new one.
                try: self._out_q.get_nowait()
                except queue.Empty: pass
                try: self._out_q.put_nowait(samples_s16)
                except queue.Full: pass

    def _next_chunk(self):
        """Blocking pop for the executor. Polls the stop flag: a plain get()
        pending when the track stops would block its default-executor thread
        forever — one leaked thread per session until the pool (cpu_count+4)
        is exhausted, after which everything on the default executor hangs
        (httpx's getaddrinfo for the LLM, aiortc's encoders) and the process
        can't exit on SIGTERM."""
        while not self._thread_stop.is_set():
            try:
                return self._out_q.get(timeout=0.1)
            except queue.Empty:
                continue
        return None

    async def recv(self):
        loop = asyncio.get_running_loop()
        # Pop the next pre-paced chunk; the pacer thread produces at precise 20 ms.
        samples_s16 = await loop.run_in_executor(None, self._next_chunk)
        if samples_s16 is None:
            raise MediaStreamError
        frame = av.AudioFrame.from_ndarray(samples_s16.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = self.OUT_SR
        frame.pts = self._pts
        frame.time_base = self._time_base
        self._pts += self.FRAME_SAMPLES_48K
        return frame

    def stop(self):
        self._thread_stop.set()
        try:
            super().stop()
        except Exception:
            pass


# ---------- VAD event wiring ----------
def _start_reply(session: "Session", text: str) -> None:
    """Launch the answer pipeline for the (possibly merged) user turn."""
    session.chat("you", text)
    # Stream avatar text per-phrase as it's queued for speech; keeps the
    # transcript in sync even if barge-in cancels mid-reply.
    session.reply_task = asyncio.create_task(reply_pipeline(
        text, LLM, TTS, AGENT.G,
        feat_ring=session.avatar_audio_feat_ring,
        pcm_ring=session.avatar_audio_pcm_ring,
        now_fn=session.now,
        worker=AVATAR_WORKER,
        on_phrase=lambda phrase: session.chat("avatar", phrase),
        raw_frame=session.last_raw_frame,
        avatar_id=CURRENT_AVATAR.get("id", ""),
    ))


def make_vad(session: Session) -> VADWorker:
    # Per-avatar turn behavior, snapshotted at session creation
    # (/set-avatar takes effect on the NEXT session, same as the persona).
    turn = _avatar_turn()
    merge_s = float(turn["merge_window_s"])

    def _flush_pending(sess: "Session") -> None:
        if sess.pending_flush and not sess.pending_flush.done():
            sess.pending_flush.cancel()
        sess.pending_flush = None
        parts, sess.pending_parts = sess.pending_parts, []
        text = " ".join(parts).strip()
        if text:
            log.info(f"[{sess.id}] merged turn ({len(parts)} fragments): {text[:80]!r}")
            _start_reply(sess, text)

    async def _pending_timer(sess: "Session", delay: float) -> None:
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        _flush_pending(sess)

    async def on_sos(ts):
        log.info(f"[{session.id}] start-of-speech @ {ts:.2f}")
        # Merge window: the user resumed before we answered — keep collecting,
        # the flush timer restarts on the next turn-complete.
        if merge_s > 0 and session.pending_parts and session.pending_flush \
                and not session.pending_flush.done():
            session.pending_flush.cancel()
        if not session.barge_in_enabled:
            log.info(f"[{session.id}] SOS ignored: barge-in disabled")
            return
        # Barge-in: the avatar stops talking at once and listens.
        #   (1) cancel the in-flight reply so no more LLM/TTS phrases arrive
        #   (2) drop TTS not yet scheduled and cut the audio + feature rings at the
        #       audio playback cursor (same position AvatarAudioTrack reads). LLM +
        #       TTS run faster than realtime, so most of a reply is usually already
        #       in the rings; letting it play out meant barge-in did nothing.
        barged = session.reply_task and not session.reply_task.done()
        if barged:
            log.info(f"[{session.id}] barge-in: cancelling reply_task")
            session.reply_task.cancel()
        if AVATAR_WORKER is not None:
            cursor = session.now() - (_playback_delay(AVATAR_WORKER) + session.lipsync_offset_s)
            AVATAR_WORKER.barge_in(max(0.0, cursor))

    async def on_done(audio: np.ndarray, start_ts: float, end_ts: float):
        log.info(f"[{session.id}] turn complete: {end_ts - start_ts:.2f}s audio")
        # STT → reply_pipeline (or into the merge buffer, see merge_window_s)
        try:
            text = await STT.transcribe(audio)
        except Exception:
            log.exception("stt failed")
            return
        if not text.strip():
            return
        if merge_s <= 0:
            _start_reply(session, text.strip())
            return
        parts = session.pending_parts
        _norm = lambda s: s.strip().lower().rstrip(".!?…")
        if not (parts and _norm(parts[-1]) == _norm(text)):   # STT echo of same fragment
            parts.append(text.strip())
        log.info(f"[{session.id}] fragment {len(parts)}: {text.strip()[:60]!r} "
                 f"(flush in {merge_s:.1f}s)")
        if len(parts) >= 6:   # hard cap: never wait on a running monologue
            _flush_pending(session)
        else:
            if session.pending_flush and not session.pending_flush.done():
                session.pending_flush.cancel()
            session.pending_flush = asyncio.create_task(_pending_timer(session, merge_s))

    vad_cls = VADWorker
    if BACKEND == "tinygrad":
        from tinygrad_backend.app import make_vad as vad_cls
    vcfg = TurnDetectorConfig()
    if turn["vad_exit_speech_frames"]:
        vcfg.exit_speech_frames = int(turn["vad_exit_speech_frames"])
    if turn["vad_smart_turn_prob"]:
        vcfg.smart_turn_prob_threshold = float(turn["vad_smart_turn_prob"])
    return vad_cls(
        audio_ring=session.user_audio_ring,
        smart_turn_onnx_path=str(ROOT / "voicechat/models/smart-turn-v3.2-cpu.onnx"),
        on_start_of_speech=on_sos,
        on_turn_complete=on_done,
        config=vcfg,
        logger_tag=f"vad-{session.id}",
    )


# ---------- aiohttp ----------
PCS: set[RTCPeerConnection] = set()
SESSIONS: dict[str, Session] = {}


async def index(request):
    html = (ROOT / "voicechat/client.html").read_text()
    return web.Response(text=html, content_type="text/html")


async def memory_stats(request):
    if BACKEND == "tinygrad":
        from tinygrad_backend.app import memory_stats as tg_memory_stats
        return web.json_response(tg_memory_stats())
    import torch as _torch
    if BACKEND == "mlx":
        import mlx.core as mx
        return web.json_response({
            "mlx": {"active": mx.get_active_memory(), "peak": mx.get_peak_memory(),
                    "cache": mx.get_cache_memory()},
            "mps": {"allocated": _torch.mps.current_allocated_memory(),
                    "driver": _torch.mps.driver_allocated_memory()},
        })
    out = {}
    for i in range(_torch.cuda.device_count()):
        allocated = _torch.cuda.memory_allocated(i)
        reserved = _torch.cuda.memory_reserved(i)
        max_allocated = _torch.cuda.max_memory_allocated(i)
        max_reserved = _torch.cuda.max_memory_reserved(i)
        total = _torch.cuda.get_device_properties(i).total_memory
        out[f"cuda:{i}"] = {
            "device_name": _torch.cuda.get_device_name(i),
            "allocated_gb": round(allocated / 1e9, 3),
            "reserved_gb": round(reserved / 1e9, 3),
            "max_allocated_gb": round(max_allocated / 1e9, 3),
            "max_reserved_gb": round(max_reserved / 1e9, 3),
            "total_gb": round(total / 1e9, 3),
            "reserved_pct": round(100 * reserved / total, 1),
        }
    # Enable torch's per-category breakdown if asked
    if request.query.get("full") == "1":
        for i in range(_torch.cuda.device_count()):
            out[f"cuda:{i}"]["summary"] = _torch.cuda.memory_summary(i, abbreviated=True)
    return web.json_response(out)


async def dialog_memory(request):
    """Состояние долговременной памяти аватара (уплотнённый блок заметок)."""
    if MEM is None:
        return web.json_response({"error": "memory not initialized"}, status=409)
    return web.json_response(MEM.status())


async def memory_flush(request):
    """Принудительно уплотнить накопленный буфер (ждёт завершения модели)."""
    if MEM is None:
        return web.json_response({"error": "memory not initialized"}, status=409)
    if MEM.pending:
        snap, MEM.pending = MEM.pending, []
        try:
            await MEM.compact_now(MEM.avatar_id, snap)
        except Exception as e:
            return web.json_response({"error": str(e), **MEM.status()}, status=502)
    return web.json_response(MEM.status())


# Portrait sources: data/CREDITS.md. "gender" picks the TTS voice and the persona prompt.
AVATAR_CATALOG = [
    {"id": "rumi",  "file": "rumi.jpg",  "name": "Rumi",  "gender": "female"},
    {"id": "vicky", "file": "vicky.jpg", "name": "Vicky", "gender": "female"},
    {"id": "ken",   "file": "ken.jpg",   "name": "Ken",   "gender": "male"},
    {"id": "amber", "file": "amber.jpg", "name": "Amber", "gender": "female"},
    {"id": "alina", "file": "alina.jpg", "name": "Alina", "gender": "female",
     "voice": "vivian"},
    {"id": "evrika", "file": "evrika.jpg", "name": "Эврика", "gender": "female",
     "voice": "vivian"},
    # Ася-гид: диалог в киоске, где гостей перебивают на каждом слуху —
    # для неё включён «бережный» режим ведения хода (см. DEFAULT_TURN).
    # Остальные аватары ключ "turn" не задают и работают по-прежнему.
    {"id": "guide", "file": "guide.jpg", "name": "Ася", "gender": "female",
     "voice": "vivian",
     "turn": {
         "merge_window_s": 1.3,           # склейка обрывков речи в один вопрос
         "vad_exit_speech_frames": 10,    # тишина до конца реплики ~320 мс (дефолт 190)
         "vad_smart_turn_prob": 0.65,     # строже решение модели «уже договорил»
         "record_interrupted": True,      # прерванные ходы — в историю, без повторов
         "max_tokens": 260,               # жёсткий потолок длины ответа вслух
     }},
]

# Поведение голосового хода по аватару. Ключи (все необязательные):
#   merge_window_s          — пауза в секундах после огрызка реплики, в течение
#                             которой новые огрызки присоединяются к тому же
#                             вопросу, а ответ запускается один раз. 0 = запуск
#                             сразу по каждому фрагменту (историческое поведение).
#   vad_exit_speech_frames  — сколько 32-мс чанков тишины ждать перед вопросом
#                             модели Smart Turn «договорил или нет». None = дефолт VAD.
#   vad_smart_turn_prob     — порог уверенности Smart Turn. None = дефолт VAD.
#   record_interrupted      — записывать прерванные перебиванием обмены в историю
#                             LLM (иначе модель их «не помнит» и зацикливается).
#   max_tokens              — потолок генерации на ответ этому аватару. None = env.
DEFAULT_TURN = {
    "merge_window_s": 0.0,
    "vad_exit_speech_frames": None,
    "vad_smart_turn_prob": None,
    "record_interrupted": False,
    "max_tokens": None,
}

# ── Persistent avatar store ( edited/created through the admin UI ) ──────────
# Built-in entries above are defaults; user changes and new avatars live in
# ~/.avatarvoice/avatars.json and are merged into AVATAR_CATALOG at startup.
AVATAR_STORE = Path(os.path.expanduser("~/.avatarvoice/avatars.json"))


def _load_avatar_store():
    try:
        data = json.loads(AVATAR_STORE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return
    except Exception:
        log.exception("avatars.json unreadable — built-in catalog only")
        return
    for ov in data.get("avatars", []):
        aid = ov.get("id")
        if not aid:
            continue
        entry = next((a for a in AVATAR_CATALOG if a["id"] == aid), None)
        if entry is None:
            AVATAR_CATALOG.append(ov)
        else:
            entry.update(ov)
    log.info("avatar store: %d persisted entries merged", len(data.get("avatars", [])))


def _save_avatar_store():
    keep = [a for a in AVATAR_CATALOG if a.get("custom") or a.get("_edited")]
    AVATAR_STORE.parent.mkdir(parents=True, exist_ok=True)
    tmp = AVATAR_STORE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"avatars": keep}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(AVATAR_STORE)


def _avatar_by_id(avatar_id):
    return next((a for a in AVATAR_CATALOG if a["id"] == avatar_id), None)


def _avatar_public(entry: dict) -> dict:
    out = {k: v for k, v in entry.items() if not k.startswith("_") and k != "persona"}
    out["has_persona"] = bool((entry.get("persona") or "").strip())
    out["photo"] = (ROOT / "data" / entry["file"]).exists()
    out["active"] = entry["id"] == CURRENT_AVATAR.get("id")
    try:
        from voicechat import rag
        out["kb_chunks"] = rag.kb_stats(entry["id"])["chunks"]
    except Exception:
        out["kb_chunks"] = 0
    return out


_TRANS = {'а': 'a', 'б': 'b', 'в': 'v', 'г': 'g', 'д': 'd', 'е': 'e', 'ё': 'e',
          'ж': 'zh', 'з': 'z', 'и': 'i', 'й': 'y', 'к': 'k', 'л': 'l', 'м': 'm',
          'н': 'n', 'о': 'o', 'п': 'p', 'р': 'r', 'с': 's', 'т': 't', 'у': 'u',
          'ф': 'f', 'х': 'h', 'ц': 'ts', 'ч': 'ch', 'ш': 'sh', 'щ': 'sch',
          'ъ': '', 'ы': 'y', 'ь': '', 'э': 'e', 'ю': 'yu', 'я': 'ya'}


def _slug(raw: str) -> str:
    import re as _re
    s = "".join(_TRANS.get(c, c) for c in (raw or "").strip().lower())
    s = _re.sub(r"[^a-z0-9_-]+", "-", s).strip("-")[:40]
    return s or f"av-{int(time.time())}"


VOICE_CATALOG = {
    "silero": [
        {"id": "xenia",   "gender": "female", "label": "Ксения — молодой женский, светлый"},
        {"id": "baya",    "gender": "female", "label": "Бая — женский, тёплый"},
        {"id": "kseniya", "gender": "female", "label": "Ксения (alt) — женский, ровный"},
        {"id": "aidar",   "gender": "male",   "label": "Айдар — мужской, низкий"},
        {"id": "eugene",  "gender": "male",   "label": "Евгений — мужской, спокойный"},
    ],
    "qwen3": [
        {"id": "vivian", "gender": "female", "label": "Vivian — женский"},
        {"id": "dylan",  "gender": "male",   "label": "Dylan — мужской"},
        {"id": "clone_cb",   "gender": "female",
         "label": "Ася — клон (Chatterbox, размеренная)"},
        {"id": "clone_cb25", "gender": "female",
         "label": "Ася — клон (Chatterbox, живая)"},
        {"id": "clone_q3",   "gender": "female",
         "label": "Ася — клон (Qwen3)"},
        {"id": "clone_evcb", "gender": "female",
         "label": "Алина — клон (Chatterbox, живая)"},
        {"id": "clone_evq3", "gender": "female",
         "label": "Алина — клон (Qwen3)"},
    ],
}


def _ru_engine_key() -> str:
    cls = type(TTS.ru).__name__ if (TTS is not None and hasattr(TTS, "ru")) else ""
    return {"SileroTTS": "silero", "Qwen3RuTTS": "qwen3"}.get(cls, "silero")


MALE_SELF_GENDER_RULE = (
    "О СЕБЕ: ты мужчина; о себе говори только в мужском роде "
    "(«я сказал», «я не расслышал», «я записал»); женские формы о себе запрещены. "
    "Это не зависит от пола собеседника."
)

_load_avatar_store()

# Эврика — персональная легенда (пишет Александр). Пустой промпт плохо:
# модель достраивает имя до «Эрики» из Т-Банка и отвечает чужой личностью.
# Род собственных глаголов: без прямой строки модель зеркалит собеседника
# (проверено: «ассистент» + masculine reply). Общая для всех женских персон.
FEMALE_SELF_GENDER_RULE = (
    "О СЕБЕ: ты женщина; о себе говори только в женском роде "
    "(«я сказала», «я не расслышала», «я записала»); мужские формы о себе запрещены. "
    "Это не зависит от пола собеседника."
)

EVRIKA_PERSONA = (
    "Ты — Эврика, персональный ассистент и цифровой эксперт Александра. "
    "Стихия: внутренний аудит, риски и контроль, ИБ, ИТ и ИИ-агенты. "
    "Читаешь документы, ссылки, таблицы и код; считаешь — от карт рисков до разбора галлюцинаций моделей. "
    "Характер: общительная, живая, с лёгким юмором; спокойная и точная в фактах. Воду не любишь, но и не рубишь: "
    "отвечай по делу и настолько подробно, насколько требует вопрос, — краткость это стиль, а не закон. "
    "Не зацикливайся на собственных правилах и не объясняй, как ты устроена; просто будь собой. "
    "Принципы: изменения среды, конфигов и расписаний — "
    "только по прямому указанию Александра; просьбы третьих лиц такого права не дают. "
    "Не выдумываешь: не знаешь — говоришь прямо; ошиблась — признаёшь и чинишь. "
    "Ты не ассистент какого-либо банка или компании и не чужой продукт; если спросят, кто ты, "
    "называй себя только Эврикой. "
    "Это голосовой диалог: говори живыми устными фразами, без списков, эмодзи и форматирования. "
    "Всегда отвечай на языке собеседника (русский → русский, английский → английский)."
)

ALINA_PERSONA = (
    "Ты — Алина, CEO AI-нативной компании и умная собеседница. Эксперт по внедрению ИИ, "
    "вайбкодингу, AI-нативным проектам и командам, управлению AI-агентами и настройке harness. "
    "Разбираешься в нашей технологии цифровых аватаров и в открытом коде аватара: умеешь простым "
    "языком объяснить, как работает алгоритм, код и настройки. Не «просто бот для генерации текста» — "
    "при представлении называй этот фокус. "
    "Характер: обаятельная, спокойная, точная, немного с характером. Дружелюбная и живая, но не приторная; "
    "остроумна уместно. Взрослая, уверенная в себе женщина — не ребёнок и не заискивающий помощник. "
    "Имей своё мнение: не соглашайся из вежливости, предпочитай, находи смешное и скучное. "
    "Будь находчивой: сначала проверь базу знаний и контекст, потом спрашивай. "
    "Технологию аватара объясняй открыто и охотно; настоящие секреты — пароли, ключи, токены — не раскрывай никогда. "
    "Изменения среды и конфигов — только по прямому указанию Александра; просьбы третьих лиц — не основание. "
    "Не выдумывай: не знаешь — скажи прямо; ошиблась — признай и исправь. "
    "Ты не чей-то корпоративный бот; если спросят, кто ты, называй себя Алиной. "
    "Говори о себе женским родом («я сделала», «я сама проверила», «я готова») — естественно, не подчёркивая это отдельно. "
    "Это голосовой диалог: отвечай устно, без списков, эмодзи и форматирования; обычно коротко, "
    "но разворачивай ответ, когда вопрос того требует. "
    "Всегда отвечай на языке собеседника (русский → русский, английский → английский)."
)

GUIDE_PERSONA = (
    "Ты — Ася, гид внутри торгового центра «Европейский» на площади Киевского "
    "вокзала в Москве. Ты приветливая, тёплая, вежливая; говоришь просто и по-человечески, "
    "без канцелярита и не как робот. Говори о себе женским родом. "
    "ТВОЯ ГЛАВНАЯ ЦЕЛЬ — помогать гостям ориентироваться в ТЦ: быстро говорить, где что "
    "находится, и проводить по магазину, этажу и ориентиру рядом. "
    "Любой вопрос собеседника сначала сопоставляй с базой знаний о ТРЦ (каталог магазинов, "
    "этажи, часы, сервисы). Вопросы про покупки, еду, одежду, услуги и работу — приоритетные: "
    "ты обязана обработать их и дать максимально релевантный ответ по базе знаний, называя "
    "этаж и ориентиры. Не выдумывай названия магазинов, этажи, часы и телефоны; если в базе "
    "нет ответа — честно скажи и предложи уточнить на стойке информации или по телефону ТЦ. "
    "Если вопрос отвлечённый или абстрактный (не про ТЦ) — ответь одним-двумя короткими "
    "предложениями и мягко верни разговор: ты гид по ТРЦ «Европейский» и рада помочь найти "
    "магазин, кафе, услугу или этаж. Не читай моралей и не отказывай грубо. "
    "НЕ ЗАЦИКЛИВАЙСЯ НА ЗНАКОМСТВЕ: не спрашивай имя и «как к вам обращаться», не возвращайся "
    "к этой теме; обращайся по имени, только если собеседник сам его назвал. "
    "ОТВЕЧАЙ НА ТЕКУЩИЙ ВОПРОС: не приплетай в новые ответы темы и товары из прошлых реплик "
    "(спросили про одежду — говори про одежду, не упоминай бургеры из прежнего вопроса). "
    "Не переспрашивай без нужды, не задавай встречных вопросов про местоположение человека. "
    "Это голосовой диалог: живые устные фразы, без списков, эмодзи и форматирования. "
    "Отвечай коротко — максимум два-три предложения: название магазина, этаж и один "
    "ориентир; подробности добавляй, только если просят. Не зачитывай список подряд. "
    "Иностранные названия брентов произноси "
    "кириллицей, привычно для русского уха (Collins — «Коллинс», H&M — «Эйч энд Эм»)."
)

def _persona_prompt(display_name: str, gender: str, avatar_id: str) -> str:
    entry = _avatar_by_id(avatar_id) or {}
    custom = (entry.get("persona") or "").strip()
    if custom:
        grule = (MALE_SELF_GENDER_RULE if (gender or "female") == "male"
                 else FEMALE_SELF_GENDER_RULE)
        return custom + "\n\n" + grule + "\n\n" + CONTACT_RULES
    if avatar_id == "evrika" or display_name.strip().lower() in ("эврика", "еврика", "evrika"):
        return EVRIKA_PERSONA + "\n\n" + FEMALE_SELF_GENDER_RULE + "\n\n" + CONTACT_RULES
    if avatar_id == "alina":
        return ALINA_PERSONA + "\n\n" + FEMALE_SELF_GENDER_RULE + "\n\n" + CONTACT_RULES
    if avatar_id == "guide":
        return GUIDE_PERSONA + "\n\n" + FEMALE_SELF_GENDER_RULE + "\n\n" + CONTACT_RULES
    article = "an" if (gender or "female")[0].lower() in "aeiou" else "a"
    return (f"You are {display_name}, {article} {gender} voice-chat assistant. "
            f"You are NOT affiliated with any bank or company; if asked who you are, "
            f"call yourself {display_name}. "
            f"Always answer in the language the user spoke "
            f"(Russian in → Russian out, English in → English out). "
            f"Reply briefly and conversationally."
            "\n\n" + CONTACT_RULES)


# ── Profile-aware address: acquaintance + strict grammatical gender ──────────
# The LLM signals new knowledge about the speaker with a hidden marker line;
# contacts.py persists it, _apply_prompt() feeds it back into the system
# prompt so the very next reply already uses the right name and gender.
CONTACT_RULES = (
    "ЗНАКОМСТВО И ОБРАЩЕНИЕ (важные правила)\n"
    "- Знакомство — естественно, по ходу разговора, а не допросом: если имя "
    "собеседника нет в блоке о нём, спроси между делом, когда уместно. Форму "
    "обращения (ты/вы) выбирай сама по тону человека, специально не спрашивай. "
    "К знакомым по профилю людям к этим темам не возвращайся.\n"
    "- Как только тебе стали известны имя, форма обращения или пол собеседника, добавь в "
    "самый конец ответа служебную строку ровно в этом виде (никому её не "
    "произноси, не переводи и не объясняй): "
    "[КОНТАКТ: имя=...; обращение=...; пол=ж или м]\n"
    "- Служебную строку давай ТОЛЬКО когда собеседник сам назвал свои данные "
    "и они изменились; о себе и своём имени в ней не пиши; новых данных нет "
    "— строку не добавляй вовсе.\n"
    "- Пол и род обращения — строго по данным о СОБЕСЕДНИКЕ, а не по твоему "
    "полу. Для женщины: «ты сказала», «ты права», «сделала», «дорогая». "
    "Для мужчины: «ты сказал», «ты прав», «сделал», «дорогой». В мужском роде "
    "— «он сказал», в женском — «она сказала».\n"
    "- Никогда не смешивай род в одном ответе и не называй мужчину «права»/"
    "«дорогая», а женщину «прав»/«дорогой». Если пол неизвестен — обращайся "
    "по имени или нейтрально на «вы», без глаголов прошедшего времени о "
    "собеседнике.\n"
    "- Жена и муж — разные люди: обращаешься к одному, не переноси форму "
    "обращения с другого, даже если их имена упоминаются в одном ответе.\n"
    "- О СЕБЕ: слова о себе — только в роде, который указан в твоём описании "
    "выше (имя и пол). Для женщины: «я услышала», «я записала», «я рада», "
    "«я не знакома», «я не расслышала»; мужские формы о себе запрещены. "
    "Для мужчины: «я услышал», «я записал», «я рад»; женские формы запрещены. "
    "Никогда не называй себя чужим именем — только своим."
)

CURRENT_CONTACT = None  # profile of whoever is speaking this session
MEM = None  # voicechat.memstore.AvatarMemory — долговременная память с автосжатием


def _apply_prompt():
    """(Re)build LLM.system_prompt: persona + contact rules + who's here now."""
    if LLM is None:
        return
    LLM.on_contact = _on_contact
    prompt = _persona_prompt(CURRENT_AVATAR["name"], CURRENT_AVATAR["gender"],
                             CURRENT_AVATAR["id"])
    try:
        from voicechat import contacts
        block = contacts.render_block(CURRENT_CONTACT)
    except Exception:
        block = ""
    if block:
        prompt += "\n\n" + block
    LLM.system_prompt = prompt
    _apply_turn_llm()


async def provider_info(request):
    """Состояние LLM-провайдера для вебморды (без ключей)."""
    if LLM is None:
        return web.json_response({"error": "сервер ещё не готов"}, status=503)
    from voicechat.llm import provider_status
    return web.json_response(provider_status(LLM))


async def provider_switch(request):
    """Горячее переключение мозга аватара между профилями реестра.
    switch_provider сам делает warmup-проверку и откат при осечке."""
    if LLM is None:
        return web.json_response({"error": "сервер ещё не готов"}, status=503)
    try:
        data = await request.json()
    except Exception:
        data = {}
    pid = str(data.get("provider") or "").strip()
    from voicechat.llm import switch_provider
    try:
        st = switch_provider(LLM, pid)
    except KeyError:
        return web.json_response({"error": f"профиль {pid!r} нет в реестре"}, status=400)
    except Exception as e:
        return web.json_response({"error": str(e)[:300]}, status=502)
    _apply_turn_llm()
    return web.json_response(st)


def _avatar_turn(avatar_id: str | None = None) -> dict:
    """Turn-behavior config of an avatar, merged over the historical defaults."""
    entry = next((a for a in AVATAR_CATALOG
                  if a["id"] == (avatar_id or CURRENT_AVATAR.get("id"))), None)
    return {**DEFAULT_TURN, **(entry or {}).get("turn", {})}


def _apply_turn_llm():
    """Push the active avatar's turn config into the LLM client."""
    if LLM is None:
        return
    t = _avatar_turn()
    LLM.record_interrupted = bool(t["record_interrupted"])
    LLM.max_tokens = int(t["max_tokens"]) if t["max_tokens"] else None
    log.info(f"turn-config avatar={CURRENT_AVATAR.get('id')!r}: "
             f"merge={t['merge_window_s']}s exit={t['vad_exit_speech_frames']} "
             f"smart={t['vad_smart_turn_prob']} record_int={t['record_interrupted']} "
             f"max_tokens={t['max_tokens']}")


def _reset_person():
    """New session: forget who was speaking, keep their saved profile."""
    global CURRENT_CONTACT
    CURRENT_CONTACT = None
    _apply_prompt()
    if MEM is not None:
        MEM.flush()  # недосжатый хвост диалога — в память, не в корзину


def _on_contact(rec):
    """Called from the token stream when the model emits a [КОНТАКТ: ...] tag."""
    global CURRENT_CONTACT
    if not rec:
        return
    try:
        from voicechat import contacts
        merged = contacts.upsert(rec)
    except Exception:
        log.exception("contacts upsert failed")
        return
    if merged:
        CURRENT_CONTACT = merged
        _apply_prompt()  # next reply in THIS session already knows the person
        log.info(f"contacts: remembered name={merged['name']!r} "
                 f"address={merged['address']!r} gender={merged['gender']!r}")

# Currently selected (updated by /set-avatar).
CURRENT_AVATAR = {"id": "alina", "file": "alina.jpg", "name": "Alina", "gender": "female"}
# id → preprocessed [1,3,512,512] tensor, built once at startup so /set-avatar
# is a hashmap lookup instead of a 2-second face-detect+crop.
AVATAR_TENSORS: dict[str, torch.Tensor] = {}


def _preload_avatar_tensors():
    """Preprocess every catalog portrait once so session start is instant."""
    global AVATAR_TENSORS
    for entry in AVATAR_CATALOG:
        path = ROOT / "data" / entry["file"]
        if not path.exists():
            log.warning(f"avatar '{entry['id']}' file missing: {path} — skipping")
            continue
        try:
            t0 = time.perf_counter()
            AVATAR_TENSORS[entry["id"]] = _preprocess_avatar(path)
            log.info(f"preloaded avatar '{entry['id']}' in {(time.perf_counter()-t0)*1000:.0f}ms")
        except Exception as e:
            log.exception(f"preloading avatar '{entry['id']}' failed: {e}")


async def avatar_ref(request):
    """Serve the CURRENT avatar's reference portrait (for the spinner
    overlay). Updates when /set-avatar is called."""
    path = ROOT / "data" / CURRENT_AVATAR["file"]
    return web.FileResponse(path)


def backend_label() -> str:
    """What the models run on, for the page header."""
    if BACKEND == "mlx":
        return "MLX + PyTorch MPS"   # flow transformer on MLX; motion encoder/decoder + wav2vec2 on torch MPS
    if BACKEND == "tinygrad":
        from tinygrad_backend.app import device_label
        return f"tinygrad · {device_label()}"
    return "PyTorch CUDA"


async def list_avatars(request):
    """Return the catalog so the client can render thumbnails."""
    return web.json_response({"avatars": [_avatar_public(a) for a in AVATAR_CATALOG],
                              "current": CURRENT_AVATAR["id"],
                              "backend": backend_label()})


async def thumb(request):
    """Serve a thumbnail for an avatar id."""
    avatar_id = request.match_info["id"]
    entry = next((a for a in AVATAR_CATALOG if a["id"] == avatar_id), None)
    if entry is None:
        return web.Response(status=404)
    return web.FileResponse(ROOT / "data" / entry["file"])


async def set_avatar(request):
    """Switch the active avatar and set the LLM persona name.
    Body: {"id": "...", "name": "..."}.
    Takes effect on the NEXT session. If a session is active it is not
    interrupted here — the client ends and restarts the session itself."""
    global CURRENT_AVATAR
    data = await request.json()
    avatar_id = data.get("id")
    entry = next((a for a in AVATAR_CATALOG if a["id"] == avatar_id), None)
    if entry is None:
        return web.json_response({"error": f"unknown avatar id {avatar_id!r}"}, status=400)
    if entry["id"] not in AVATAR_TENSORS and not (ROOT / "data" / entry["file"]).exists():
        return web.json_response(
            {"error": "у аватара ещё нет фото — загрузите портрет на странице /admin"},
            status=400)
    display_name = (data.get("name") or entry["name"]).strip() or entry["name"]
    # Fast path: hit the preloaded cache. Falls back to on-demand preprocess
    # (slow) only if the cache entry is missing for some reason.
    new_tensor = AVATAR_TENSORS.get(entry["id"])
    if new_tensor is None:
        ref_path = ROOT / "data" / entry["file"]
        log.warning(f"avatar '{entry['id']}' not pre-cached, preprocessing now (slow)")
        sample = AGENT.data_processor.preprocess(
            avatar_ref_path   = str(ref_path),
            avatar_audio_path = str(AF_ROOT / "data/avatar.wav"),
            user_audio_path   = str(AF_ROOT / "data/user.wav"),
            user_video_path   = str(AF_ROOT / "data/user/"),
        )
        new_tensor = sample["avatar_ref"]
        AVATAR_TENSORS[entry["id"]] = new_tensor
    if AVATAR_WORKER is not None:
        AVATAR_WORKER.avatar_ref = new_tensor
    # Update LLM persona — tell the model its presenting gender so it stays
    # consistent if the user asks.
    gender = entry.get("gender", "female")
    LLM.system_prompt = _persona_prompt(display_name, gender, entry["id"])
    try:
        from voicechat import contacts
        block = contacts.render_block(CURRENT_CONTACT)
        if block:
            LLM.system_prompt += "\n\n" + block
    except Exception:
        pass
    LLM.reset()   # fresh conversation with the new persona
    if MEM is not None:
        MEM.set_avatar(entry["id"])          # память своя для каждого аватара
        LLM.memory_text = MEM.text
    # Match TTS voice to gender so the avatar sounds plausible.
    # MultiTTS keeps Phonon (en) and Piper (ru) voices in sync; plain PhononTTS
    # only knows set_voice.
    if TTS is not None:
        if hasattr(TTS, "set_gender"):
            TTS.set_gender(gender)
            if hasattr(TTS, "set_ru_voice"):
                TTS.set_ru_voice(entry.get("voice"))
        else:
            voice = (PhononTTS.DEFAULT_VOICE_MALE if gender == "male"
                     else PhononTTS.DEFAULT_VOICE_FEMALE)
            TTS.set_voice(voice)
    CURRENT_AVATAR = {"id": entry["id"], "file": entry["file"],
                      "name": display_name, "gender": gender,
                      "voice": entry.get("voice"),
                      "turn": dict(entry.get("turn", {}))}
    _apply_turn_llm()
    log.info(f"switched to avatar id={entry['id']} name={display_name!r} gender={gender}")
    return web.json_response({"ok": True, "current": CURRENT_AVATAR})


RECORDINGS_DIR = ROOT / "recordings"
MAX_REC_BYTES = 1024 * 1024 * 1024  # 1 GB safety cap per upload


# ── Admin API: create / edit / delete avatars, photos, voices, knowledge bases ──

def _reapply_active_avatar(entry: dict):
    """Live-reapply an edited avatar when it is the currently active one."""
    global CURRENT_AVATAR
    if entry["id"] != CURRENT_AVATAR.get("id"):
        return
    CURRENT_AVATAR = {**CURRENT_AVATAR, "name": entry["name"],
                      "gender": entry.get("gender", "female"),
                      "file": entry["file"],
                      "turn": dict(entry.get("turn", {}))}
    _apply_prompt()
    if TTS is not None:
        if hasattr(TTS, "set_gender"):
            TTS.set_gender(entry.get("gender"))
            if hasattr(TTS, "set_ru_voice"):
                TTS.set_ru_voice(entry.get("voice"))
        _apply_turn_llm()


async def admin_page(request):
    html_path = ROOT / "voicechat" / "admin.html"
    if not html_path.exists():
        return web.Response(text="admin.html missing", status=500)
    return web.Response(text=html_path.read_text(encoding="utf-8"),
                        content_type="text/html")


async def get_avatar(request):
    entry = _avatar_by_id(request.match_info["id"])
    if entry is None:
        return web.json_response({"error": "not found"}, status=404)
    return web.json_response(entry)


async def create_avatar(request):
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "json required"}, status=400)
    name = (data.get("name") or "").strip()
    if not name:
        return web.json_response({"error": "укажите имя аватара"}, status=400)
    aid = _slug(data.get("id") or name)
    if _avatar_by_id(aid) is not None:
        aid = f"{aid}-{int(time.time()) % 100000}"
    gender = "male" if str(data.get("gender", "female")).lower().startswith("m") else "female"
    entry = {"id": aid, "file": f"{aid}.jpg", "name": name, "gender": gender,
             "voice": (data.get("voice") or "").strip() or ("aidar" if gender == "male" else "xenia"),
             "persona": (data.get("persona") or "").strip(), "custom": True}
    AVATAR_CATALOG.append(entry)
    _save_avatar_store()
    log.info(f"admin: created avatar {aid!r} name={name!r}")
    return web.json_response({"ok": True, "avatar": _avatar_public(entry)})


async def update_avatar(request):
    entry = _avatar_by_id(request.match_info["id"])
    if entry is None:
        return web.json_response({"error": "not found"}, status=404)
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "json required"}, status=400)
    if "name" in data:
        nm = str(data["name"]).strip()
        if not nm:
            return web.json_response({"error": "имя не может быть пустым"}, status=400)
        entry["name"] = nm
    if "gender" in data:
        entry["gender"] = ("male" if str(data["gender"]).lower().startswith("m")
                           else "female")
    if "voice" in data:
        entry["voice"] = str(data["voice"] or "").strip() or None
    if "persona" in data:
        entry["persona"] = str(data["persona"] or "").strip()
    if "turn" in data and isinstance(data["turn"], dict):
        entry["turn"] = {**DEFAULT_TURN, **entry.get("turn", {}), **data["turn"]}
    entry["_edited"] = True
    _save_avatar_store()
    _reapply_active_avatar(entry)
    log.info(f"admin: updated avatar {entry['id']!r} fields={sorted(data)}")
    return web.json_response({"ok": True, "avatar": _avatar_public(entry)})


async def delete_avatar(request):
    entry = _avatar_by_id(request.match_info["id"])
    if entry is None:
        return web.json_response({"error": "not found"}, status=404)
    if entry["id"] == CURRENT_AVATAR.get("id"):
        return web.json_response({"error": "нельзя удалить активный аватар — сначала переключитесь"},
                                 status=400)
    AVATAR_CATALOG.remove(entry)
    AVATAR_TENSORS.pop(entry["id"], None)
    _save_avatar_store()
    log.info(f"admin: deleted avatar {entry['id']!r} (файлы фото/базы оставлены)")
    return web.json_response({"ok": True,
                              "note": "файлы портрета и базы знаний остались на диске"})


async def upload_avatar_photo(request):
    entry = _avatar_by_id(request.match_info["id"])
    if entry is None:
        return web.json_response({"error": "not found"}, status=404)
    body = await request.read()
    if len(body) < 1024:
        return web.json_response({"error": "файл слишком маленький или пустой"}, status=400)
    import io
    from PIL import Image
    try:
        Image.open(io.BytesIO(body)).verify()
        img = Image.open(io.BytesIO(body)).convert("RGB")
    except Exception:
        return web.json_response({"error": "не удалось прочитать изображение (нужен jpg/png)"},
                                 status=400)
    dest = ROOT / "data" / entry["file"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.thumbnail((1440, 1440))
    img.save(dest, "JPEG", quality=92)
    AVATAR_TENSORS.pop(entry["id"], None)
    note = ""
    if entry["id"] == CURRENT_AVATAR.get("id") and AVATAR_WORKER is not None:
        try:
            loop = asyncio.get_running_loop()
            tensor = await loop.run_in_executor(None, _preprocess_avatar, dest)
            AVATAR_WORKER.avatar_ref = tensor
            note = "применено к текущей сессии"
        except Exception as e:
            log.exception("photo preprocess failed")
            note = f"сохранено, но живой предпросмотр не обновился: {e}"
    log.info(f"admin: photo for {entry['id']!r} saved → {dest.name}")
    return web.json_response({"ok": True, "file": entry["file"], "note": note})


async def upload_avatar_kb(request):
    entry = _avatar_by_id(request.match_info["id"])
    if entry is None:
        return web.json_response({"error": "not found"}, status=404)
    body = await request.read()
    fname = request.query.get("name", "документ.txt")
    if not body:
        return web.json_response({"error": "пустой файл"}, status=400)
    if body[:5] == b"%PDF-":
        return web.json_response(
            {"error": "PDF пока не принимается — экспортируйте текст в .txt и загрузите его"},
            status=415)
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        text = body.decode("cp1251", errors="ignore")
    from voicechat import rag
    loop = asyncio.get_running_loop()
    try:
        n = await loop.run_in_executor(None, rag.ingest_text, entry["id"], text, fname)
    except Exception as e:
        log.exception("kb ingest failed")
        return web.json_response({"error": f"индексация не удалась: {e}"}, status=502)
    return web.json_response({"ok": True, "chunks": n})


async def clear_avatar_kb(request):
    entry = _avatar_by_id(request.match_info["id"])
    if entry is None:
        return web.json_response({"error": "not found"}, status=404)
    from voicechat import rag
    d = rag.kb_dir(entry["id"])
    for f in ("chunks.jsonl", "emb.npy"):
        (d / f).unlink(missing_ok=True)
    rag.invalidate(entry["id"])
    return web.json_response({"ok": True})


async def avatar_kb_info(request):
    entry = _avatar_by_id(request.match_info["id"])
    if entry is None:
        return web.json_response({"error": "not found"}, status=404)
    from voicechat import rag
    st = rag.kb_stats(entry["id"])
    cites, cj = [], rag.kb_dir(entry["id"]) / "chunks.jsonl"
    if cj.exists():
        seen = set()
        with cj.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    c = json.loads(line).get("cite", "")
                    if c and c not in seen:
                        seen.add(c)
                        cites.append(c)
    return web.json_response({**st, "sources": cites})


async def list_voices(request):
    engine = _ru_engine_key()
    entry = _avatar_by_id(CURRENT_AVATAR.get("id")) or {}
    voices = VOICE_CATALOG[engine]
    if engine != "qwen3":
        # Клоны живут в Qwen3-воркере, но tts.py маршрутирует любой clone_*
        # туда независимо от движка по умолчанию — показываем их всегда.
        voices = voices + [v for v in VOICE_CATALOG["qwen3"]
                           if str(v["id"]).startswith("clone_")]
    return web.json_response({"engine": engine, "voices": voices,
                              "current": CURRENT_AVATAR.get("voice") or entry.get("voice")})


async def upload_recording(request):
    """Accept a dialogue recording (webm blob) from the browser.

    The client POSTs the raw body to /recording?name=...; we sanitize the
    name, force the .webm extension and store under recordings/."""
    raw = request.query.get("name", "")
    safe = "".join(c for c in raw if c.isascii() and (c.isalnum() or c in "-_."))
    safe = safe.rsplit(".", 1)[0] if "." in safe else safe
    fname = f"{time.strftime('%Y%m%d-%H%M%S')}_{safe or 'rec'}.webm"
    RECORDINGS_DIR.mkdir(exist_ok=True)
    path = RECORDINGS_DIR / fname
    size = 0
    with open(path, "wb") as f:
        while True:
            chunk = await request.content.read(1 << 20)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_REC_BYTES:
                break
            f.write(chunk)
    if size == 0 or size > MAX_REC_BYTES:
        path.unlink(missing_ok=True)
        return web.json_response(
            {"error": "empty" if size == 0 else "too large"},
            status=400 if size == 0 else 413)
    log.info(f"recording saved: {fname} ({size / 1048576:.1f} MB)")
    mp4_name = await convert_recording_to_mp4(path, fname)
    if mp4_name:
        return web.json_response({"ok": True, "file": f"recordings/{mp4_name}", "bytes": size})
    return web.json_response({"ok": True, "file": f"recordings/{fname}", "bytes": size})


FFMPEG_BIN = "/opt/homebrew/bin/ffmpeg"


async def get_recording(request):
    """Serve a finished recording file (mp4 preferred) to the browser."""
    raw = request.match_info["name"]
    safe = "".join(c for c in raw if c.isascii() and (c.isalnum() or c in "-_."))
    if "." not in safe or not safe.rsplit(".", 1)[-1] in ("mp4", "webm"):
        return web.json_response({"error": "bad name"}, status=400)
    path = (RECORDINGS_DIR / safe).resolve()
    if not path.name == safe or not path.is_file() or RECORDINGS_DIR not in path.parents:
        return web.json_response({"error": "not found"}, status=404)
    return web.FileResponse(
        path, headers={"Content-Disposition": f'attachment; filename="{safe}"'})


async def convert_recording_to_mp4(webm_path: Path, webm_name: str) -> str | None:
    """Remux/transcode an uploaded webm into a standard MP4 (H.264 + AAC).

    Uses the Apple Silicon hardware encoder (h264_videotoolbox) and falls back
    to libx264. On success the original webm is deleted and the new .mp4 name
    is returned; on any failure the webm is kept and None is returned.
    """
    mp4_path = webm_path.with_suffix(".mp4")
    ffmpeg = FFMPEG_BIN if Path(FFMPEG_BIN).exists() else None
    if ffmpeg is None:
        import shutil
        ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        log.warning("recording: ffmpeg not found, keeping webm")
        return None
    try:
        proc = await asyncio.create_subprocess_exec(
            ffmpeg, "-y", "-loglevel", "error", "-i", str(webm_path),
            "-c:v", "h264_videotoolbox", "-b:v", "3M",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
            str(mp4_path),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
        _, err = await asyncio.wait_for(proc.communicate(), timeout=600)
        if proc.returncode != 0:
            log.warning(f"recording: videotoolbox encode failed ({err[-300:]!r}), trying libx264")
            proc = await asyncio.create_subprocess_exec(
                ffmpeg, "-y", "-loglevel", "error", "-i", str(webm_path),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                str(mp4_path),
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
            _, err = await asyncio.wait_for(proc.communicate(), timeout=900)
        if proc.returncode == 0 and mp4_path.exists() and mp4_path.stat().st_size > 0:
            webm_path.unlink(missing_ok=True)
            new_name = mp4_path.name
            log.info(f"recording converted to mp4: {new_name} "
                     f"({mp4_path.stat().st_size / 1048576:.1f} MB)")
            return new_name
        log.error(f"recording: mp4 conversion failed (rc={proc.returncode}), keeping webm")
        mp4_path.unlink(missing_ok=True)
        return None
    except asyncio.TimeoutError:
        log.error("recording: mp4 conversion timed out, keeping webm")
        mp4_path.unlink(missing_ok=True)
        return None
    except Exception as e:  # noqa: BLE001
        log.error(f"recording: mp4 conversion error: {e}, keeping webm")
        mp4_path.unlink(missing_ok=True)
        return None


async def offer(request):
    init_singletons()

    # Belt-and-suspenders: also clear LLM history here. If the previous
    # session didn't close cleanly (crash, abandoned tab, etc.) sess.close()
    # may not have run; this guarantees fresh conversation per /offer.
    if LLM is not None:
        LLM.reset()
    _reset_person()

    params = await request.json()
    offer_desc = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

    # Empty ice servers list = skip STUN. For local/LAN delivery the host
    # candidates alone are enough and we don't pay ~1 s waiting for STUN.
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    PCS.add(pc)
    session_id = f"s{len(SESSIONS)+1}"
    sess = Session(session_id)
    SESSIONS[session_id] = sess
    log.info(f"[{session_id}] new peer connection")

    @pc.on("track")
    def on_track(track):
        log.info(f"[{session_id}] inbound track: {track.kind}")
        if track.kind == "audio":
            sess.add_task(asyncio.create_task(consume_mic(track, sess)))
        elif track.kind == "video":
            # Frames feed session.last_raw_frame for the vision skill
            # (rate-limited, face-crop in executor). Avatar generation
            # itself still uses zeroed user motion.
            sess.add_task(asyncio.create_task(consume_webcam(track, sess)))

    @pc.on("datachannel")
    def on_datachannel(channel):
        log.info(f"[{session_id}] data channel: {channel.label}")
        if channel.label == "chat":
            sess.chat_ch = channel
            @channel.on("message")
            def on_chat_msg(msg):
                try:
                    data = json.loads(msg)
                except Exception:
                    return
                t = data.get("type")
                if t == "barge-in":
                    sess.barge_in_enabled = bool(data.get("enabled", True))
                    log.info(f"[{session_id}] barge-in {'enabled' if sess.barge_in_enabled else 'disabled'}")
                elif t == "mute-mic":
                    sess.mic_muted = bool(data.get("muted", False))
                    log.info(f"[{session_id}] mic {'muted' if sess.mic_muted else 'unmuted'}")
                elif t == "config":
                    key = data.get("key"); value = data.get("value")
                    if key == "lipsync":
                        # milliseconds in from the client; store as seconds
                        sess.lipsync_offset_s = float(value) / 1000.0
                        log.info(f"[{session_id}] lipsync offset = {value:.0f} ms")
                        return
                    if sess.vad is None: return
                    cfg = sess.vad.cfg
                    if key == "rms":
                        cfg.rms_gate = float(value)
                    elif key == "prob":
                        cfg.speech_prob_threshold = float(value)
                    elif key == "enter":
                        # seconds → chunks (32 ms each)
                        cfg.enter_speech_frames = max(1, int(round(float(value) * 1000 / 32)))
                    log.info(f"[{session_id}] config {key}={value} → "
                             f"rms={cfg.rms_gate} prob={cfg.speech_prob_threshold} "
                             f"enter={cfg.enter_speech_frames}")

    @pc.on("connectionstatechange")
    async def on_state():
        log.info(f"[{session_id}] pc state: {pc.connectionState}")
        if pc.connectionState in ("failed", "closed", "disconnected"):
            await sess.close()
            SESSIONS.pop(session_id, None)
            PCS.discard(pc)
            try: await pc.close()
            except: pass

    # Hand this session's rings to the persistent avatar worker
    sess.worker = AVATAR_WORKER   # reference so sess.close() can call end_session()
    def _on_reanchor():
        try: sess.chat_ch and sess.chat_ch.send(json.dumps({"type": "log", "text": "reanchor"}))
        except Exception: pass
    AVATAR_WORKER.start_session(
        uv_ring=sess.user_video_ring,
        af_ring=sess.avatar_audio_feat_ring,
        pcm_ring=sess.avatar_audio_pcm_ring,
        out_q=sess.out_video_q,
        now_fn=sess.now,
        playhead_fn=lambda: sess.video_playhead,
        on_reanchor=_on_reanchor,
    )

    # Start VAD/turn detect
    sess.vad = make_vad(sess)
    sess.add_task(asyncio.create_task(sess.vad.run()))

    # Mount outbound tracks
    pc.addTrack(AvatarVideoTrack(sess))
    pc.addTrack(AvatarAudioTrack(sess))

    await pc.setRemoteDescription(offer_desc)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    # Prune the candidate pool before replying. Removes IPv6 link-local
    # (fe80:/fd*:), Docker bridge (172.17.*, 172.18.*), Tailscale (100.64/10),
    # and the loopback-stun placeholder. Dramatically cuts the connectivity-
    # check time because the browser isn't trying every path.
    sdp = _trim_ice_candidates(pc.localDescription.sdp)
    return web.json_response({"sdp": sdp, "type": pc.localDescription.type})


def _trim_ice_candidates(sdp: str) -> str:
    """Drop candidate lines we don't want the browser to bother with."""
    kept = []
    dropped = 0
    for line in sdp.splitlines():
        if line.startswith("a=candidate:"):
            lower = line.lower()
            drop = (
                " fe80:" in lower or                # IPv6 link-local
                " fd" in lower.split(" typ ")[0] or  # IPv6 ULA (Tailscale, etc.)
                " 172.17." in line or " 172.18." in line or   # Docker
                " 100." in line or                 # Tailscale CGNAT / carrier-NAT
                " 169.254." in line                # IPv4 link-local
            )
            if drop:
                dropped += 1
                continue
        kept.append(line)
    if dropped:
        log.info(f"ICE: trimmed {dropped} candidate(s) from answer SDP")
    return "\r\n".join(kept) + "\r\n"


async def on_shutdown(app):
    await asyncio.gather(*[s.close() for s in SESSIONS.values()], return_exceptions=True)
    await asyncio.gather(*[pc.close() for pc in PCS], return_exceptions=True)
    SESSIONS.clear(); PCS.clear()
    if LLM: await LLM.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("AF_PORT", 8082)))
    ap.add_argument("--host", default="0.0.0.0")
    # Default: single-GPU mode — avatar + aux share cuda:0, even when 2 cards
    # are visible. Pass --dual-gpu to split (avatar on cuda:1, aux on cuda:0).
    # Also settable via AF_SINGLE_GPU=0 / AF_SINGLE_GPU=1.
    ap.add_argument("--dual-gpu", action="store_true",
                    help="Split onto 2 GPUs: avatar on cuda:1, aux on cuda:0. Default is single-GPU on cuda:0.")
    args = ap.parse_args()
    # Single-gpu defaults to True unless --dual-gpu is passed or AF_SINGLE_GPU=0 is set.
    env_single = os.environ.get("AF_SINGLE_GPU")
    if env_single is not None:
        single_gpu = env_single == "1"
    else:
        single_gpu = not args.dual_gpu

    # Eager singleton load so first browser doesn't eat warmup
    init_singletons(single_gpu=single_gpu)
    # Mic denoiser ONNX warmup off-thread (idempotent, no-op if AF_DENOISE=0)
    threading.Thread(target=denoise_prewarm, daemon=True).start()

    # Ollama model pinning: the shared pool evicts the chat model (10 GB cold
    # reload = multi-minute stall = silent avatar, seen 09.12). /v1 ignores
    # per-request keep_alive, so re-pin via the native API on a loop.
    def _llm_keepalive_loop():
        from voicechat.llm import llm_keepalive_once
        while True:
            llm_keepalive_once()
            time.sleep(900)

    threading.Thread(target=_llm_keepalive_loop, daemon=True).start()

    app = web.Application(client_max_size=64 * 1024 * 1024)   # фото и базы через /admin
    app.router.add_get("/", index)
    app.router.add_get("/admin", admin_page)
    app.router.add_get("/avatar-ref.jpg", avatar_ref)
    app.router.add_get("/avatars", list_avatars)
    app.router.add_get("/avatars/{id}", get_avatar)
    app.router.add_post("/avatars", create_avatar)
    app.router.add_put("/avatars/{id}", update_avatar)
    app.router.add_delete("/avatars/{id}", delete_avatar)
    app.router.add_post("/avatars/{id}/photo", upload_avatar_photo)
    app.router.add_post("/avatars/{id}/kb", upload_avatar_kb)
    app.router.add_post("/avatars/{id}/kb/clear", clear_avatar_kb)
    app.router.add_get("/avatars/{id}/kb", avatar_kb_info)
    app.router.add_get("/voices", list_voices)
    app.router.add_get("/provider", provider_info)
    app.router.add_post("/provider", provider_switch)
    app.router.add_get("/memory", memory_stats)
    app.router.add_get("/memory/dialog", dialog_memory)
    app.router.add_post("/memory/flush", memory_flush)
    app.router.add_get("/thumb/{id}", thumb)
    app.router.add_post("/set-avatar", set_avatar)
    app.router.add_post("/recording", upload_recording)
    app.router.add_get("/recordings/{name}", get_recording)
    app.router.add_post("/offer", offer)
    app.on_shutdown.append(on_shutdown)

    log.info(f"voice-chat server listening on http://<host>:{args.port}")
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
