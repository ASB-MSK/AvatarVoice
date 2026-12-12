"""
reply_pipeline: run LLM → Phonon TTS → wav2vec batch → write to avatar rings.

Runs as an asyncio task. On barge-in the surrounding code cancels this task;
the cancellation propagates through the generators cleanly.
"""
from __future__ import annotations

import asyncio
import logging
import os as _os
import sys as _sys
import time
from typing import Callable

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import numpy as np
import torch

from voicechat import rag
from voicechat import vision
from voicechat.llm import VLLMClient
from voicechat.tts import PhononTTS, resample_to_16k, resample_to_48k
from voicechat.rings import AudioRing, FeatureRing

log = logging.getLogger("af-reply")


import re as _re
_SPEAKABLE = _re.compile(r"[A-Za-z0-9\u0400-\u04FF]")
# Strip emoji + pictographic symbols before TTS. Phonon ignores them, but
# other TTS engines sometimes vocalize the emoji name ("sparkle emoji"),
# which is never what you want in a voice chat. Coverage: Misc Symbols
# (U+2600–26FF), Dingbats (U+2700–27BF), and the Supplementary Planes
# where most emoji live (U+1F000–1FFFF). Also strip variation selectors.
_EMOJI = _re.compile(
    r"[\U0001F000-\U0001FFFF☀-➿️‍]+"
)

# Markdown -> plain speech. Страховка: LLM не должен давать разметку в
# репликах, но "**привет**" или "[ссылка](url)" иначе уходят в TTS как
# артефакты чтения вслух.
_MD_LINK = _re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_MARK = _re.compile(r"[*_`]{1,3}")
_MD_HEAD = _re.compile(r"^\s*#{1,6}\s+", _re.M)
_MD_BULLET = _re.compile(r"^\s*[-•]\s+", _re.M)

# Vision intent: user asks what the avatar sees / how they look. RU+EN,
# case-insensitive, searched anywhere in the STT text (filler words and
# punctuation around the phrase are fine; commas between words tolerated).
_VISION_TRIGGERS = [
    r"что[\s,]+(?:ты[\s,]+)?(?:сейчас[\s,]+)?(?:видишь|видишь[\s,]+ли[\s,]+ты)",
    r"как[\s,]+я[\s,]+(?:выгляжу|себе[\s,]+выгляжу)",
    r"что[\s,]+на[\s,]+мне",
    r"опи[шс]\w*[\s,]+(?:мне[\s,]+)?(?:меня|мо[её]|себя|как[\s,]+я)",
    r"что[\s,]+вокруг",
    r"видишь[\s,]+меня",
    r"ты[\s,]+(?:меня[\s,]+|сейчас[\s,]+)?видишь",
    r"что[\s,]+я[\s,]+(?:сейчас[\s,]+)?(?:делаю|показыва|держу)",
    r"(?:посмотри|взгляни)[\s,]+(?:ещ[её]+\s+раз[\s,]+)?(?:на[\s,]+)?(?:меня|мо[её]|как|что)",
    r"(?:на|перед|в|через)[\s,]+камер",
    r"выражение[\s,]+лица",
    r"мимик",
    r"what[\s,]+do[\s,]+you[\s,]+see",
    r"how[\s,]+do[\s,]+i[\s,]+look",
    r"what[\s,]+am[\s,]+i[\s,]+doing",
    r"look[\s,]+at[\s,]+me",
]
_VISION_RE = _re.compile("|".join(f"(?:{p})" for p in _VISION_TRIGGERS), _re.IGNORECASE)

# Единая громкость всех движков (Silero/Kokoro/Qwen3/Phonon играют разно).
_TARGET_RMS = float(_os.environ.get("AF_TTS_RMS_TARGET", "0.135"))


def _strip_emoji(text: str) -> str:
    return _EMOJI.sub("", text)


def _clean_for_tts(text: str) -> str:
    out = _MD_LINK.sub(r"\1", text)
    out = _MD_HEAD.sub("", out)
    out = _MD_BULLET.sub("", out)
    out = _MD_MARK.sub("", out)
    return _strip_emoji(out)


def _normalize_rms(audio: np.ndarray, target: float | None = None) -> np.ndarray:
    """Bring any engine's phrase to a common loudness, then peak-limit at -0.09 dBFS."""
    if audio.size == 0:
        return audio
    t = _TARGET_RMS if target is None else target
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    if rms < 1e-6:
        return audio
    out = audio * max(0.25, min(4.0, t / rms))
    peak = float(np.max(np.abs(out)))
    if peak > 0.99:
        out = out * (0.99 / peak)
    return out.astype(np.float32)

async def speak_phrase(
    phrase: str,
    tts: PhononTTS,
    af_model,
    feat_ring: FeatureRing,
    pcm_ring: AudioRing,
    now_fn: Callable[[], float],
    device: str = "cuda",
    worker=None,   # AvatarWorker: if set, delegate wav2vec to worker thread
) -> None:
    """Synthesize `phrase` → normalize → 16k (wav2vec) + native-rate 48k (transport).

    Кольцо pcm_ring теперь 48 кГц: в него уходит один раз пересэмплированный
    whole-phrase сигнал, а не 16 кГц, который транспорт досчитывал бы на 20-мс
    чанки (полоса 8 кГц + щелчки на стыках). 16k нужен только wav2vec-энкодеру.
    """
    if not _SPEAKABLE.search(phrase):
        log.info(f"skipping non-speakable phrase: {phrase!r}")
        return
    # Strip emojis/markdown before TTS (belt-and-suspenders defensive hygiene).
    phrase_tts = _clean_for_tts(phrase).strip() or phrase
    chunks = []
    async for c in tts.stream(phrase_tts):
        chunks.append(c)
    if not chunks:
        return
    audio_f32 = _normalize_rms(np.concatenate(chunks))
    src_sr = getattr(tts, "last_sample_rate", None) or getattr(tts, "sample_rate", 24000)
    audio_16k = resample_to_16k(audio_f32, src_sr)
    audio_48k = resample_to_48k(audio_f32, src_sr)
    if worker is not None:
        worker.submit_tts(phrase, audio_16k, audio_48k)
        log.info(f"phrase={phrase[:60]!r} audio={audio_16k.size/16000:.2f}s  (submitted to worker)")
        return

    # --- Legacy fallback (wav2vec on this thread) — not used in voice-chat demo ---
    n_video_frames = audio_16k.size * 25 // 16000
    if n_video_frames <= 0:
        return
    audio_16k = audio_16k[:n_video_frames * 640]
    audio_48k = audio_48k[:n_video_frames * 1920]
    t0 = time.perf_counter()
    audio_tensor = torch.from_numpy(audio_16k).unsqueeze(0).to(device)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        feats = af_model.audio_encoder.inference(audio_tensor, seq_len=n_video_frames)
    feats_np = feats[0].float().cpu().numpy()
    t_wav2vec = (time.perf_counter() - t0) * 1000
    target_ts = max(feat_ring.write_ts, pcm_ring.write_ts, now_fn())
    feat_ring.write(feats_np, start_ts=target_ts)
    pcm_ring.write(audio_48k, start_ts=target_ts)
    log.info(f"phrase={phrase[:60]!r} audio={audio_16k.size/16000:.2f}s  "
             f"wav2vec={t_wav2vec:.0f}ms  scheduled@{target_ts:.2f}")


async def _rag_context(user_text: str, avatar_id: str = "") -> str:
    """Retrieve the avatar's own KB excerpts for this turn; "" when nothing fits.

    Runs in a thread so the ~100 ms embed call never blocks the event loop
    (audio transport keeps streaming). Any RAG failure degrades to a normal
    reply without context. A KB belongs to exactly one avatar: others get "".
    """
    t0 = time.perf_counter()
    try:
        ctx = await asyncio.to_thread(rag.build_context, user_text, avatar_id)
    except Exception:
        log.warning("rag: retrieve failed; replying without context", exc_info=True)
        return ""
    dt = (time.perf_counter() - t0) * 1000
    log.info(f"rag: {str(len(ctx)) + ' chars' if ctx else 'no context'} in {dt:.0f}ms")
    return ctx


async def _vision_context(user_text: str, raw_frame: np.ndarray | None) -> str | None:
    """Describe the webcam frame when the user asks what the avatar sees.

    Same pattern as _rag_context: thread offload, degrade to no context on
    any failure (the avatar then honestly says it can't see, normal path).
    """
    if raw_frame is None or not _VISION_RE.search(user_text):
        return None
    t0 = time.perf_counter()
    try:
        obs = await asyncio.to_thread(vision.describe_scene, raw_frame)
    except Exception:
        log.warning("vision: describe failed; replying without context", exc_info=True)
        return None
    dt = (time.perf_counter() - t0) * 1000
    log.info(f"vision: {str(len(obs)) + ' chars' if obs else 'no description'} in {dt:.0f}ms")
    return obs


async def reply_pipeline(
    user_text: str,
    llm: VLLMClient,
    tts: PhononTTS,
    af_model,
    feat_ring: FeatureRing,
    pcm_ring: AudioRing,
    now_fn: Callable[[], float],
    device: str = "cuda",
    worker=None,
    on_phrase: Callable[[str], None] | None = None,
    raw_frame: np.ndarray | None = None,
    avatar_id: str = "",
) -> None:
    """LLM → TTS → submit audio to avatar worker (wav2vec runs there).

    `on_phrase` fires after each phrase is successfully queued for audio,
    so callers (e.g. the chat UI) stay in sync with what the avatar will
    actually say — even if a barge-in cancels mid-reply.
    """
    log.info(f"reply_pipeline: user={user_text!r}")
    rag_context = await _rag_context(user_text, avatar_id)
    vision_context = await _vision_context(user_text, raw_frame)
    batcher = VLLMClient.phrase_batcher()
    t0 = time.perf_counter()
    first_phrase_t = None
    n_phrases = 0

    async def _handle(phrase: str) -> None:
        nonlocal first_phrase_t, n_phrases
        if first_phrase_t is None:
            first_phrase_t = time.perf_counter() - t0
        n_phrases += 1
        await speak_phrase(phrase, tts, af_model, feat_ring, pcm_ring, now_fn, device, worker=worker)
        if on_phrase is not None and _SPEAKABLE.search(phrase):
            try: on_phrase(phrase)
            except Exception:
                log.exception("on_phrase callback failed")

    try:
        async for frag in llm.stream(user_text, rag_context=rag_context, vision_context=vision_context):
            for phrase in batcher(frag):
                await _handle(phrase)
        for phrase in batcher.flush():
            await _handle(phrase)
        dt = time.perf_counter() - t0
        log.info(f"reply_pipeline done: {n_phrases} phrases in {dt*1000:.0f}ms  "
                 f"first-phrase-ready {first_phrase_t*1000 if first_phrase_t else -1:.0f}ms")
    except asyncio.CancelledError:
        log.info(f"reply_pipeline cancelled (barge-in). had delivered {n_phrases} phrases.")
        raise


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "avatarforcing"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    async def main():
        # Need the AvatarForcing model's audio_encoder
        from inference import InferenceAgent
        from omegaconf import OmegaConf
        class Opt: pass
        opt = Opt()
        cfg = OmegaConf.load("configs/inference.yaml")
        for k, v in cfg.items(): setattr(opt, k, v)
        opt.infer_config="configs/inference.yaml"; opt.mae_ckpt_path="pretrained_dir/motion_autoencoder.pth"
        opt.ckpt_path="pretrained_dir/flow_transformer.pth"; opt.rank=0; opt.ngpus=1
        opt.result_dir="results/reply_test"; opt.compile=False; opt.warmup=0
        os.makedirs(opt.result_dir, exist_ok=True)
        agent = InferenceAgent(opt)

        llm = VLLMClient(model="cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit")
        tts = PhononTTS()
        feat_ring = FeatureRing(capacity_seconds=30.0, fps=25, dim=512)
        pcm_ring  = AudioRing(capacity_seconds=30.0, sample_rate=16000)
        now = lambda: time.monotonic()
        t_start = now()
        now_rel = lambda: now() - t_start

        for turn in ["Hi!", "Tell me a one-sentence fun fact about octopuses."]:
            await reply_pipeline(turn, llm, tts, agent.G, feat_ring, pcm_ring, now_rel)
            print(f"\n[feat_ring write_ts={feat_ring.write_ts:.2f}]")
            print(f"[pcm_ring write_ts={pcm_ring.write_ts:.2f}]")
        await llm.close()
    asyncio.run(main())
