"""Avatar vision: describe the interlocutor's webcam frame via a local VLM.

Sends a downscaled JPEG of the frame to Ollama (/api/generate, qwen2.5vl by
default) and returns a one-paragraph RU description. Stdlib HTTP only — no
new dependencies. Any error or timeout returns None (never raises), so the
reply pipeline degrades to a normal "I can't see" answer.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import urllib.request

import cv2
import numpy as np

log = logging.getLogger("af-vision")

OLLAMA_URL = "http://127.0.0.1:11434"
MODEL = os.environ.get("AF_VISION_MODEL", "qwen2.5vl:7b")
MAX_SIDE = 512
JPEG_QUALITY = 80

SCENE_PROMPT = (
    "Ты система зрения аватара. Опиши кадр одним абзацем: человек (внешность, "
    "одежда, выражение лица, поза), что держит в руках, фон и освещение. "
    "Только видимые факты, без домыслов. Если людей не видно — опиши сцену."
)


def describe_scene(img_rgb: np.ndarray, timeout_s: float = 8.0) -> str | None:
    """One-paragraph scene description of an RGB frame, or None on any failure."""
    try:
        h, w = img_rgb.shape[:2]
        scale = MAX_SIDE / max(h, w)
        if scale < 1:
            img_rgb = cv2.resize(img_rgb, (round(w * scale), round(h * scale)),
                                 interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            return None
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        payload = json.dumps({
            "model": MODEL,
            "prompt": SCENE_PROMPT,
            "images": [b64],
            "stream": False,
            "options": {"temperature": 0.3},
        }).encode("utf-8")
        req = urllib.request.Request(f"{OLLAMA_URL}/api/generate", data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            data = json.loads(r.read().decode("utf-8"))
        text = (data.get("response") or "").strip()
        return text or None
    except Exception:
        log.warning("vision: describe_scene failed", exc_info=True)
        return None
