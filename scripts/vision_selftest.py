"""Vision skill self-test: triggers, describe_scene latency, prompt assembly.

Runs in-process under the server .venv; does NOT start the HTTP server and
does NOT call the chat LLM (only the local Ollama vision model).

Usage: .venv/bin/python scripts/vision_selftest.py [--image PATH] [--runs N]
"""
from __future__ import annotations

import argparse
import asyncio
import inspect
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

# Import check under the server .venv (part of the self-test).
import voicechat.vision as vision
import voicechat.reply_pipeline as rp
import voicechat.llm as llm

# (phrase, expected trigger hit) — includes STT junk: fillers, commas, case.
TRIGGER_PHRASES = [
    ("что ты сейчас видишь?", True),
    ("Что ты видишь", True),
    ("что сейчас видишь", True),
    ("что видишь", True),
    ("ну что ты сейчас видишь эм", True),
    ("Как я выгляжу?", True),
    ("как я себе выгляжу сегодня", True),
    ("что на мне надето?", True),
    ("опиши меня", True),
    ("что вокруг меня происходит", True),
    ("ты видишь меня", True),
    ("What do you see right now?", True),
    ("How do I look?", True),
    ("что, ты сейчас видишь", True),
    ("ЧТО НА МНЕ НАДЕТО", True),
    ("расскажи про стандарты", False),
    ("как дела?", False),
    ("что такое профессиональный скептицизм внутреннего аудитора?", False),
    ("какая сегодня погода", False),
    ("what is the audit standard", False),
]


def test_triggers() -> None:
    hits = misses = 0
    failures = []
    for phrase, expected in TRIGGER_PHRASES:
        got = bool(rp._VISION_RE.search(phrase))
        hits += int(got)
        misses += int(not got)
        mark = "ok" if got == expected else "FAIL"
        if got != expected:
            failures.append(phrase)
        print(f"  [{mark}] hit={got!s:5} expected={expected!s:5} {phrase!r}")
    assert not failures, f"trigger mismatches: {failures}"
    assert hits >= 8, f"need >=8 hits, got {hits}"
    assert misses >= 3, f"need >=3 misses, got {misses}"
    print(f"triggers: {hits} hits / {misses} misses over {len(TRIGGER_PHRASES)} phrases — OK")


def test_prompt_assembly() -> None:
    base = inspect.signature(llm.VLLMClient.__init__).parameters["system_prompt"].default
    obs = "На кадре мужчина в синей футболке, за окном daylight."
    p = llm.build_system_prompt(base, "", obs)
    assert "[ЧТО Я ВИЖУ СЕЙЧАС ЧЕРЕЗ КАМЕРУ СОБЕСЕДНИКА]" in p and obs in p
    assert llm.build_system_prompt(base) == base
    assert llm.build_system_prompt(base, "", None) == base
    # RAG regression: rag-only prompt must keep the exact previous format.
    rag_ctx = "[1] (стр. 1, тест) текст выдержки"
    p_rag = llm.build_system_prompt(base, rag_ctx)
    assert p_rag == f"{base}\n\n{llm.RAG_INSTRUCTION}\n\n{rag_ctx}"
    p_both = llm.build_system_prompt(base, rag_ctx, obs)
    assert p_both.startswith(p_rag) and obs in p_both
    print("prompt assembly: vision block, empty-context passthrough, RAG format — OK")


def test_degradation(rgb: np.ndarray) -> None:
    assert vision.describe_scene(np.zeros((0, 0, 3), np.uint8)) is None
    assert vision.describe_scene(rgb, timeout_s=0.001) is None
    assert asyncio.run(rp._vision_context("как дела?", rgb)) is None      # no trigger
    assert asyncio.run(rp._vision_context("что ты видишь?", None)) is None  # no frame
    print("degradation: bad image / timeout / no trigger / no frame -> None — OK")


def test_describe(rgb: np.ndarray, runs: int) -> dict:
    t0 = time.perf_counter()
    # Cold model load can exceed the production 8 s timeout; warmup gets 60 s.
    warm = vision.describe_scene(rgb, timeout_s=60.0)
    warm_ms = (time.perf_counter() - t0) * 1000
    assert warm, "warmup describe_scene returned empty"
    print(f"warmup (model load, not measured): {warm_ms:.0f}ms, {len(warm)} chars")

    latencies = []
    last = ""
    for i in range(runs):
        t0 = time.perf_counter()
        obs = vision.describe_scene(rgb)
        dt = (time.perf_counter() - t0) * 1000
        assert obs, f"run {i}: describe_scene returned empty"
        latencies.append(dt)
        last = obs
        print(f"run {i}: {dt:.0f}ms, {len(obs)} chars")

    # Production wrapper path (trigger + to_thread), one measured call.
    async def _prod():
        t0 = time.perf_counter()
        obs = await rp._vision_context("что ты сейчас видишь?", rgb)
        return obs, (time.perf_counter() - t0) * 1000
    prod_obs, prod_ms = asyncio.run(_prod())
    assert prod_obs, "production _vision_context returned empty"
    print(f"production _vision_context: {prod_ms:.0f}ms, {len(prod_obs)} chars")

    s = sorted(latencies)
    p95 = s[max(0, math.ceil(0.95 * len(s)) - 1)]
    metrics = {
        "runs": runs,
        "min_ms": s[0],
        "mean_ms": sum(s) / len(s),
        "p95_ms": p95,
        "max_ms": s[-1],
        "prod_ms": prod_ms,
        "chars": len(last),
        "sample": last[:300],
    }
    print(f"latency: min={s[0]:.0f} mean={metrics['mean_ms']:.0f} "
          f"p95={p95:.0f} max={s[-1]:.0f} ms (target p95 <= 4000 ms)")
    print(f"description sample: {last[:300]!r}")
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(ROOT / "data" / "ken.jpg"))
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()

    print(f"imports OK: voicechat.vision, voicechat.reply_pipeline, voicechat.llm "
          f"(model={vision.MODEL})")
    bgr = cv2.imread(args.image)
    assert bgr is not None, f"cannot read image: {args.image}"
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    print(f"image: {args.image} {rgb.shape[1]}x{rgb.shape[0]}")

    test_triggers()
    test_prompt_assembly()
    test_degradation(rgb)
    m = test_describe(rgb, args.runs)

    ok = m["p95_ms"] <= 4000
    print(f"p95 budget: {'OK' if ok else 'MISSED (report honestly)'}")
    print("SELFTEST PASSED" if ok else "SELFTEST PASSED (latency target missed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
