"""Пер-аватарный RAG: каждый аватар ищет только в своей базе знаний.

Формат индекса — как в rag-lab: chunks.jsonl + emb.npy (bge-m3, Ollama,
нормированные вектора, косинус = скалярное произведение). Реализация
самодостаточная: raglab.config фиксирует пути при импорте и держит один
глобальный индекс — для нескольких баз он не подходит.

База выбрана по id аватара; у аватара без своей базы контекста нет —
он отвечает только силами модели и своей персоны, чужие базы не трогает:

  evrika -> стандарты внутреннего аудита   (rag-lab/data)
  alina  -> технологии нашего аватара: код, архитектура, настройки (kb/alina)
  guide  -> ТРЦ «Европейский»: магазины, этажи, сервисы       (kb/guide)

build_context(query, avatar_id) возвращает готовый блок для системного
промпта: сначала строка-инструкция этой базы, затем выдержки.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path

import numpy as np
import requests

log = logging.getLogger("af-rag")

_ROOT = Path(__file__).resolve().parents[2]  # ~/.avatarvoice

KB_DIRS = {
    "evrika": Path(os.environ.get("RAG_EVRIKA_DIR", str(_ROOT / "rag-lab" / "data"))),
    "alina": Path(os.environ.get("RAG_ALINA_DIR", str(_ROOT / "kb" / "alina" / "data"))),
    "guide": Path(os.environ.get("RAG_GUIDE_DIR", str(_ROOT / "kb" / "guide" / "data"))),
}

# Инструкция приклеивается к началу блока выдержек: у каждой базы свои
# правила опоры на цитаты (llm.py вставляет rag_context как есть).
KB_INSTRUCTIONS = {
    "evrika": (
        "Отвечай на основе приведённых выдержек из международных стандартов "
        "внутреннего аудита. Если выдержек недостаточно — отвечай как обычно. "
        "В голосовом ответе не озвучивай номера выдержек [1], номера страниц "
        "и названия разделов"
    ),
    "alina": (
        "Это выдержки из документации и кода нашего голосового аватара "
        "(архитектура, модули, настройки). Отвечай на вопросы об алгоритмах, "
        "коде и настройках, опираясь на них; не хватает выдержек — отвечай по "
        "своему опыту, не выдумывая деталей конкретной реализации. В голосовом "
        "ответе не читай пути к файлам и номера строк — объясняй простым языком"
    ),
    "guide": (
        "Это выдержки из базы информации о ТРЦ «Европейский» (магазины, этажи, "
        "сервисы, часы). Отвечай строго по ним: не выдумывай названия магазинов, "
        "этажи, часы и телефоны. Если в выдержках нет ответа — честно скажи, что "
        "уточнить можно на информационной стойке или по телефону ТРЦ. В голосовом "
        "ответе не озвучивай номера выдержек и служебные пометки"
    ),
}

OLLAMA_URL = os.environ.get("RAG_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "bge-m3:latest")
EMBED_TIMEOUT = float(os.environ.get("RAG_EMBED_TIMEOUT", "60"))
TOP_K = int(os.environ.get("RAG_TOP_K", "5"))
MIN_SCORE = float(os.environ.get("RAG_MIN_SCORE", "0.45"))

_lock = threading.Lock()
_cache: dict[str, tuple[list[dict], np.ndarray] | None] = {}


def kb_dir(kb_id: str) -> Path:
    """Каталог базы: явный из KB_DIRS или kb/<id>/data для аватаров из веба."""
    return KB_DIRS.get(kb_id) or (_ROOT / "kb" / kb_id / "data")


def invalidate(kb_id: str | None = None):
    with _lock:
        if kb_id is None:
            _cache.clear()
        else:
            _cache.pop(kb_id, None)


def chunk_text(text: str, max_chars: int = 1200) -> list[str]:
    """ абзацы → куски ~max_chars (как в kb_build.py)."""
    paras, buf = [], ""
    for p in (x.strip() for x in re.split(r"\n\s*\n", text.replace("\r\n", "\n"))):
        if not p:
            continue
        if buf and len(buf) + len(p) + 2 > max_chars:
            paras.append(buf)
            buf = p
        else:
            buf = f"{buf}\n\n{p}" if buf else p
    if buf:
        paras.append(buf)
    out = []
    for p in paras:
        while len(p) > max_chars:
            cut = p.rfind(". ", 0, max_chars)
            cut = cut + 1 if cut > max_chars // 3 else max_chars
            out.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            out.append(p)
    return out


def embed_texts(texts: list[str]) -> "np.ndarray":
    out = []
    for i in range(0, len(texts), 16):
        r = requests.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": texts[i:i + 16]},
            timeout=300,
        )
        r.raise_for_status()
        emb = np.asarray(r.json()["embeddings"], dtype=np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        out.append(emb / np.maximum(norms, 1e-9))
    return np.vstack(out)


def ingest_text(kb_id: str, text: str, source: str = "") -> int:
    """Добавить документ в базу аватара (свой индекс chunks+emb). Возвращает число чанков."""
    chunks = chunk_text(text)
    if not chunks:
        return 0
    d = kb_dir(kb_id)
    d.mkdir(parents=True, exist_ok=True)
    emb = embed_texts(chunks)
    with (d / "chunks.jsonl").open("a", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"text": c, "cite": source}, ensure_ascii=False) + "\n")
    import numpy as _np
    old_path = d / "emb.npy"
    if old_path.exists():
        _np.save(old_path, _np.vstack([_np.load(old_path), emb]))
    else:
        _np.save(old_path, emb)
    invalidate(kb_id)
    log.info("rag: kb %s: добавлено %d чанков (source=%r)", kb_id, len(chunks), source)
    return len(chunks)


def kb_stats(kb_id: str) -> dict:
    d = kb_dir(kb_id)
    cj, en = d / "chunks.jsonl", d / "emb.npy"
    n = sum(1 for line in cj.open(encoding="utf-8") if line.strip()) if cj.exists() else 0
    return {"dir": str(d), "chunks": n, "ready": cj.exists() and en.exists()}


def _load(kb_id: str):
    with _lock:
        if kb_id in _cache:
            return _cache[kb_id]
        d = kb_dir(kb_id)
        idx = None
        if d is not None and (d / "chunks.jsonl").exists() and (d / "emb.npy").exists():
            try:
                with (d / "chunks.jsonl").open(encoding="utf-8") as f:
                    chunks = [json.loads(line) for line in f if line.strip()]
                emb = np.load(d / "emb.npy")
                if len(chunks) != emb.shape[0]:
                    raise RuntimeError(
                        f"индекс рассинхронизирован: {len(chunks)} чанков vs {emb.shape[0]} векторов")
                idx = (chunks, emb)
                log.info("rag: kb %s: %d chunks from %s", kb_id, len(chunks), d)
            except Exception:
                log.exception("rag: kb %s unavailable", kb_id)
                idx = None
        else:
            log.info("rag: kb %s: нет индекса (%s) — без контекста", kb_id, d)
        _cache[kb_id] = idx
        return idx


def _embed_query(query: str) -> np.ndarray:
    r = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": [query], "keep_alive": "24h"},
        timeout=EMBED_TIMEOUT,
    )
    r.raise_for_status()
    v = np.asarray(r.json()["embeddings"][0], dtype=np.float32)
    norm = float(np.linalg.norm(v))
    return v / norm if norm else v


def retrieve(query: str, kb_id: str, k: int = TOP_K,
             min_score: float = MIN_SCORE) -> list[dict]:
    """Верхние чанки своей базы; пустой список, если базы или совпадений нет."""
    idx = _load(kb_id)
    if idx is None:
        return []
    chunks, emb = idx
    qv = _embed_query(query)
    scores = emb @ qv
    k = max(1, min(k, len(chunks)))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return [dict(chunks[i], score=float(scores[i])) for i in top
            if float(scores[i]) >= min_score]


def build_context(query: str, kb_id: str = "", k: int = TOP_K,
                  min_score: float = MIN_SCORE) -> str:
    """Блок для системного промпта: инструкция базы + выдержки; '' если нечего дать."""
    if not kb_id or not kb_dir(kb_id).exists():
        return ""
    found = retrieve(query, kb_id, k=k, min_score=min_score)
    if not found:
        return ""
    block = "\n\n".join(
        f"[{i}] ({c.get('cite', '')}) {c['text']}" for i, c in enumerate(found, 1)
    )
    instr = KB_INSTRUCTIONS.get(kb_id) or (
        "Это выдержки из базы знаний аватара. Отвечай на их основе; не выдумывай "
        "деталей, которых в выдержках нет. В голосовом ответе не озвучивай номера "
        "выдержек и пути к файлам"
    )
    return f"{instr}\n\n{block}"
