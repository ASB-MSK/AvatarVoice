"""Долговременная память аватара с автосжатием — аналог памяти Hermes-агента.

Идея: жёсткий бюджет символов (как лимит записей у Hermes). Старые реплики
диалога не выбрасываются молча, а уплотняются той же локальной моделью в
короткий список фактов; при переполнении память сжимается заново. Хранится по
одному файлу на аватара: ~/.avatarvoice/memory/<avatar_id>.md — память
переживает рестарт сервера и переключения аватаров.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path

log = logging.getLogger("af-memory")

MEM_DIR = Path(os.path.expanduser(os.environ.get("AF_MEM_DIR", "~/.avatarvoice/memory")))
# Avatars that must NOT carry cross-session memory: a mall guide gets better
# results from live session context; stale facts from past chats pollute it
# (one burger question hijacked every later answer). Overridable via env.
MEM_DISABLED = {a.strip() for a in
                os.environ.get("AF_MEM_DISABLED", "guide").split(",") if a.strip()}
MEM_LIMIT = int(os.environ.get("AF_MEM_LIMIT", "1200"))      # жёсткий бюджет, символов
MEM_TRIGGER = int(os.environ.get("AF_MEM_TRIGGER", "10"))    # реплик до уплотнения

COMPACT_SYSTEM = (
    "Ты уплотняешь долговременную память голосового аватара. Во входе: "
    "ТЕКУЩАЯ ПАМЯТЬ (короткие заметки) и НОВЫЕ РЕПЛИКИ (фрагмент диалога).\n"
    "Верни обновлённую память ЦЕЛИКОМ: список коротких строк-фактов о "
    "собеседнике: как его зовут и как к нему обращаться, его интересы, о чём "
    "говорили, о чём договаривались, что он просил запомнить. Объединяй дубли, "
    "устаревшее удаляй (если собеседник поправил имя или факт — верна вторая, "
    "более свежая версия). Не выдумывай ничего сверх реплик. Не записывай "
    "выдумки аватара о самом себе, служебные метки и пустой светский трёп. "
    "Формат: только строки списка без нумерации, без заголовков и пояснений, "
    "всего не больше {limit} символов."
)


def _path(avatar_id: str) -> Path:
    safe = "".join(c for c in (avatar_id or "default") if c.isalnum() or c in "-_")
    return MEM_DIR / f"{safe or 'default'}.md"


def _read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""
    except Exception:
        log.exception(f"memory: cannot read {p}")
        return ""


def _atomic_write(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text.rstrip() + "\n", encoding="utf-8")
    os.replace(tmp, p)


class AvatarMemory:
    """Буфер реплик + фоновое уплотнение в ограниченный по размеру блок."""

    def __init__(self, llm):
        self.llm = llm
        self.avatar_id = ""
        self.enabled = True
        self.text = ""
        self.pending: list = []
        self.task = None
        self.last_error = ""
        self.last_compacted = 0.0

    # ------------------------------------------------------------------ life
    def set_avatar(self, avatar_id: str):
        if avatar_id != self.avatar_id:
            self.flush()
        self.avatar_id = avatar_id
        self.enabled = avatar_id not in MEM_DISABLED
        if not self.enabled:
            self.text = ""
            self.pending = []
            log.info(f"memory: disabled for '{avatar_id}' (session context only)")
            return
        self.text = _read(_path(avatar_id))
        log.info(f"memory: avatar={avatar_id or 'default'} "
                 f"loaded {len(self.text)} chars")

    def observe(self, user_text: str, reply_text: str):
        """Вызывается после каждого завершённого хода диалога."""
        if not self.enabled:
            return
        self.pending.append({"role": "user", "content": user_text})
        self.pending.append({"role": "assistant", "content": reply_text})
        if len(self.pending) >= MEM_TRIGGER:
            self.flush()

    def flush(self):
        """Стартует фоновое уплотнение, если буфер накоплен и прошлого задачи нет."""
        if not self.pending or (self.task is not None and not self.task.done()):
            return
        snap, aid = self.pending, self.avatar_id
        self.pending = []
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.pending = snap + self.pending
            return
        self.task = loop.create_task(self._compact_task(aid, snap))

    async def _compact_task(self, aid, snap):
        try:
            new = await self.compact_now(aid, snap)
            if aid == self.avatar_id:
                self.text = new
            log.info(f"memory: compacted '{aid or 'default'}' -> {len(new)} chars")
        except Exception as e:
            self.last_error = f"{time.strftime('%Y-%m-%d %H:%M:%S')}: {e}"
            log.warning(f"memory: compaction failed: {e}")
            # не теряем: возвращаем снапшот в буфер, повторим на следующем триггере
            self.pending = snap + self.pending
            if len(self.pending) > MEM_TRIGGER * 6:
                del self.pending[:-MEM_TRIGGER * 2]

    async def compact_now(self, aid: str, msgs: list | None = None) -> str:
        """Одно уплотнение буфера моделью; пишет файл, возвращает новый блок."""
        msgs = msgs if msgs is not None else list(self.pending)
        if not msgs:
            return self.text
        dialog = "\n".join(
            ("Гость: " if m["role"] == "user" else "Аватар: ") + (m["content"] or "")
            for m in msgs)
        cur = _read(_path(aid))
        body = (f"ТЕКУЩАЯ ПАМЯТЬ:\n{cur or '(пусто)'}\n\n"
                f"НОВЫЕ РЕПЛИКИ:\n{dialog[:4000]}")
        new = ""
        for _attempt in range(2):
            new = await self.llm.complete(
                [{"role": "system", "content": COMPACT_SYSTEM.format(limit=MEM_LIMIT)},
                 {"role": "user", "content": body}],
                max_tokens=1500, temperature=0.2)
            new = (new or "").strip()
            if new:
                break
            # reason: qwen3.8-mlx иногда съедает бюджет размышлением → content пуст
        if len(new) > MEM_LIMIT:
            cut = new.rfind("\n", 0, MEM_LIMIT)
            new = new[:cut if cut > MEM_LIMIT // 2 else MEM_LIMIT].strip()
        if not new or len(new) < 20:
            raise RuntimeError("empty compaction result")
        _atomic_write(_path(aid), new)
        self.last_compacted = time.time()
        if aid == self.avatar_id:
            self.text = new
            if getattr(self.llm, "memory_text", None) is not None:
                self.llm.memory_text = new
        return new

    # ---------------------------------------------------------------- report
    def status(self) -> dict:
        return {
            "avatar": self.avatar_id or "default",
            "path": str(_path(self.avatar_id)),
            "chars": len(self.text), "limit": MEM_LIMIT,
            "pending": len(self.pending), "trigger": MEM_TRIGGER,
            "busy": bool(self.task and not self.task.done()),
            "last_compacted": self.last_compacted,
            "last_error": self.last_error,
            "text": self.text,
        }
