"""
LLM client: streams tokens from a local vLLM server over SSE (OpenAI-compatible).

Example:
    llm = VLLMClient(model="cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit")
    async for fragment in llm.stream("Hello, how are you?"):
        print(fragment, end="", flush=True)
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from typing import AsyncIterator, List

import httpx

log = logging.getLogger("af-llm")

# Extra keys merged into every completion request. The launcher sets this for
# reasoning models (Qwen4): without chat_template_kwargs.enable_thinking=false
# the model streams only thinking tokens and content stays empty → silent TTS.
DEFAULT_EXTRA_PAYLOAD = '{"chat_template_kwargs": {"enable_thinking": false}}'

# DEPRECATED: теперь инструкция своя у каждой базы знаний — rag.build_context
# возвращает блок «инструкция + выдержки» целиком, и llm вставляет его как есть
# (см. voicechat/rag.py, KB_INSTRUCTIONS). Константа оставлена для совместимости.
RAG_INSTRUCTION = (
    "Отвечай на основе приведённых выдержек из международных стандартов "
    "внутреннего аудита. Если выдержек недостаточно — отвечай как обычно. "
    "В голосовом ответе не озвучивай номера выдержек [1], номера страниц "
    "и названия разделов"
)


# Appended to the system prompt when the avatar described the webcam frame.
VISION_BLOCK_TEMPLATE = (
    "[ЧТО Я ВИЖУ СЕЙЧАС ЧЕРЕЗ КАМЕРУ — свежий кадр, полученный прямо сейчас]\n"
    "{vision_context}\n"
    "Отвечай на вопросы о внешности/одежде/окружении строго по этому описанию, "
    "конкретно (цвет, крой, предметы). Не выдумывай деталей, которых нет. "
    "Если в диалоге было более раннее описание внешности или обстановки — оно "
    "устарело и его повторять нельзя; на вопросы «что сейчас / как сейчас» "
    "отвечай только по этому блоку. "
    "Не произноси фразы «описание с камеры», «я вижу по кадру» — говори "
    "естественно: «на тебе синяя футболка...»."
)


def build_system_prompt(base_prompt: str, rag_context: str = "",
                        vision_context: str | None = None) -> str:
    """Final system prompt: persona base + optional RAG citation block +
    optional webcam description block.

    Empty contexts return the base prompt unchanged, so non-RAG/non-vision
    turns behave exactly as before.
    """
    out = base_prompt
    if rag_context:
        out += f"\n\n{rag_context}"
    if vision_context:
        out += "\n\n" + VISION_BLOCK_TEMPLATE.format(vision_context=vision_context)
    return out


# Short phrase boundaries we flush on, to minimize time-to-first-audio.
# Any of these inside the token stream commits the accumulated buffer.
_PHRASE_BOUNDARY = re.compile(r"(?<=[\.\!\?,:;])\s+|(?<=\n)")


class MarkerFilter:
    """Strip the hidden '[КОНТАКТ: ...]' service line out of the live token
    stream so it is never spoken or shown, and hand it to a callback."""
    START = "[КОНТАКТ"

    def __init__(self, on_tag=None):
        self.on_tag = on_tag
        self.carry = ""
        self.tag = None          # not None => inside the marker

    def feed(self, piece: str) -> str:
        out = []
        s = self.carry + piece
        self.carry = ""
        while s:
            if self.tag is None:
                i = s.upper().find(self.START)
                if i < 0:
                    # hold back a suffix that could be the marker beginning
                    for k in range(min(len(s), len(self.START) - 1), 0, -1):
                        if self.START.upper().startswith(s[-k:].upper()):
                            self.carry = s[-k:]
                            s = s[:-k]
                            break
                    out.append(s)
                    break
                out.append(s[:i])
                s = s[i + len(self.START):]
                self.tag = ""
            else:
                j = s.find("]")
                if j < 0:
                    self.tag += s
                    break
                self.tag += s[:j]
                raw = self.START + ":" + self.tag + "]"
                self.tag = None
                if self.on_tag:
                    try:
                        self.on_tag(raw)
                    except Exception:
                        log.exception("contact marker callback failed")
                s = s[j + 1:]
        return "".join(out)

    def flush(self) -> str:
        # unterminated marker => drop; plain partial prefix => it was real text
        leftover = self.carry if self.tag is None else ""
        self.carry = ""
        return leftover


# ── Переключение «мозга» аватара (пилот облака + мгновенный откат локально) ──
# Реестр профилей лежит ВНЕ репозитория (~/.avatarvoice/llm_providers.json, 600):
# в git-синхронизацию ключи уходить не должны. Активный профиль — метка в
# ~/.avatarvoice/llm_active; нет файла = режим из окружения (AF_LLM_*), то есть
# классический локальный запуск scripts/restart-server.sh.
PROV_PATH = os.path.expanduser("~/.avatarvoice/llm_providers.json")
PROV_ACTIVE_PATH = os.path.expanduser("~/.avatarvoice/llm_active")
_prov_cache: tuple | None = None          # (mtime, data)
PROV_STATE: dict = {}                     # pid -> {ok,ms,fails,last,switches}


def load_providers() -> dict:
    global _prov_cache
    try:
        m = os.path.getmtime(PROV_PATH)
    except OSError:
        return {}
    if _prov_cache and _prov_cache[0] == m:
        return _prov_cache[1]
    try:
        with open(PROV_PATH) as f:
            data = json.load(f)
    except Exception:
        log.exception("providers: не читается реестр %s", PROV_PATH)
        return {}
    _prov_cache = (m, data)
    return data


def active_provider_id() -> str:
    try:
        with open(PROV_ACTIVE_PATH) as f:
            return f.read().strip()
    except OSError:
        return ""


def set_active_provider_id(pid: str) -> None:
    tmp = PROV_ACTIVE_PATH + ".tmp"
    with open(tmp, "w") as f:
        f.write(pid)
    os.replace(tmp, PROV_ACTIVE_PATH)
    os.chmod(PROV_ACTIVE_PATH, 0o600)


def provider_spec(pid: str) -> dict | None:
    p = (load_providers().get("providers") or {}).get(pid)
    if not p:
        return None
    out = dict(p)
    if "api_key_file" in out:
        try:
            with open(os.path.expanduser(out["api_key_file"])) as f:
                out["api_key"] = f.read().strip()
        except OSError:
            log.warning("providers: ключ не найден: %s", out["api_key_file"])
            out["api_key"] = ""
    return out


class VLLMClient:
    def __init__(self, model: str,
                 base_url: str = "http://localhost:8000/v1",
                 system_prompt: str = "You are a helpful, warm voice-chat assistant. Reply briefly and conversationally.",
                 max_history: int = 8,
                 extra_payload: dict | None = None):
        self.model = model
        self.base_url = base_url
        self.system_prompt = system_prompt
        self.history: List[dict] = []
        self.max_history = max_history
        self._init_extra = dict(extra_payload) if extra_payload else None
        self.provider_id = ""
        self.api_key = os.environ.get("AF_LLM_API_KEY", "")
        self.extra_payload = self._build_extra_payload(base_url)
        # Per-avatar overrides (server._apply_turn_llm sets these from AVATAR_CATALOG):
        self.max_tokens: int | None = None      # None — fallback to AF_LLM_MAX_TOKENS
        self.record_interrupted: bool = False   # keep barged-away exchanges in history
        self.on_contact: object = None  # server sets fn(contact_dict) after each marker
        self.on_turn: object = None    # server sets fn(user_text, reply_text) after each turn
        self.memory_text = ""          # блок долговременной памяти (memstore обновляет)
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0))
        # Реестр важнее окружения: активный профиль из вебморды переживает рестарт.
        pid = active_provider_id()
        if pid:
            if self._use_provider(pid):
                log.info(f"llm: активный профиль из реестра: {pid}")
            else:
                log.warning(f"llm: профиль {pid!r} нет в реестре — работаю из env")

    def _build_extra_payload(self, base_url: str) -> dict:
        ep = dict(self._init_extra) if self._init_extra else json.loads(
            os.environ.get("AF_LLM_EXTRA_PAYLOAD", "{}"))
        if "enable_thinking" not in ep and \
                "enable_thinking" not in (ep.get("chat_template_kwargs") or {}):
            # TokenPlan/Qwen3 reasoning models burn seconds on hidden thinking
            # tokens before any spoken text. Local mlx needs the nested form,
            # DashScope-compatible cloud accepts both — send both, harmless.
            ep["enable_thinking"] = False
            ep["chat_template_kwargs"] = {
                **ep.get("chat_template_kwargs", {}), "enable_thinking": False}
        # Ollama (tested on 0.32.14) ignores enable_thinking AND think entirely
        # at /v1 — the only flag that reaches its renderer is OpenAI-style
        # reasoning_effort:"none". Without it, qwen3.5 spends the whole budget
        # on hidden thinking tokens and the spoken stream comes back empty —
        # silent avatar, empty compaction results.
        if "11434" in (base_url or ""):
            ep["reasoning_effort"] = "none"
            # NOTE: Ollama's /v1 compat layer ignores per-request keep_alive
            # (verified on 0.32.14) — the pin lives in llm_keepalive_once(),
            # which uses the native API. Mid-chat /v1 calls reset the unload
            # timer to the server default, so the heartbeat must be shorter
            # than that (15 min loop vs ~30 min default).
            ep["keep_alive"] = "24h"
        return ep

    def _use_provider(self, pid: str) -> bool:
        """Switch this live client to a registry profile ("" = режим env)."""
        if pid == "":
            self.provider_id = ""
            self.base_url = os.environ.get("AF_LLM_BASE_URL", self.base_url)
            self.model = os.environ.get("AF_LLM_MODEL", self.model)
            self.api_key = os.environ.get("AF_LLM_API_KEY", "")
            self.extra_payload = self._build_extra_payload(self.base_url)
            return True
        spec = provider_spec(pid)
        if not spec:
            return False
        self.provider_id = pid
        self.base_url = spec["base_url"]
        self.model = spec["model"]
        self.api_key = spec.get("api_key", "")
        self.extra_payload = self._build_extra_payload(self.base_url)
        return True

    def _attempt_chain(self) -> list:
        """[(base_url, headers, model)] — активный провайдер + локальный фолбэк.
        Повтор делается только пока не произнесён ни один токен."""
        chain = [(self.base_url, self._headers(), self.model)]
        if self.provider_id == "":
            return chain  # env-режим = уже локаль, фолбэк не нужен
        fb = str(load_providers().get("fallback") or "")
        if not fb or fb == self.provider_id:
            return chain
        spec = provider_spec(fb)
        if not spec:
            return chain
        hdrs = {"Authorization": f"Bearer {spec.get('api_key','')}"} \
            if spec.get("api_key") else {}
        chain.append((spec["base_url"], hdrs, spec["model"]))
        return chain

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def warmup(self) -> None:
        """One tiny request at startup: the server's first request is ~0.5 s slower
        (kernel setup, empty prompt cache), which would delay the first reply.
        Synchronous, so it doesn't bind the async client to a temporary event loop."""
        t0 = time.perf_counter()
        try:
            httpx.post(f"{self.base_url}/chat/completions", timeout=60.0,
                       headers=self._headers(), json={
                "model": self.model, "max_tokens": 1, **self.extra_payload, "messages": [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": "Hi"}]}).raise_for_status()
            log.info(f"llm: warmed up in {time.perf_counter() - t0:.2f}s")
        except Exception as e:
            log.warning(f"llm: warm-up failed ({e}); the first reply may be slower")

    def reset(self):
        self.history.clear()

    async def close(self):
        await self._client.aclose()

    async def complete(self, messages: List[dict], max_tokens: int = 1500,
                       temperature: float = 0.2) -> str:
        """Одиночный нестриминговый вызов (для уплотнения памяти)."""
        resp = await self._client.post(f"{self.base_url}/chat/completions", headers=self._headers(), json={
            "model": self.model, "messages": messages, "stream": False,
            "max_tokens": max_tokens, "temperature": temperature,
            **self.extra_payload,
        })
        if resp.status_code != 200:
            raise RuntimeError(f"LLM HTTP {resp.status_code}: {resp.text[:200]}")
        choices = resp.json().get("choices") or []
        if not choices:
            return ""
        return ((choices[0].get("message") or {}).get("content") or "").strip()

    async def stream(self, user_text: str, rag_context: str = "",
                     vision_context: str | None = None) -> AsyncIterator[str]:
        """Yield text fragments as they arrive from vLLM. Also records the turn in history.

        `rag_context`: optional citation block, appended to the system prompt
        for this turn only (persona and history stay untouched).
        `vision_context`: optional webcam scene description, same per-turn rules.
        """
        base = self.system_prompt
        if self.memory_text:
            base += ("\n\n[ПАМЯТЬ О СОБЕСЕДНИКЕ — твои заметки из прошлых "
                     "разговоров. Используй их естественно: обращайся по имени, "
                     "помни его интересы и договорённости. Не зачитывай заметки "
                     "вслух списком и не выдумывай сверх них. Это память о госте, "
                     "а не твоя биография — своё имя и характер от неё не меняй.]\n"
                     + self.memory_text)
        messages = [{"role": "system", "content": build_system_prompt(base, rag_context, vision_context)}] + self.history + [
            {"role": "user", "content": user_text}
        ]
        max_tokens = (int(self.max_tokens) if self.max_tokens
                      else int(os.environ.get("AF_LLM_MAX_TOKENS", "2000")))
        from . import contacts as _contacts
        t0 = time.perf_counter()
        full = []
        first_t = None
        chain = self._attempt_chain()
        for idx, (burl, hdrs, model) in enumerate(chain):
            # Фильтр маркеров и payload — на попытку: фолбэк может быть другим
            # сервером со своими правилами (Ollama: reasoning_effort, keep_alive).
            mf = MarkerFilter(on_tag=lambda raw: (
                self.on_contact(_contacts.parse_tag(raw))
                if callable(self.on_contact) else None))
            body = {
                "model": model,
                "messages": messages,
                "stream": True,
                # Only a runaway guard (~10 min of speech); the system prompt keeps replies short.
                "max_tokens": max_tokens,
                "temperature": 0.7,
                "top_p": 0.95,
                **self._build_extra_payload(burl),
            }
            try:
                async with self._client.stream("POST", f"{burl}/chat/completions",
                                               json=body, headers=hdrs) as r:
                    if r.status_code != 200:
                        err = await r.aread()
                        raise RuntimeError(f"LLM HTTP {r.status_code}: {err[:200]}")
                    async for line in r.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        chunk = line[5:].strip()
                        if chunk == "[DONE]":
                            break
                        d = json.loads(chunk)
                        # Cloud-compatible endpoints (TokenPlan) emit a final usage
                        # chunk with empty choices — indexing it would crash the turn.
                        choices = d.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        if not delta.get("content"):
                            # Some endpoints report thinking only via these fields.
                            if delta.get("reasoning_content") or delta.get("reasoning"):
                                log.warning("llm: model emits reasoning tokens despite "
                                            "enable_thinking=false; content may be empty")
                            if choices[0].get("finish_reason") and not full:
                                log.warning(f"llm: stream finished with no spoken content "
                                            f"(reason={choices[0]['finish_reason']})")
                            continue
                        delta = delta["content"]
                        spoken = mf.feed(delta)
                        if first_t is None and spoken:
                            first_t = time.perf_counter() - t0
                        if spoken:
                            full.append(spoken)
                            yield spoken
                tail = mf.flush()
                if tail:
                    full.append(tail)
                    yield tail
                break
            except asyncio.CancelledError:
                # Прерванный перебиванием ход исчезал из истории целиком: модель
                # не знала, что вопрос уже звучал, и зацикливалась на прошлом.
                # record_interrupted (пер-аватар) оставляет след в истории.
                if self.record_interrupted:
                    partial = "".join(full).strip()
                    log.info(f"llm: interrupted turn recorded (partial={len(partial)} chars)")
                    self.history.append({"role": "user", "content": user_text})
                    self.history.append({"role": "assistant", "content":
                        (partial + " — (эту реплику не дослушали до конца)") if partial
                        else "(ты не успела ответить — собеседник перебил раньше)"})
                    if len(self.history) > self.max_history * 2:
                        self.history = self.history[-self.max_history * 2:]
                raise
            except Exception as e:
                if full or idx == len(chain) - 1:
                    raise
                log.warning(f"llm: провайдер не дал ни одного токена ({str(e)[:140]}); "
                            f"повтор через фолбэк")
        text = "".join(full).strip()
        dt = time.perf_counter() - t0
        log.info(f"llm: TTFT={first_t*1000 if first_t else -1:.0f}ms total={dt*1000:.0f}ms "
                 f"chars={len(text)}  reply={text[:120]!r}")
        # Record in history
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": text})
        # Trim
        if len(self.history) > self.max_history * 2:
            self.history = self.history[-self.max_history * 2:]
        # Долговременная память: передаём ход уплотнителю (после ответа, в фоне)
        if text and user_text and callable(self.on_turn):
            try:
                self.on_turn(user_text, text)
            except Exception:
                log.exception("llm: on_turn hook failed")

    @staticmethod
    def phrase_batcher() -> callable:
        """Return a helper fn that accumulates streamed fragments and yields
        complete phrases (ending in punctuation) suitable for TTS synthesis.

        Usage:
            batch = VLLMClient.phrase_batcher()
            async for frag in llm.stream(...):
                for phrase in batch(frag):
                    await tts.enqueue(phrase)
            for phrase in batch.flush():
                await tts.enqueue(phrase)
        """
        buf = [""]
        class B:
            def __call__(self, frag: str):
                buf[0] += frag
                out = []
                while True:
                    m = _PHRASE_BOUNDARY.search(buf[0])
                    if not m:
                        break
                    end = m.end()
                    phrase = buf[0][:end].strip()
                    buf[0] = buf[0][end:]
                    if phrase:
                        out.append(phrase)
                return out
            def flush(self):
                remainder = buf[0].strip()
                buf[0] = ""
                return [remainder] if remainder else []
        return B()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    async def main():
        llm = VLLMClient(
            model=os.environ.get("AF_LLM_MODEL", "cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit"),
            base_url=os.environ.get("AF_LLM_BASE_URL", "http://localhost:8000/v1"))
        for turn in ["Hi!", "Tell me a 1-sentence joke.", "Thanks, bye."]:
            print(f"\n>>> user: {turn}")
            print("<<< assistant: ", end="", flush=True)
            phrases_delivered = []
            batch = VLLMClient.phrase_batcher()
            async for frag in llm.stream(turn):
                print(frag, end="", flush=True)
                for phrase in batch(frag):
                    phrases_delivered.append(phrase)
            for phrase in batch.flush():
                phrases_delivered.append(phrase)
            print(f"\n    phrases: {phrases_delivered}")
        await llm.close()
    asyncio.run(main())


def _prov_state() -> dict:
    return PROV_STATE.setdefault(str(os.getpid()),
                                 {"ok": 0, "fails": 0, "switches": 0,
                                  "last_ok_ms": 0.0, "last": "—"})


def switch_provider(llm, pid: str) -> dict:
    """Горячее переключение мозга аватара: мутация полей синглтона (MEM держит
    ссылку на него — пересоздавать нельзя). Проверяем новый эндпоинт warmup'ом
    и при осечке откатываемся на прежний, поэтому вебморда никогда не остаётся
    с битым провайдером."""
    pid = (pid or "").strip()
    prev = getattr(llm, "provider_id", "") or ""
    st = _prov_state()
    if not llm._use_provider(pid):
        st["fails"] += 1
        st["last"] = f"→{pid or 'env'}: профиль не найден в реестре"
        raise KeyError(pid)
    t0 = time.perf_counter()
    try:
        llm.warmup()
    except Exception as e:
        llm._use_provider(prev)
        st["fails"] += 1
        st["last"] = f"→{pid or 'env'}: {str(e)[:160]}"
        raise RuntimeError(f"провайдер не ответил: {str(e)[:200]}")
    set_active_provider_id(pid)
    ms = (time.perf_counter() - t0) * 1000
    st["switches"] += 1
    st["ok"] += 1
    st["last_ok_ms"] = round(ms, 1)
    st["last"] = f"переключено на {pid or 'env (локальный из AF_*)'}"
    log.info(f"providers: {st['last']} (warmup {ms:.0f} мс)")
    return provider_status(llm)


def provider_status(llm) -> dict:
    specs = load_providers()
    providers = [{"id": pid, "label": p.get("label") or pid,
                  "model": p.get("model", ""), "base_url": p.get("base_url", "")}
                 for pid, p in (specs.get("providers") or {}).items()]
    return {"active": getattr(llm, "provider_id", "") or "local",
            "model": llm.model, "base_url": llm.base_url,
            "fallback": specs.get("fallback", ""),
            "providers": providers, "stats": _prov_state()}


def llm_keepalive_once(base_url: str = "", model: str = "",
                       embed_model: str = "") -> None:
    """Pin the chat + embedding models in Ollama for 24 h via the NATIVE API
    (its /v1 OpenAI-compat layer ignores per-request keep_alive).

    Why: the shared Ollama pool (DSH / OpenViking / avatars) evicts a ~10 GB
    model under memory pressure or keep_alive expiry, and a cold reload
    mid-conversation stalls longer than any read timeout the reply pipeline
    can afford — the avatar answers one question and then goes silent.
    Cheap: num_predict=1 + one embed call.
    """
    base_url = base_url or os.environ.get("AF_LLM_BASE_URL", "")
    model = model or os.environ.get("AF_LLM_MODEL", "")
    embed_model = embed_model or os.environ.get("RAG_EMBED_MODEL", "bge-m3:latest")
    if "11434" not in base_url:
        return
    native = base_url.replace("/v1", "").rstrip("/")
    try:
        import requests
    except Exception:
        return
    if model:
        try:
            requests.post(f"{native}/api/generate", json={
                "model": model, "prompt": "ок", "stream": False,
                "keep_alive": "24h",
                "options": {"num_predict": 1, "think": False},
            }, timeout=300)
        except Exception:
            log.warning("llm: keepalive ping failed")
    if embed_model:
        try:
            requests.post(f"{native}/api/embed", json={
                "model": embed_model, "input": ["ок"], "keep_alive": "24h",
            }, timeout=120)
        except Exception:
            pass
