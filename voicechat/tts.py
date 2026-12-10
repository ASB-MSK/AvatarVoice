"""
TTS worker: Phonon 31m-en wrapped as an asyncio-callable streaming synth.

Phonon's native output is 24 kHz f32 mono. For the avatar's wav2vec we need
16 kHz, and for the browser's WebRTC audio track we want 48 kHz s16 stereo.
We resample lazily on demand at the consumption points.

Interface:
    tts = PhononTTS()
    async for chunk_24k in tts.stream("Hello there."):
        # chunk_24k is a 1-D np.float32 at 24 kHz
        ...
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from typing import AsyncIterator, Iterator

import numpy as np
import ptts
import re as _re

log = logging.getLogger("af-tts")


async def _threaded_stream(obj, text, tag):
    """Producer thread -> asyncio.Queue with consumer-abandonment detection.

    The old inline pattern blocked the producer forever on q.put when a
    barge-in cancelled the consumer: the per-engine single-worker executor
    stayed occupied, so every later synthesis silently never ran (avatar mute
    for the rest of the session). Here the producer notices the abandoned
    queue, unblocks and exits, keeping the executor alive.
    """
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue(maxsize=8)
    abandoned = threading.Event()

    def put(item):
        for _ in range(20):
            if abandoned.is_set():
                return False
            fut = asyncio.run_coroutine_threadsafe(q.put(item), loop)
            try:
                fut.result(0.5)
                return True
            except concurrent.futures.TimeoutError:
                fut.cancel()
        return False

    def producer():
        try:
            t0 = time.perf_counter()
            first_t = None
            total = 0
            alive = True
            for chunk in obj._blocking_stream(text):
                if first_t is None:
                    first_t = time.perf_counter() - t0
                total += chunk.shape[0]
                if not put(chunk):
                    alive = False
                    break
            if alive:
                put(None)
            dt = time.perf_counter() - t0
            dur = total / obj.sample_rate
            log.info(f"{tag}: text={text[:60]!r} "
                     f"TTFA={first_t*1000 if first_t else -1:.0f}ms "
                     f"{dur:.2f}s audio in {dt*1000:.0f}ms "
                     f"(RTF={dt/max(dur, 1e-6):.2f})"
                     + ("" if alive else " [consumer gone]"))
        except Exception:
            log.exception(f"{tag} producer crashed")
            put(None)

    obj._executor.submit(producer)
    try:
        while True:
            chunk = await q.get()
            if chunk is None:
                break
            yield chunk
    finally:
        abandoned.set()



# Phonon's digit pronunciation drags syllables and sounds unnatural
# ("13," synthesizes at 1.84 s vs. "thirteen," at 1.52 s and clearly mangled).
# Expand integers in [0, 9999] to their word form before handing text to the
# synth. Outside that range we leave alone — Phonon handles very large
# numbers reasonably if the caller has already spelled them out.
_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven",
         "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
         "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
         "eighty", "ninety"]

def _int_to_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, u = divmod(n, 10)
        return _TENS[t] if u == 0 else f"{_TENS[t]}-{_ONES[u]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" + (f" {_int_to_words(r)}" if r else "")
    if n < 10000:
        th, r = divmod(n, 1000)
        return f"{_ONES[th]} thousand" + (f" {_int_to_words(r)}" if r else "")
    return str(n)

_INT_RE = _re.compile(r"\b\d+\b")

def _expand_numbers(text: str) -> str:
    def sub(m: _re.Match) -> str:
        n = int(m.group(0))
        return _int_to_words(n) if n < 10000 else m.group(0)
    return _INT_RE.sub(sub, text)


class PhononTTS:
    # Named voices from the default Phonon catalog
    # (hf://gradium/phonon-voices). "Miles" is resonant/decisive, "Harper" is
    # the stock friendly American female. Changeable at runtime via set_voice.
    DEFAULT_VOICE_FEMALE = "Harper"
    DEFAULT_VOICE_MALE   = "Miles"

    def __init__(self, lang: str = "en", voice: str = None):
        import os
        self.voice = voice or os.environ.get("AF_TTS_VOICE", self.DEFAULT_VOICE_FEMALE)
        log.info(f"loading Phonon ({lang}, voice={self.voice})")
        t0 = time.perf_counter()
        self._tts = ptts.TTS(lang=lang)
        self.sample_rate = self._tts.sample_rate   # 24000
        log.info(f"loaded in {time.perf_counter()-t0:.2f}s sr={self.sample_rate} voice={self.voice}")
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="af-tts")
        # Warm-up on the TTS thread: the first phrase otherwise takes ~0.5 s longer
        # to start, delaying the first reply of every session.
        t0 = time.perf_counter()
        self._executor.submit(lambda: sum(c.size for c in self._blocking_stream("Hello there."))).result()
        log.info(f"warmed up in {time.perf_counter()-t0:.2f}s")

    def set_voice(self, voice: str) -> None:
        """Change the active voice. New phrases submitted after this call use
        the new voice; in-flight generations are unaffected."""
        if voice and voice != self.voice:
            log.info(f"tts voice: {self.voice!r} → {voice!r}")
            self.voice = voice

    def _blocking_stream(self, text: str) -> Iterator[np.ndarray]:
        """Produce chunks of f32 PCM at self.sample_rate. Called from the worker thread."""
        text = _expand_numbers(text)
        for chunk in self._tts.stream(text, voice=self.voice):
            arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
            if arr.size:
                yield arr

    async def stream(self, text: str) -> AsyncIterator[np.ndarray]:
        async for c in _threaded_stream(self, text, "tts"):
            yield c


class PiperTTS:
    """Russian TTS via piper-tts (ONNX, CPU). Native rate 22 050 Hz.

    Two voices: irina (female) and denis (male). Selection follows the active
    avatar's gender, same convention as PhononTTS' Harper/Miles.
    """

    VOICE_FEMALE = "ru_RU-irina-medium"
    VOICE_MALE = "ru_RU-denis-medium"

    def __init__(self, models_dir: str = None):
        from pathlib import Path
        self.models_dir = Path(models_dir or (Path(__file__).resolve().parent.parent / "models" / "piper"))
        self.sample_rate = 22050
        self.gender = "female"
        self._voices: dict[str, object] = {}
        log.info(f"loading Piper ru ({self.models_dir})")
        t0 = time.perf_counter()
        self._get_voice(self.VOICE_FEMALE)
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="af-tts-ru")
        self._executor.submit(lambda: sum(c.size for c in self._blocking_stream("Привет."))).result()
        log.info(f"loaded+warmed in {time.perf_counter()-t0:.2f}s sr={self.sample_rate}")

    def set_gender(self, gender: str | None) -> None:
        g = "male" if str(gender).lower().startswith("m") else "female"
        if g != self.gender:
            log.info(f"piper voice: {self.gender} → {g}")
            self.gender = g

    def _get_voice(self, name: str):
        if name not in self._voices:
            from piper import PiperVoice
            path = self.models_dir / f"{name}.onnx"
            if not path.exists():
                raise FileNotFoundError(f"piper voice missing: {path}")
            t0 = time.perf_counter()
            self._voices[name] = PiperVoice.load(str(path))
            log.info(f"piper voice {name} loaded in {time.perf_counter()-t0:.2f}s")
        return self._voices[name]

    def _voice_name(self) -> str:
        return self.VOICE_MALE if self.gender == "male" else self.VOICE_FEMALE

    def _blocking_stream(self, text: str) -> Iterator[np.ndarray]:
        """f32 PCM chunks at self.sample_rate (22 050 Hz)."""
        voice = self._get_voice(self._voice_name())
        for chunk in voice.synthesize(text):
            arr = np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            if arr.size:
                yield arr

    async def stream(self, text: str) -> AsyncIterator[np.ndarray]:
        async for c in _threaded_stream(self, text, "tts-ru"):
            yield c


# ── Latin → Cyrillic for Russian TTS (Silero skips/garbles Latin words) ──
# Chat text stays as-is; only what the voice speaks is transformed here.
_TTS_BRANDS = {
    "h&m": "Эйч энд Эм", "c&a": "Си энд А", "pull&bear": "Пуль энд Бэр",
    "ikea": "Икея", "zara": "Зара", "massimo dutti": "Массимо Дутти",
    "bershka": "Бершка", "stradivarius": "Стрэдивариус", "leftie": "Лифти",
    "collins": "Коллинс", "lacoste": "Лакост", "lee": "Ли",
    "wrangler": "Рэнглер", "calvin klein": "Кэлвин Кляйн",
    "tommy hilfiger": "Томми Хилфигер", "tom tailor": "Том Тейлор",
    "sela": "Села", "befree": "Бефри", "reserved": "Ризёрвд",
    "cropp": "Кропп", "house": "Хаус", "nikeland": "Найкилэнд",
    "nike": "Найки", "adidas": "Адидас", "reebok": "Рибок", "puma": "Пума",
    "new balance": "Нью Баланс", "skechers": "Скерчерс",
    "timberland": "Тимберлэнд", "columbia": "Колумбия",
    "the north face": "Зе Норт Фэйс", "decathlon": "Декалон",
    "sportmaster": "Спортмастер", "benetton": "Бенеттон",
    "united colors of benetton": "Юнайтед Колорс оф Бенеттон",
    "hugo boss": "Хьюго Босс", "mcdonald's": "МакДоналдс",
    "mcdonalds": "МакДоналдс", "burger king": "Бёргер Кинг",
    "subway": "Сабвэй", "kfc": None, "fnv": None,
    # mall catalog: generic transliteration misreads these few
    "liu jo": "Лю Джо", "l'etoile": "Летуаль", "no one": "Ноу Уан",
    "1811 eighteen one one": "Эйтин Уан Уан",
    "vua pho/won cha": "Вуа Фо / Вон Ча", "du pareil au meme": "Дю Парей О Мем",
    "colin's": "Колинс",
    # (None-значения отфильтрованы ниже — такие аббревиатуры читаются побуквенно)
}
_TTS_BRANDS = {k: v for k, v in _TTS_BRANDS.items() if v}
_TTS_ACCENTS = {ord(c): r for c, r in
                (("é", "е"), ("è", "е"), ("ï", "и"), ("ü", "ю"), ("ö", "ё"),
                 ("á", "а"), ("ó", "о"), ("ñ", "н"), ("ç", "с"), ("å", "о"))}
_TTS_INITIALS = {
    "A": "а", "B": "би", "C": "си", "D": "ди", "E": "и", "F": "эф", "G": "джи",
    "H": "эйч", "I": "ай", "J": "джей", "K": "кей", "L": "эл", "M": "эм",
    "N": "эн", "O": "о", "P": "пи", "Q": "кью", "R": "ар", "S": "эс", "T": "ти",
    "U": "ю", "V": "ви", "W": "дубль-вэ", "X": "икс", "Y": "уай", "Z": "зед"}
_TTS_DIGRAPHS = [
    ("igh", "ай"), ("tch", "ч"), ("sch", "ш"), ("ch", "ч"), ("sh", "ш"),
    ("ph", "ф"), ("wh", "у"), ("th", "т"), ("ck", "к"), ("qu", "кв"),
    ("ee", "и"), ("oo", "у"), ("ou", "ау"), ("ai", "ай"), ("ay", "эй"),
    ("ey", "эй"), ("ei", "ай"), ("ea", "и"), ("ie", "и"), ("aw", "о"),
    ("ue", "ю"), ("hu", "хью"), ("hy", "хи"), ("kn", "н"), ("gn", "н"),
    ("wr", "р"), ("ce", "се"), ("ci", "си"), ("cy", "сы")]
_TTS_LETTERS = {c: c for c in "айou"}
_TTS_LETTERS.update({"a": "а", "b": "б", "c": "к", "d": "д", "e": "е",
                     "f": "ф", "g": "г", "h": "х", "i": "и", "j": "дж",
                     "k": "к", "l": "л", "m": "м", "n": "н", "o": "о",
                     "p": "п", "q": "к", "r": "р", "s": "с", "t": "т",
                     "u": "у", "v": "в", "w": "у", "x": "кс", "y": "и",
                     "z": "з", "'": "", "’": ""})


def _pronounceable(w: str) -> bool:
    """GUCCI/IKEA are words even in caps; JNS/KFC are initialisms.
    Word = 4+ letters with at least one vowel sound."""
    letters = [c for c in w if c.isalpha()]
    if len(letters) < 4:
        return False
    return any(c in "AEIOUY" for c in letters)


def _latin_to_cyr(text: str) -> str:
    """Replace Latin-script words with Cyrillic pronunciation for ru TTS."""
    if not text or not _re.search("[A-Za-zÀ-ÿ]", text):
        return text
    out = text
    for k in sorted(_TTS_BRANDS, key=len, reverse=True):
        out = _re.sub(r"(?<![A-Za-z])" + _re.escape(k) + r"(?![A-Za-z])",
                      _TTS_BRANDS[k], out, flags=_re.IGNORECASE)

    def tok(m):
        w = m.group(0)
        core = w.strip("'\u2019-.")
        if not core:
            return w
        if core.isupper() and not _pronounceable(core):
            # true initialism (JNS, KFC, BMW): read letters as their ru names
            return " ".join(_TTS_INITIALS.get(c, c.lower())
                            for c in core if c.isalpha())
        s = core.lower().translate(_TTS_ACCENTS)
        for a, b in _TTS_DIGRAPHS:
            s = s.replace(a, b)
        s = "".join(_TTS_LETTERS.get(c, c) for c in s)
        return (s[0].upper() + s[1:]) if (w[:1].isupper() and s) else s

    out = _re.sub(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'\u2019.]*", tok, out)
    out = out.replace("&", " энд ")
    return _re.sub(r"\s{2,}", " ", out)


# Phones: Silero cannot read "+7(495)921-44-44" — it swallows the digits whole
# (observed: "Это удобавляйте" for "Это +7... (добавляйте..."). Same class of bug
# as the Latin-word one above. Expand digit runs separated by ()/-/space (8+
# digits, >=3 groups) into Russian words; lone numbers ("2006 год") stay as-is,
# Silero's built-in reader handles them. Dots are rejected on purpose: 09.12.2026
# is a date, not a phone.
_DIGW = ("ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь",
         "восемь", "девять")
_HUND = (None, None, "сто", "двести", "триста", "четыреста", "пятьсот",
         "шестьсот", "семьсот", "восемьсот", "девятьсот")
_TENS = (None, None, "двадцать", "тридцать", "сорок", "пятьдесят",
         "шестьдесят", "семьдесят", "восемьдесят", "девяносто")
_TEEN = ("десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать",
         "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать",
         "девятнадцать")


def _num_ru(n: int) -> str:
    """0..999 → Russian words (phone groups never need more)."""
    if n < 10:
        return _DIGW[n]
    if n < 20:
        return _TEEN[n - 10]
    if n < 100:
        return (_TENS[n // 10] or "") + (" " + _DIGW[n % 10] if n % 10 else "")
    return (_HUND[n // 100] or "") + (" " + _num_ru(n % 100) if n % 100 else "")


_PHONE_SEQ = _re.compile(r"(?<![\dA-Za-z])\+?\d[\d\s()\-%]*\d(?![\dA-Za-z])")


def _expand_phones_ru(text: str) -> str:
    if not text or not _re.search(r"\d", text):
        return text

    def _sub(m: _re.Match) -> str:
        tok = m.group(0)
        if "." in tok or "," in tok:      # dates/decimals: leave alone
            return tok
        groups = _re.findall(r"\d+", tok)
        digits = "".join(groups)
        if len(digits) < 8 or len(groups) < 3:
            return tok                     # not phone-shaped
        words = []
        for g in groups:
            if g.isdigit() and len(g) <= 3:
                words.append(_num_ru(int(g)))
            else:  # 4+ digit group: pairs reading ("0413" → ноль четыре... )
                body = g.lstrip("0")
                if g != body and body:
                    words.append("ноль")
                g2 = body or g
                for i in range(0, len(g2), 2):
                    pair = g2[i:i + 2]
                    words.append(pair if len(pair) == 1 and not pair.isdigit()
                                 else _num_ru(int(pair)))
        return " ".join(words)

    return _PHONE_SEQ.sub(_sub, text)


try:  # mall catalog brands (mall/build_brand_translit.py output); curated wins
    with open(os.path.expanduser("~/.avatarvoice/mall/brand_translit.json"),
              encoding="utf-8") as _bf:
        _TTS_BRANDS = {**json.load(_bf), **_TTS_BRANDS}
except Exception:
    pass


class SileroTTS:
    """Russian TTS via Silero v4_ru (torch, CPU). Native rate 48 000 Hz.

    Younger female timbre than Piper's irina (F0 ~179 Hz, reads as 50+):
    speaker `baya` measures ~239 Hz, and a +7% pitch shift with preserved
    tempo lands ~255 Hz — a woman in her late twenties.

    Tunables (env): AF_TTS_RU_SPEAKER, AF_TTS_RU_SPEAKER_M, AF_TTS_RU_PITCH.
    """

    SAMPLE_RATE = 48000
    SPEAKER_FEMALE = os.environ.get("AF_TTS_RU_SPEAKER", "baya")
    SPEAKER_MALE = os.environ.get("AF_TTS_RU_SPEAKER_M", "aidar")
    PITCH_FEMALE = float(os.environ.get("AF_TTS_RU_PITCH", "1.07"))

    def __init__(self):
        import torch
        self._torch = torch
        self.sample_rate = self.SAMPLE_RATE
        self.gender = "female"
        self._voice_override = None   # per-avatar speaker (set_voice)
        self._ffmpeg = shutil.which("ffmpeg")
        t0 = time.perf_counter()
        self.model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-models", model="silero_tts",
            language="ru", speaker="v4_ru", trust_repo=True)
        self.model.to(torch.device("cpu"))
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="af-tts-ru-silero")
        self._executor.submit(
            lambda: sum(c.size for c in self._blocking_stream("Привет."))).result()
        log.info(f"silero ru loaded+warmed in {time.perf_counter()-t0:.2f}s "
                 f"speaker={self.SPEAKER_FEMALE} pitch={self.PITCH_FEMALE} "
                 f"sr={self.sample_rate} ffmpeg={'yes' if self._ffmpeg else 'NO'}")

    def set_gender(self, gender: str | None) -> None:
        g = "male" if str(gender).lower().startswith("m") else "female"
        if g != self.gender:
            log.info(f"silero voice: {self.gender} → {g}")
            self.gender = g

    def set_voice(self, voice: str | None) -> None:
        """Per-avatar speaker; None restores the gender default."""
        v = voice or None
        if v:
            try:
                known = set(self.model.speakers)
            except Exception:
                known = {"aidar", "baya", "eugene", "kseniya", "xenia"}
            if v not in known:
                log.warning(f"silero: unknown speaker {v!r} (known: {sorted(known)})")
                return
        if v != self._voice_override:
            log.info(f"silero speaker: {self._voice_override!r} → {v!r}")
            self._voice_override = v

    def _speaker(self) -> str:
        if self._voice_override:
            return self._voice_override
        return self.SPEAKER_MALE if self.gender == "male" else self.SPEAKER_FEMALE

    @staticmethod
    def _pieces(text: str, limit: int = 350) -> Iterator[str]:
        """Silero degrades on long inputs — feed it sentence-sized pieces."""
        text = _latin_to_cyr(text)  # ru voice can't read Latin: transliterate
        text = _expand_phones_ru(text)  # ru voice can't read raw phone numbers
        parts = [p.strip() for p in _re.split(r"(?<=[.!?…])\s+", text) if p.strip()]
        buf = ""
        for p in parts:
            if len(p) > limit:
                if buf:
                    yield buf
                    buf = ""
                for i in range(0, len(p), limit):
                    yield p[i:i + limit]
            elif len(buf) + len(p) + 1 <= limit:
                buf = f"{buf} {p}".strip()
            else:
                yield buf
                buf = p
        if buf:
            yield buf

    def _shift_pitch(self, wav: np.ndarray) -> np.ndarray:
        """Raise pitch without speeding up: resample trick + tempo compensation."""
        p = self.PITCH_FEMALE if self.gender != "male" else 1.0
        if abs(p - 1.0) < 1e-3 or not self._ffmpeg:
            return wav
        sr = self.sample_rate
        raw = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        filt = f"asetrate={sr}*{p},aresample={sr},atempo={1.0/p:.6f}"
        try:
            proc = subprocess.run(
                [self._ffmpeg, "-hide_banner", "-loglevel", "error",
                 "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
                 "-filter:a", filt,
                 "-f", "s16le", "-ar", str(sr), "-ac", "1", "pipe:1"],
                input=raw, capture_output=True, timeout=60)
        except Exception:
            log.exception("silero pitch shift failed")
            return wav
        if proc.returncode != 0 or not proc.stdout:
            log.warning(f"silero pitch shift rc={proc.returncode}: "
                        f"{proc.stderr.decode(errors='ignore')[:200]}")
            return wav
        return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0

    def _blocking_stream(self, text: str) -> Iterator[np.ndarray]:
        """f32 PCM chunks at 48 000 Hz."""
        for piece in self._pieces(text):
            audio = self.model.apply_tts(
                text=piece, speaker=self._speaker(), sample_rate=self.sample_rate,
                put_accent=True, put_yo=True)
            wav = audio.detach().cpu().numpy().astype(np.float32)
            wav = self._shift_pitch(wav)
            step = 4800  # 100 ms
            for i in range(0, wav.size, step):
                yield wav[i:i + step]

    async def stream(self, text: str) -> AsyncIterator[np.ndarray]:
        async for c in _threaded_stream(self, text, "tts-ru-silero"):
            yield c


class MacSayTTS:
    """Russian TTS via macOS `say` (Milena) — the timbre the user picked by ear.

    F0 ~216 Hz reads as a woman around thirty. Native 22 050 Hz, no pitch
    shift: the shipped sample is exactly what `say -v Milena` produces.

    Tunables (env): AF_TTS_RU_SAY_VOICE, AF_TTS_RU_SAY_RATE (words per minute).
    """

    SAMPLE_RATE = 22050
    VOICE = os.environ.get("AF_TTS_RU_SAY_VOICE", "Milena")
    RATE = os.environ.get("AF_TTS_RU_SAY_RATE", "").strip()

    def __init__(self):
        self.sample_rate = self.SAMPLE_RATE
        self.gender = "female"
        self._say = shutil.which("say") or "/usr/bin/say"
        self._dir = tempfile.mkdtemp(prefix="af-tts-say-")
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="af-tts-ru-say")
        t0 = time.perf_counter()
        self._executor.submit(
            lambda: sum(c.size for c in self._blocking_stream("Привет."))).result()
        log.info(f"macos say ru loaded+warmed in {time.perf_counter()-t0:.2f}s "
                 f"voice={self.VOICE} rate={self.RATE or 'default'} "
                 f"sr={self.sample_rate}")

    def set_gender(self, gender: str | None) -> None:
        g = "male" if str(gender).lower().startswith("m") else "female"
        if g != self.gender:
            log.info(f"say gender: {self.gender} → {g} (voice stays {self.VOICE})")
            self.gender = g

    def _synth(self, piece: str) -> np.ndarray | None:
        path = os.path.join(self._dir, f"say-{time.time_ns()}.wav")
        cmd = [self._say, "-v", self.VOICE, "-o", path,
               f"--data-format=LEI16@{self.sample_rate}", "--channels=1"]
        if self.RATE:
            cmd += ["-r", self.RATE]
        cmd.append(piece)
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=120)
            if proc.returncode != 0 or not os.path.exists(path):
                log.warning(f"say rc={proc.returncode}: "
                            f"{proc.stderr.decode(errors='ignore')[:200]}")
                return None
            with wave.open(path, "rb") as w:
                sr, n = w.getframerate(), w.getnframes()
                raw = w.readframes(n)
            wav = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if sr != self.sample_rate and wav.size:
                from scipy import signal
                g = int(np.gcd(int(sr), int(self.sample_rate)))
                wav = signal.resample_poly(
                    wav, up=self.sample_rate // g, down=int(sr) // g).astype(np.float32)
            return wav
        except Exception:
            log.exception("say synthesis failed")
            return None
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def _blocking_stream(self, text: str) -> Iterator[np.ndarray]:
        """f32 PCM chunks at 22 050 Hz."""
        step = self.sample_rate // 10  # 100 ms
        for piece in SileroTTS._pieces(text, 400):
            wav = self._synth(piece)
            if wav is None or not wav.size:
                continue
            for i in range(0, wav.size, step):
                yield wav[i:i + step]

    async def stream(self, text: str) -> AsyncIterator[np.ndarray]:
        async for c in _threaded_stream(self, text, "tts-ru-say"):
            yield c


class KokoroRuTTS:
    """Russian TTS via Kokoro-82M Russian fine-tune (zaakirio/kokoro-ru), ONNX/CPU.

    82M params, native 24 kHz, ~9x faster than realtime on this M4 Max. Lexical
    stress comes from RUAccent plus the acute-aware espeak-ng ru_dict shipped
    with the model, so за́мок/замо́к, ё and numbers ("счёт 2:1") read correctly —
    the exact weak spots of `say`. Real gender switch: sveta/masha female, dima
    male, while say/Milena has only one female voice.

    Implementation: a warm subprocess (JSON lines both ways) so weights and the
    stress models load once at startup. Lives outside the app tree — model in
    ~/.avatarvoice/kokoro-ru, deps in ~/.avatarvoice/venv-kokoro, so the app venv
    stays untouched. If the worker dies, the next phrase restarts it; if the
    whole engine fails to load, MultiTTS falls through to say.

    Feed it plain Russian text, never IPA — the worker runs the G2P itself.

    Tunables (env): AF_TTS_RU_KOKORO_VOICE (female), AF_TTS_RU_KOKORO_VOICE_MALE,
    AF_TTS_RU_KOKORO_SPEED, AF_TTS_RU_KOKORO_DIR, AF_TTS_RU_KOKORO_PY.
    """

    SAMPLE_RATE = 24000
    DIR = os.environ.get("AF_TTS_RU_KOKORO_DIR",
                         os.path.expanduser("~/.avatarvoice/kokoro-ru"))
    PY = os.environ.get("AF_TTS_RU_KOKORO_PY",
                        os.path.expanduser("~/.avatarvoice/venv-kokoro/bin/python"))
    FEMALE = os.environ.get("AF_TTS_RU_KOKORO_VOICE", "sveta")
    MALE = os.environ.get("AF_TTS_RU_KOKORO_VOICE_MALE", "dima")
    SPEED = float(os.environ.get("AF_TTS_RU_KOKORO_SPEED", "1.0") or 1.0)
    # Kokoro renders ~10 dB quieter than say/Milena (RMS -27 vs -17 dBFS), so the
    # engine switch alone would make the avatar audibly fade. Match Milena.
    TARGET_RMS = float(os.environ.get("AF_TTS_RU_KOKORO_RMS", "0.135") or 0.135)
    # Per-piece text cap: big = better prosody, small = lower first-audio delay.
    MAXLEN = int(float(os.environ.get("AF_TTS_RU_KOKORO_MAXLEN", "120") or 120))

    def __init__(self):
        if not (os.path.exists(os.path.join(self.DIR, "worker.py"))
                and os.path.exists(os.path.join(self.DIR, "onnx", "model.onnx"))
                and os.path.exists(self.PY)):
            raise RuntimeError(f"kokoro ru not installed at {self.DIR}")
        self.sample_rate = self.SAMPLE_RATE
        self.gender = "female"
        self.voice = self.FEMALE
        self._proc = None
        self._lock = threading.Lock()
        self._rid = 0
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="af-tts-ru-kokoro")
        t0 = time.perf_counter()
        # Warm the ONNX graph and the stress models before the first reply.
        n = sum(c.size for c in self._blocking_stream("Привет."))
        log.info(f"kokoro ru loaded+warmed in {time.perf_counter()-t0:.2f}s "
                 f"({n/24000.0:.2f}s audio) voices={self.FEMALE}/{self.MALE} "
                 f"speed={self.SPEED} sr={self.sample_rate}")

    def set_gender(self, gender):
        g = "male" if str(gender).lower().startswith("m") else "female"
        if g != self.gender:
            log.info(f"kokoro gender: {self.gender} → {g}")
            self.gender = g
            self.voice = self.MALE if g == "male" else self.FEMALE

    # ------------------------- worker subprocess -------------------------

    def _start(self):
        """Spawn the worker and wait for its ready event. Holds self._lock."""
        self._stop()
        self._proc = subprocess.Popen(
            [self.PY, os.path.join(self.DIR, "worker.py")], cwd=self.DIR,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1)
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError("kokoro worker died while loading models")
            line = line.strip()
            if not line.startswith("{"):
                continue
            msg = json.loads(line)
            if msg.get("event") == "ready":
                log.info(f"kokoro worker ready in {msg.get('load_ms', 0)/1000.0:.1f}s "
                         f"voices={msg.get('voices')}")
                return
            if msg.get("error"):
                raise RuntimeError(f"kokoro worker: {msg['error']}")

    def _stop(self):
        proc, self._proc = self._proc, None
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            proc.stdin.flush()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    def _synth(self, piece):
        """One phrase -> f32 mono at 24 kHz. Revives a dead worker once."""
        for attempt in (0, 1):
            try:
                with self._lock:
                    if self._proc is None or self._proc.poll() is not None:
                        self._start()
                    self._rid += 1
                    rid = self._rid
                    self._proc.stdin.write(json.dumps(
                        {"id": rid, "text": piece, "voice": self.voice,
                         "speed": self.SPEED}, ensure_ascii=False) + "\n")
                    self._proc.stdin.flush()
                    res = None
                    while True:
                        line = self._proc.stdout.readline()
                        if not line:
                            raise RuntimeError("kokoro worker closed the pipe")
                        line = line.strip()
                        if not line.startswith("{"):
                            continue
                        msg = json.loads(line)
                        if msg.get("id") == rid:
                            res = msg
                            break
                if res.get("error"):
                    raise RuntimeError(res["error"])
                path = res.get("path")
                if not path or not os.path.exists(path):
                    return None
                with wave.open(path, "rb") as w:
                    raw = w.readframes(w.getnframes())
                try:
                    os.unlink(path)
                except OSError:
                    pass
                wav = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if not wav.size:
                    return None
                rms = float(np.sqrt(np.mean(wav * wav)))
                peak = float(np.abs(wav).max())
                if rms > 1e-6:
                    gain = self.TARGET_RMS / rms
                    if peak * gain > 0.99:      # keep headroom, never clip
                        gain = 0.99 / peak
                    wav = (wav * max(0.125, min(gain, 8.0))).astype(np.float32)
                # Kokoro pads roughly a second of silence around every generation.
                # Once text is split for low latency, that padding adds up into
                # draggy speech, so trim to a controlled gap (50 ms in, 180 ms out).
                idx = np.flatnonzero(np.abs(wav) > 0.012)
                if idx.size > 10:
                    a = max(0, idx[0] - int(0.05 * self.sample_rate))
                    b = min(wav.size, idx[-1] + int(0.18 * self.sample_rate))
                    wav = wav[a:b]
                log.debug(f"kokoro: infer={res.get('ms')}ms phones={res.get('phones')} "
                          f"oov={res.get('oov')} rms={rms:.4f}")
                return wav
            except Exception:
                log.exception(f"kokoro synthesis failed (attempt {attempt})")
                with self._lock:
                    self._stop()
        return None

    def _blocking_stream(self, text: str) -> Iterator[np.ndarray]:
        step = self.sample_rate // 10  # 100 ms
        for piece in SileroTTS._pieces(text, self.MAXLEN):
            wav = self._synth(piece)
            if wav is None or not wav.size:
                continue
            for i in range(0, wav.size, step):
                yield wav[i:i + step]

    async def stream(self, text: str) -> AsyncIterator[np.ndarray]:
        async for c in _threaded_stream(self, text, "tts-ru-kokoro"):
            yield c

    def __del__(self):
        try:
            self._stop()
        except Exception:
            pass


class Qwen3RuTTS:
    """Russian TTS via Qwen3-TTS-12Hz-1.7B-CustomVoice-4bit (MLX).

    Naturalness beats Kokoro by a wide margin (the complaint was «цифровой»),
    and the M4 Max still streams in real time: measured on live Russian speech
    TTFA ~0.66 s, RTF ~0.69 at 24 kHz. Implementation is the same warm-subprocess
    JSON-lines pattern as KokoroRuTTS: deps live in ~/.avatarvoice/ttstest/.venv,
    weights in the HF cache, worker at ~/.avatarvoice/qwen3-tts/worker.py.

    Tunables (env): AF_TTS_RU_QWEN3_VOICE (female), AF_TTS_RU_QWEN3_VOICE_MALE,
    AF_TTS_RU_QWEN3_DIR, AF_TTS_RU_QWEN3_PY, AF_TTS_RU_QWEN3_RMS,
    AF_TTS_RU_QWEN3_MAXLEN.
    """

    SAMPLE_RATE = 24000
    DIR = os.environ.get("AF_TTS_RU_QWEN3_DIR",
                         os.path.expanduser("~/.avatarvoice/qwen3-tts"))
    PY = os.environ.get("AF_TTS_RU_QWEN3_PY",
                        os.path.expanduser("~/.avatarvoice/ttstest/.venv/bin/python"))
    FEMALE = os.environ.get("AF_TTS_RU_QWEN3_VOICE", "vivian")
    MALE = os.environ.get("AF_TTS_RU_QWEN3_VOICE_MALE", "dylan")
    TARGET_RMS = float(os.environ.get("AF_TTS_RU_QWEN3_RMS", "0.135") or 0.135)
    MAXLEN = int(float(os.environ.get("AF_TTS_RU_QWEN3_MAXLEN", "120") or 120))

    def __init__(self):
        if not (os.path.exists(os.path.join(self.DIR, "worker.py"))
                and os.path.exists(self.PY)):
            raise RuntimeError(f"qwen3 ru not installed at {self.DIR}")
        self.sample_rate = self.SAMPLE_RATE
        self.gender = "female"
        self.voice = self.FEMALE
        self._proc = None
        self._lock = threading.Lock()
        self._rid = 0
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="af-tts-ru-qwen3")
        t0 = time.perf_counter()
        n = sum(c.size for c in self._blocking_stream("Привет."))
        log.info(f"qwen3 ru loaded+warmed in {time.perf_counter()-t0:.2f}s "
                 f"({n/24000.0:.2f}s audio) voices={self.FEMALE}/{self.MALE} "
                 f"sr={self.sample_rate}")

    def set_gender(self, gender):
        g = "male" if str(gender).lower().startswith("m") else "female"
        if g != self.gender:
            log.info(f"qwen3 gender: {self.gender} → {g}")
            self.gender = g
            self.voice = self.MALE if g == "male" else self.FEMALE

    def set_voice(self, voice) -> None:
        """Per-avatar voice override. None → default for the current gender.
        Applies to phrases submitted after the call; the worker preloads all
        supported speakers at startup, so any listed name is instant."""
        v = voice or (self.MALE if self.gender == "male" else self.FEMALE)
        if v and v != self.voice:
            log.info(f"qwen3 voice: {self.voice!r} → {v!r}")
            self.voice = v

    # ------------------------- worker subprocess -------------------------

    def _start(self):
        """Spawn the worker and wait for its ready event. Holds self._lock."""
        self._stop()
        self._proc = subprocess.Popen(
            [self.PY, os.path.join(self.DIR, "worker.py")], cwd=self.DIR,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=open(os.path.join(self.DIR, "worker.log"), "a"),
            text=True, bufsize=1)
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError("qwen3 worker died while loading models")
            line = line.strip()
            if not line.startswith("{"):
                continue
            msg = json.loads(line)
            if msg.get("event") == "ready":
                self.voices = {str(v).lower() for v in msg.get("voices", [])}
                log.info(f"qwen3 worker ready in {msg.get('load_ms', 0)/1000.0:.1f}s "
                         f"voices={msg.get('voices')}")
                return
            if msg.get("error"):
                raise RuntimeError(f"qwen3 worker: {msg['error']}")

    def _stop(self):
        proc, self._proc = self._proc, None
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            proc.stdin.flush()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    def _ask(self, rid, piece, timeout=30.0):
        """Send one request, await the matching response with a hard deadline.
        Raises on timeout/closed pipe so _synth revives the worker instead of
        holding self._lock (and every later phrase) forever."""
        proc = self._proc
        box = {}

        def reader():
            try:
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        box["err"] = "qwen3 worker closed the pipe"
                        return
                    line = line.strip()
                    if not line.startswith("{"):
                        continue
                    msg = json.loads(line)
                    if msg.get("id") == rid:
                        box["msg"] = msg
                        return
            except Exception as e:
                box["err"] = f"qwen3 worker reader: {e}"

        th = threading.Thread(target=reader, daemon=True)
        th.start()
        proc.stdin.write(json.dumps(
            {"id": rid, "text": piece, "voice": self.voice},
            ensure_ascii=False) + chr(10))
        proc.stdin.flush()
        th.join(timeout)
        if th.is_alive():
            raise RuntimeError(f"qwen3 worker silent for {timeout:.0f}s")
        if "err" in box:
            raise RuntimeError(box["err"])
        return box["msg"]

    def _synth(self, piece):
        """One phrase -> f32 mono at 24 kHz. Revives a dead worker once."""
        for attempt in (0, 1):
            try:
                with self._lock:
                    if self._proc is None or self._proc.poll() is not None:
                        self._start()
                    self._rid += 1
                    # Клоны: первая фраза ждёт фоновую загрузку модели, а
                    # Chatterbox не стримит — стандартные 30 с мало.
                    res = self._ask(self._rid, piece, timeout=(
                        300.0 if str(self.voice).startswith("clone_") else 30.0))
                if res.get("error"):
                    raise RuntimeError(res["error"])
                path = res.get("path")
                if not path or not os.path.exists(path):
                    return None
                with wave.open(path, "rb") as w:
                    raw = w.readframes(w.getnframes())
                try:
                    os.unlink(path)
                except OSError:
                    pass
                wav = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if not wav.size:
                    return None
                rms = float(np.sqrt(np.mean(wav * wav)))
                peak = float(np.abs(wav).max())
                if rms > 1e-6:
                    gain = self.TARGET_RMS / rms
                    if peak * gain > 0.99:
                        gain = 0.99 / peak
                    wav = (wav * max(0.125, min(gain, 8.0))).astype(np.float32)
                idx = np.flatnonzero(np.abs(wav) > 0.012)
                if idx.size > 10:
                    a = max(0, idx[0] - int(0.05 * self.sample_rate))
                    b = min(wav.size, idx[-1] + int(0.18 * self.sample_rate))
                    wav = wav[a:b]
                log.debug(f"qwen3: infer={res.get('ms')}ms rms={rms:.4f}")
                return wav
            except Exception:
                log.exception(f"qwen3 synthesis failed (attempt {attempt})")
                with self._lock:
                    self._stop()
        return None

    def _blocking_stream(self, text: str) -> Iterator[np.ndarray]:
        step = self.sample_rate // 10  # 100 ms
        for piece in SileroTTS._pieces(text, self.MAXLEN):
            wav = self._synth(piece)
            if wav is None or not wav.size:
                continue
            for i in range(0, wav.size, step):
                yield wav[i:i + step]

    async def stream(self, text: str) -> AsyncIterator[np.ndarray]:
        async for c in _threaded_stream(self, text, "tts-ru-qwen3"):
            yield c

    def __del__(self):
        try:
            self._stop()
        except Exception:
            pass


class MultiTTS:
    """Language router: Cyrillic → Qwen3-TTS (fallbacks: Kokoro, say), else Phonon (en).

    Exposes the same surface the pipeline already uses (await stream, set_voice)
    plus `last_sample_rate` so the caller resamples with the engine's real rate.
    """

    @staticmethod
    def _make_ru():
        """Russian engine: Kokoro → say → Silero → Piper, first that loads.

        AF_TTS_RU_ENGINE (kokoro|say|silero|piper) puts that engine first and
        keeps the rest of the chain as fallback; unset/"auto" walks the chain.
        """
        chain = (Qwen3RuTTS, KokoroRuTTS, MacSayTTS, SileroTTS, PiperTTS)
        named = {"qwen3": Qwen3RuTTS, "kokoro": KokoroRuTTS, "say": MacSayTTS,
                 "silero": SileroTTS, "piper": PiperTTS}
        first = named.get(os.environ.get("AF_TTS_RU_ENGINE", "auto").lower())
        if first is not None:
            chain = (first,) + tuple(c for c in chain if c is not first)
        for cls in chain:
            try:
                return cls()
            except Exception:
                log.exception(f"{cls.__name__} ru unavailable — trying next")
        raise RuntimeError("no russian TTS engine loaded")

    def __init__(self, lang: str = "en", voice: str = None):
        self.phonon = PhononTTS(lang=lang, voice=voice)
        self._ru_lock = threading.Lock()
        self.ru = self._make_ru()
        self._ru_initial = type(self.ru)
        self._ru_cache = {self._ru_initial.__name__: self.ru}
        self._ru_gender = getattr(self.ru, "gender", "female")
        self.piper = self.ru  # back-compat alias
        # Голоса-клоны живут в Qwen3RuTTS. Если прод стартовал не на нём,
        # греем второй воркер фоном — иначе выбор клона в админке ждёт минуты.
        if "Qwen3RuTTS" not in self._ru_cache:
            threading.Thread(target=self._ru_engine, args=(Qwen3RuTTS,),
                             daemon=True, name="af-ru-qwen3-warm").start()
        self.sample_rate = self.phonon.sample_rate
        self.last_sample_rate = self.phonon.sample_rate

    def _ru_engine(self, cls):
        with self._ru_lock:
            eng = self._ru_cache.get(cls.__name__)
            if eng is None:
                eng = cls()
                eng.set_gender(self._ru_gender)
                self._ru_cache[cls.__name__] = eng
            return eng

    def set_ru_voice(self, voice: str | None) -> None:
        """Per-avatar Russian voice; None restores the gender default.

        Клоны (clone_*) принадлежат Qwen3RuTTS — переключаем ru на него;
        обычное имя, которого у qwen3 нет (например silero-динамик), возвращает
        на движок, выбранный при старте. Пресеты qwen3 работают на его воркере
        нативно, движок не трогаем.
        """
        v = (voice or "").strip()
        if v.startswith("clone_"):
            eng = self._ru_engine(Qwen3RuTTS)
            assert isinstance(eng, Qwen3RuTTS)
            self.ru = eng
            self.piper = eng
            eng.set_voice(v)
            return
        if v and isinstance(self.ru, Qwen3RuTTS):
            known = getattr(self.ru, "voices", set())
            if known and v.lower() not in known:
                eng = self._ru_engine(self._ru_initial)
                if eng is not self.ru:
                    log.info(f"multi: ru engine {type(self.ru).__name__} → "
                             f"{self._ru_initial.__name__} (voice {v!r})")
                    self.ru = eng
                    self.piper = eng
        setter = getattr(self.ru, "set_voice", None)
        if callable(setter):
            setter(voice)

    def set_gender(self, gender: str | None) -> None:
        g = (str(gender or "")).strip().lower()
        if g:
            self._ru_gender = g
        for eng in list(self._ru_cache.values()):
            eng.set_gender(gender)
        if gender and str(gender).lower().startswith("m"):
            self.phonon.set_voice(PhononTTS.DEFAULT_VOICE_MALE)
        else:
            self.phonon.set_voice(PhononTTS.DEFAULT_VOICE_FEMALE)

    @staticmethod
    def is_russian(text: str) -> bool:
        return any("\u0400" <= ch <= "\u04FF" for ch in text)

    def set_voice(self, voice: str) -> None:
        self.phonon.set_voice(voice)

    async def stream(self, text: str) -> AsyncIterator[np.ndarray]:
        if self.is_russian(text):
            self.last_sample_rate = self.ru.sample_rate
            gen = self.ru.stream(text)
        else:
            self.last_sample_rate = self.phonon.sample_rate
            gen = self.phonon.stream(text)
        try:
            async for c in gen:
                yield c
        finally:
            # propagate close to the inner engine generator now, not at GC time
            await gen.aclose()


# ---- Fast resampler (polyphase via scipy or np) -------------------------------
def resample_to_16k(audio: np.ndarray, src_sr: int = 24000) -> np.ndarray:
    """Any engine rate → wav2vec 16k."""
    if int(src_sr) == 16000:
        return np.asarray(audio, dtype=np.float32)
    from scipy import signal
    g = np.gcd(int(src_sr), 16000)
    return signal.resample_poly(audio, up=16000 // g, down=int(src_sr) // g).astype(np.float32)


def resample_to_48k(audio: np.ndarray, src_sr: int = 24000) -> np.ndarray:
    """Any engine rate → WebRTC 48k."""
    if int(src_sr) == 48000:
        return np.asarray(audio, dtype=np.float32)
    from scipy import signal
    g = np.gcd(int(src_sr), 48000)
    return signal.resample_poly(audio, up=48000 // g, down=int(src_sr) // g).astype(np.float32)


def resample_24k_to_16k(audio_24k: np.ndarray) -> np.ndarray:
    """Phonon 24k → wav2vec 16k. Ratio 2:3."""
    from scipy import signal
    return signal.resample_poly(audio_24k, up=2, down=3).astype(np.float32)


def resample_24k_to_48k(audio_24k: np.ndarray) -> np.ndarray:
    """Phonon 24k → WebRTC 48k. Ratio 2:1."""
    from scipy import signal
    return signal.resample_poly(audio_24k, up=2, down=1).astype(np.float32)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    async def main():
        tts = PhononTTS()
        # Warm
        async for _ in tts.stream("Hello."): pass
        # Measured
        for text in ["Nice to meet you.", "The quick brown fox jumps over the lazy dog."]:
            async for _ in tts.stream(text): pass
    asyncio.run(main())
