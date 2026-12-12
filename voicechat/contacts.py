"""Profile memory for the avatar's conversation partners.

Kept OUTSIDE the LLM code: the model only signals what it learned via a hidden
marker line in its reply; this module persists it and renders the prompt block.

Storage: ~/.avatarvoice/contacts.json  (atomic write, keyed by lowercase name)
Each record: name, address (как обращаться), gender ('f'|'m'|''), notes, updated
"""
import json
import os
import re
import threading
import time

_PATH = os.path.expanduser("~/.avatarvoice/contacts.json")
_lock = threading.Lock()

# "[КОНТАКТ: имя=Марина; обращение=Марина; пол=ж]"
_TAG_RE = re.compile(r"\[\s*КОНТАКТ\s*[:：]\s*(.*?)\s*\]", re.IGNORECASE | re.DOTALL)
_FIELD_RE = re.compile(r"([а-яёА-ЯЁa-zA-Z_]+)\s*=\s*([^;]+)")
_GENDER_MAP = {"ж": "f", "жен": "f", "женский": "f", "f": "f", "female": "f",
               "м": "m", "муж": "m", "мужской": "m", "m": "m", "male": "m"}


def parse_tag(text: str):
    """Extract a contact dict from a reply's marker line, else None."""
    m = _TAG_RE.search(text or "")
    if not m:
        return None
    fields = {}
    for key, val in _FIELD_RE.findall(m.group(1)):
        fields[key.strip().lower()] = val.strip()
    name = fields.get("имя") or fields.get("name") or ""
    if not name or name.lower() in ("неизвестно", "unknown", "нет", "?") \
            or not re.search(r"[^\W\d_]+", name, re.UNICODE):
        return None
    gender_raw = (fields.get("пол") or fields.get("gender") or "").lower()
    gender = _GENDER_MAP.get(gender_raw, "")
    if not gender:
        # fall back on the ending of русс names when only the name is given
        gender = "f" if re.search(r"[аяё]$|[ь]?инна$|ия$|ella$|a$|ая$|яя$|ья$", name, re.IGNORECASE) else "m"
    return {"name": name,
            "address": fields.get("обращение") or fields.get("address") or name,
            "gender": gender,
            "notes": fields.get("примечание") or fields.get("notes") or ""}


def load():
    try:
        with open(_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def upsert(contact: dict):
    """Merge a contact into the store. Returns the merged record."""
    with _lock:
        data = load()
        key = (contact.get("name") or "").strip().lower()
        if not key:
            return None
        old = data.get(key, {})
        rec = {"name": contact["name"],
               "address": contact.get("address") or old.get("address") or contact["name"],
               "gender": contact.get("gender") or old.get("gender", ""),
               "notes": contact.get("notes") or old.get("notes", ""),
               "updated": time.strftime("%Y-%m-%d %H:%M")}
        # keep any richer gender the model didn't resend
        data[key] = rec
        tmp = _PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, _PATH)
        return rec


def _gender_word(rec):
    return {"f": "женский", "m": "мужской"}.get(rec.get("gender", ""), "не указан")


def render_block(current: dict | None = None):
    """Prompt block: known people + who we are talking to right now."""
    data = load()
    lines = []
    if current:
        lines.append(
            f"СЕЙЧАС СО МНОЙ ГОВОРИТ: {current.get('address', current.get('name'))} "
            f"(имя: {current.get('name')}, род: {_gender_word(current)})."
        )
    if data:
        profs = "; ".join(
            f"{r.get('address', r['name'])} — имя {r['name']}, род: {_gender_word(r)}"
            + (f", {r['notes']}" if r.get("notes") else "")
            for r in list(data.values())[:12]
        )
        lines.append(f"Ранее я была знакома с: {profs}.")
    if not lines:
        return ""
    return "\n".join(lines)
