#!/usr/bin/env bash
# Restart the production avatar server on :8082 with the LOCAL LLM
# (ollama qwen3-work — shared resident model; 64 GB cannot hold a second
# pinned 9B, and evict-vs-evict with OpenViking/DSH stalled replies mid-chat,
# seen 09.12; do not switch avatars to a cloud model without consent).
# TTS stays local (qwen3-TTS > silero > piper chain, defined in voicechat/config.py).
set -u
cd "$(dirname "$0")/.." || exit 1

set -a; source "$HOME/.hermes/.env" 2>/dev/null; set +a
KEY="${HERMES_MODEL_API_KEY:-${TOKENPLAN_API_KEY:-}}"
if [ -z "$KEY" ]; then echo "FATAL: TOKENPLAN_API_KEY not set" >&2; exit 1; fi

PID=$(lsof -t -nP -iTCP:8082 -sTCP:LISTEN 2>/dev/null || true)
[ -n "$PID" ] && { kill "$PID"; sleep 3; }
pkill -f "voicechat/server.py --port 8082" 2>/dev/null || true
pgrep -f "worker.py --model-dir" | while read -r p; do
  ppid=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
  [ "$ppid" = "1" ] && kill "$p" 2>/dev/null || true
done
sleep 2

nohup env HOME="$HOME" \
  PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin" \
  TMPDIR=/tmp \
  AF_TTS_RU_ENGINE="silero" \
  AF_TTS_RU_SPEAKER="xenia" \
  AF_TTS_RU_PITCH="1.0" \
  AF_LLM_BASE_URL="http://127.0.0.1:11434/v1" \
  AF_LLM_MODEL="qwen3-work:latest" \
  AF_LLM_API_KEY="ollama" \
  AF_LLM_REASONING_EFFORT="none" \
  AF_LLM_MAX_TOKENS="800" \
  ./.venv/bin/python -u voicechat/server.py --port 8082 >> logs/server.log 2>&1 &

for i in 1 2 3 4 5 6; do
  sleep 5
  lsof -t -nP -iTCP:8082 -sTCP:LISTEN >/dev/null && break
done
NEW=$(lsof -t -nP -iTCP:8082 -sTCP:LISTEN 2>/dev/null | head -1)
if [ -n "$NEW" ]; then
  echo "running (ollama qwen3-work): pid=$NEW"
else
  echo "FATAL: not listening; last log lines:" >&2; tail -5 logs/server.log >&2; exit 1
fi
