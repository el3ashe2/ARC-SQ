#!/usr/bin/env bash
# Start the ARC OpenAI-compatible server in the background.
# Usage: ./start_arc_server.sh <model.arc> [port] [max_new_tokens] [host]
#   e.g. ./start_arc_server.sh qwen3.5-9b-v4.arc 8092
#        ./start_arc_server.sh qwen3.5-9b-v4.arc 8092 auto 0.0.0.0
# Logs: logs/server_<port>.log   PID: logs/server_<port>.pid
set -euo pipefail
cd "$(dirname "$0")"

ARC="${1:?usage: ./start_arc_server.sh <model.arc> [port] [max_new] [host]}"
PORT="${2:-8080}"
MAXNEW="${3:-auto}"
HOST="${4:-127.0.0.1}"
mkdir -p logs

PIDFILE="logs/server_${PORT}.pid"
if [ -f "$PIDFILE" ]; then
  OLD=$(cat "$PIDFILE" 2>/dev/null || true)
  if [ -n "${OLD:-}" ] && kill -0 "$OLD" 2>/dev/null; then
    kill "$OLD" 2>/dev/null || true
    sleep 1
    kill -9 "$OLD" 2>/dev/null || true
  fi
fi

nohup python3 -u -m arc_sq.server --arc "$ARC" --host "$HOST" --port "$PORT" \
  --max-new-tokens "$MAXNEW" > "logs/server_${PORT}.log" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
echo "started pid $(cat "$PIDFILE") on http://${HOST}:${PORT}/v1  (log: logs/server_${PORT}.log)"
