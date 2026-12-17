#!/usr/bin/env bash
# Stop a background ARC server started by start_arc_server.sh.
# Usage: ./stop_arc_server.sh [port]
set -uo pipefail
cd "$(dirname "$0")"
PORT="${1:-8080}"
PIDFILE="logs/server_${PORT}.pid"
if [ -f "$PIDFILE" ]; then
  PID=$(cat "$PIDFILE" 2>/dev/null || true)
  if [ -n "${PID:-}" ] && kill -0 "$PID" 2>/dev/null; then
    kill "$PID" 2>/dev/null || true
    sleep 1
    kill -9 "$PID" 2>/dev/null || true
    echo "stopped pid $PID (port $PORT)"
  else
    echo "no running process for pid ${PID:-?} (port $PORT)"
  fi
  rm -f "$PIDFILE"
else
  echo "no pidfile for port $PORT"
fi
