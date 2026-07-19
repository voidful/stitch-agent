#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PID_FILE="${DEMO_PID_FILE:-$ROOT_DIR/webdemo/.live.pid}"
LOG_FILE="${DEMO_LOG_FILE:-$ROOT_DIR/webdemo/live.log}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv-taste/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if kill -0 "$PID" 2>/dev/null; then
    echo "STITCH-S Live is already running (PID $PID)"
    exit 0
  fi
  rm -f "$PID_FILE"
fi

cd "$ROOT_DIR"
nohup setsid "$PYTHON_BIN" -m webdemo.serve_live "$@" \
  >"$LOG_FILE" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > "$PID_FILE"

sleep 1
if ! kill -0 "$PID" 2>/dev/null; then
  rm -f "$PID_FILE"
  tail -80 "$LOG_FILE"
  exit 1
fi

echo "STITCH-S Live started (PID $PID)"
echo "Log: $LOG_FILE"
