#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${DEMO_PORT:-8020}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv-taste/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

cd "$ROOT_DIR"
exec "$PYTHON_BIN" -m uvicorn webdemo.app:app \
  --host 0.0.0.0 \
  --port "$PORT"
