#!/usr/bin/env bash
# Cross-platform launcher for the econlab workbench.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(pwd)/src"
PY=".venv/Scripts/python.exe"
[ -x "$PY" ] || PY=".venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "[econlab] .venv not found. Create it first:" >&2
  echo "  python -m venv .venv && .venv/Scripts/python -m pip install -r requirements.lock.txt" >&2
  exit 1
fi
echo "[econlab] workbench -> http://127.0.0.1:8765/ (Ctrl+C to stop)"
exec "$PY" scripts/serve.py --port 8765 --no-browser
