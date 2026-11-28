#!/usr/bin/env bash
# macOS / Linux: create the shared virtualenv, install packages and start the Week 10 app.
# Needs Python 3.11+ (scikit-learn 1.8 is required to load the saved models).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
if [ ! -x ../.venv/bin/python ]; then
  "$PY" -m venv ../.venv
fi
../.venv/bin/python -m pip install -q -r requirements.txt
echo "Open http://127.0.0.1:8000 in your browser."
exec ../.venv/bin/python -m uvicorn dhaka_air.main:app --host 127.0.0.1 --port 8000
