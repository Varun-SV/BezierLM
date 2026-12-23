#!/usr/bin/env bash
# One-time setup on a Linux or WSL2 training machine. Uses the CPU and network only.
set -euo pipefail
cd "$(dirname "$0")/.."
workers="${1:-4}"  # processes for the dataset build; keep low while the PC is in use
if [ ! -d .venv ]; then
  if command -v uv >/dev/null; then uv venv --seed --python 3.12 .venv; else python3.12 -m venv .venv; fi
fi
python=.venv/bin/python
"$python" -m pip install --upgrade pip
"$python" -m pip install -e '.[dev,train]'
"$python" -m pytest -q
[ -f work/v1/summary.json ] || "$python" -m bezierlm dataset build --workers "$workers"
"$python" -m bezierlm doctor || true
echo 'If every check says ok, continue with the smoke run in RUNBOOK.md.'
