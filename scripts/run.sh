#!/usr/bin/env bash
set -euo pipefail
HRI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${HRI_PYTHON:-}" ]]; then
  HRI_INTERPRETER="$HRI_PYTHON"
elif [[ -x "$HRI_ROOT/.venv/bin/python" ]]; then
  HRI_INTERPRETER="$HRI_ROOT/.venv/bin/python"
else
  HRI_INTERPRETER=python3
fi
export PYTHONPATH="$HRI_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$HRI_ROOT"
exec "$HRI_INTERPRETER" "$@"
