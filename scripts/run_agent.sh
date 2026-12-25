#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
elif [[ -x "$ROOT/../../work/env/bin/python" ]]; then
  PYTHON="$ROOT/../../work/env/bin/python"
else
  PYTHON="${PYTHON:-python3.11}"
fi

export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

# Reuse the model cache prepared in this workspace. A fresh clone falls back
# to the project-local .cache directory configured by Settings.
if [[ -z "${HF_HOME:-}" && -d "$ROOT/../../work/hf-cache" ]]; then
  export HF_HOME="$ROOT/../../work/hf-cache"
fi

exec "$PYTHON" "$ROOT/scripts/ask.py" "$@"
