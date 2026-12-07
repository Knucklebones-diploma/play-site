#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export REINFORCE_V1_MODEL_PATH="$PWD/models/v1.npz"

if [[ ! -f "$REINFORCE_V1_MODEL_PATH" || ! -r "$REINFORCE_V1_MODEL_PATH" ]]; then
    printf 'Cannot read V1 model: %s\n' "$REINFORCE_V1_MODEL_PATH" >&2
    exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
    printf 'Python environment is missing: %s/.venv/bin/python\n' "$PWD" >&2
    exit 1
fi

exec .venv/bin/python -m uvicorn main:app "$@"
