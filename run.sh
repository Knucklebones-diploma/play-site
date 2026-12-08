#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ ! ${REINFORCE_V1_MODEL_PATH+x} && -f models/v1.npz && -r models/v1.npz ]]; then
    export REINFORCE_V1_MODEL_PATH="models/v1.npz"
fi
if [[ ! ${REINFORCE_V2_MODEL_PATH+x} && -f models/v2.npz && -r models/v2.npz ]]; then
    export REINFORCE_V2_MODEL_PATH="models/v2.npz"
fi
export OPTIMAL_VALUES_PATH="${OPTIMAL_VALUES_PATH-optimal_models}"

if [[ ! -x .venv/bin/python ]]; then
    printf 'Python environment is missing: %s/.venv/bin/python\n' "$PWD" >&2
    exit 1
fi

exec .venv/bin/python -m uvicorn main:app "$@"
