#!/usr/bin/env bash
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd -- "$ROOT"

CONFIG="${1:-examples/RL/config_T1_rank_add.yaml}"
if [[ "$CONFIG" != /* ]]; then
    CONFIG="$ROOT/$CONFIG"
fi

# Load rjt_rl from this checkout when an older copy is installed in Python.
exec python -u -m scripts.rl.train_ppo "yaml=$CONFIG"
