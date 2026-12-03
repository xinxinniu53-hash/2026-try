#!/usr/bin/env bash
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd -- "$ROOT"

exec python -u "$ROOT/scripts/rl/train_ppo.py" "yaml=$ROOT/examples/RL/config_T1_rank_add.yaml"
