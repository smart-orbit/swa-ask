#!/usr/bin/env bash
# Batch-train all weather observation modes.
#
# Usage:
#   TOTAL_TIMESTEPS=2000000 N_ENVS=6 bash scripts/train_all_modes.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-2000000}"
N_ENVS="${N_ENVS:-6}"
TENSORBOARD_LOG="${TENSORBOARD_LOG:-tensorboard}"
MODEL_DIR="${MODEL_DIR:-model}"
MODES=(Baseline A F D)

mkdir -p "$TENSORBOARD_LOG" "$MODEL_DIR"

for MODE in "${MODES[@]}"; do
  echo "============================================================"
  echo "Training mode: $MODE"
  echo "Total timesteps: $TOTAL_TIMESTEPS"
  echo "Number of envs: $N_ENVS"
  echo "============================================================"

  python -m swa_ask.train \
    --weather-obs-mode "$MODE" \
    --total-timesteps "$TOTAL_TIMESTEPS" \
    --n-envs "$N_ENVS"
done
