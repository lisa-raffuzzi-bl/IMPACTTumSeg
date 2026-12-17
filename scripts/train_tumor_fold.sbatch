#!/bin/bash
#SBATCH --partition=<PARTITION>
#SBATCH --gres=gpu:<GPU_COUNT>
#SBATCH --time=<TIME>

set -euo pipefail

REPOSITORY=<REPOSITORY_PATH>
DATASET_ROOT=<CBCT_DATASET_ROOT>
SPLITS_ROOT=<SPLITS_ROOT>
RUN_ROOT=<RUN_ROOT>
INIT_CHECKPOINT=<RELEASED_3D_FOLD_SAFETENSORS>
FOLD=<FOLD_NUMBER>
GPU=<GPU_ID>
MAX_ITERATIONS=${MAX_ITERATIONS:-50000}

cd "$REPOSITORY"
"$REPOSITORY/.venv/bin/python" tools/run_training.py \
  --config "$REPOSITORY/configs/train_3d_tumor.yml" \
  --dataset-root "$DATASET_ROOT" \
  --splits-root "$SPLITS_ROOT" \
  --split-name "fold${FOLD}" \
  --run-root "$RUN_ROOT/fold${FOLD}" \
  --init-checkpoint "$INIT_CHECKPOINT" \
  --max-iterations "$MAX_ITERATIONS" \
  --gpu "$GPU"
