#!/usr/bin/env bash
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
export MUJOCO_GL=egl
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO:$REPO/third_party/fpo-control/manipulation_experiments:$REPO/Docs/response_matched_policy_improvement"
PY="${PYTHON:-$HOME/anaconda3/envs/RMPI/bin/python}"
mkdir -p runs/M2/timing runs/M2/logs

echo "=== sequential timing seed 100 ==="
for method in rmpi es_lowdim fullchain_pg; do
  echo "timing $method"
  CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1 \
    "$PY" -B -m rmpi_square.train --config configs/m2_square.yaml --method "$method" --seed 100 \
    --out "runs/M2/timing/$method" --max-rounds 3 --eval-end-only \
    > "runs/M2/logs/timing_${method}.log" 2>&1
done

echo "timing pilot sequential done; concurrency is scripts/m2_concurrency.sh"
