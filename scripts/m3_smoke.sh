#!/usr/bin/env bash
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-1}"
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO:$REPO/third_party/fpo-control/manipulation_experiments:$REPO/Docs/response_matched_policy_improvement"
PY="${PYTHON:-$HOME/anaconda3/envs/RMPI/bin/python}"
mkdir -p runs/M3/smoke runs/M3/logs
for method in frozen fullchain_pg sfg rmpi_iso rmpi_shared es_lowdim rmpi; do
  echo "smoke $method"
  "$PY" -B -m rmpi_square.train --config configs/m3_smoke.yaml --method "$method" --seed 0 \
    --out "runs/M3/smoke/$method" \
    > "runs/M3/logs/smoke_${method}.log" 2>&1
  echo "smoke $method exit $?"
done
echo "all smoke done"
