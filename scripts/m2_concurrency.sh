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

run_conc() {
  local n="$1"
  local tag="conc_${n}"
  mkdir -p "runs/M2/timing/$tag"
  echo "=== concurrency $n ==="
  local pids=()
  local i
  for i in $(seq 0 $((n-1))); do
    local gpu=$((i % 2))
    CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" \
      "$PY" -B -m rmpi_square.train --config configs/m2_concurrency.yaml --method rmpi --seed $((200+i)) \
      --out "runs/M2/timing/$tag/job$i" --no-eval \
      > "runs/M2/logs/${tag}_job${i}.log" 2>&1 &
    pids+=($!)
  done
  local pid
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
}

echo "=== concurrency solo ==="
CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1 \
  "$PY" -B -m rmpi_square.train --config configs/m2_concurrency.yaml --method rmpi --seed 200 \
  --out "runs/M2/timing/conc_1/job0" --no-eval \
  > "runs/M2/logs/conc_1_job0.log" 2>&1

run_conc 2
run_conc 4
run_conc 6
echo "concurrency done"
