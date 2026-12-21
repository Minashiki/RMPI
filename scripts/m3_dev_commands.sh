#!/usr/bin/env bash
# Print tmux commands that start the development-seed queues. Does not write files.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
PY="${PYTHON:-$HOME/anaconda3/envs/RMPI/bin/python}"
PHASE="${1:-1}"
SIGMA="${2:-}"

if [[ "$PHASE" == "1" ]]; then
  "$PY" -B "$REPO/scripts/m3_run_queue.py" --print-tmux --phase 1
elif [[ "$PHASE" == "2" ]]; then
  if [[ -z "$SIGMA" ]]; then
    echo "usage: bash scripts/m3_dev_commands.sh 2 <sigma>" >&2
    exit 1
  fi
  "$PY" -B "$REPO/scripts/m3_run_queue.py" --print-tmux --phase 2 --sigma "$SIGMA"
else
  echo "usage: bash scripts/m3_dev_commands.sh [1|2] [sigma]" >&2
  exit 1
fi
