#!/usr/bin/env python
"""Export Square EMA weights to safetensors. After this, M2 never reads pickle."""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "third_party/fpo-control/manipulation_experiments")]

from rmpi_square.fpo_policy import load_square_policy  # noqa: E402

SRC = REPO / "checkpoints" / "fpo" / "trc7rbt0_step_110000"
DST = REPO / "checkpoints" / "fpo" / "trc7rbt0_step_110000_ema"
HASH_PATH = REPO / "env" / "ema_export.sha256"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    policy = load_square_policy(SRC, device="cpu", load_ema=True, n_action_steps=16, source="pickle")
    n_tensors = len(policy.state_dict())
    if n_tensors != 35:
        raise RuntimeError(f"expected 35 policy tensors, got {n_tensors}")
    state = {k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()}
    weights_path = DST / "model.safetensors"
    save_file(state, str(weights_path))
    src_config = SRC / "policy" / "config.json"
    shutil.copy2(src_config, DST / "config.json")
    digest = sha256_file(weights_path)
    HASH_PATH.write_text(f"{digest}  checkpoints/fpo/trc7rbt0_step_110000_ema/model.safetensors\n")
    print(f"exported {len(state)} tensors to {weights_path}")
    print(f"sha256 {digest}")
    print(f"wrote {HASH_PATH}")


if __name__ == "__main__":
    main()
