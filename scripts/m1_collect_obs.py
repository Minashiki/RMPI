#!/usr/bin/env python
"""Collect real Square observations from native FPO rollouts."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
FPO = REPO / "third_party" / "fpo-control" / "manipulation_experiments"
sys.path[:0] = [str(REPO), str(FPO)]

from rmpi_square.fpo_policy import load_square_policy  # noqa: E402
from src.dexmg_env import create_vectorized_env  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(REPO / "checkpoints/fpo/trc7rbt0_step_110000"))
    p.add_argument("--num-obs", type=int, default=256)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--n-action-steps", type=int, default=16)
    p.add_argument("--output", default=str(REPO / "runs/M1/obs_rollout.npz"))
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = load_square_policy(args.checkpoint, device=device, load_ema=True, n_action_steps=args.n_action_steps)
    expected = [k.replace("observation.images.", "") for k in policy.config.image_features]
    env = create_vectorized_env(
        env_name="Square",
        num_envs=args.num_envs,
        device="cuda",
        camera_size=84,
        video_key="agentview",
        debug=False,
        expected_image_keys=expected,
    )
    policy.init_action_buffers(args.num_envs)
    obs, _ = env.reset()
    policy.reset()
    saved = {k: [] for k in obs}
    while min(len(v) for v in saved.values()) < args.num_obs:
        for k, v in obs.items():
            arr = v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
            for i in range(arr.shape[0]):
                if len(saved[k]) < args.num_obs:
                    saved[k].append(arr[i].copy())
        with torch.inference_mode():
            action, _ = policy.select_action(obs, zero_sampling=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated | truncated
        if any(done):
            policy.reset(env_ids=torch.where(done)[0])
    env.close()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: np.stack(v[: args.num_obs], 0) for k, v in saved.items()})
    print(f"saved {args.num_obs} observations to {out}")


if __name__ == "__main__":
    main()
