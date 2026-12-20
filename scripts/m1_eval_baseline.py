#!/usr/bin/env python
"""Original-protocol Square baseline using FPO env + policy, with safe EMA load."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
FPO = REPO / "third_party" / "fpo-control" / "manipulation_experiments"
sys.path[:0] = [str(REPO), str(FPO)]

from rmpi_square.fpo_policy import load_square_policy  # noqa: E402
from src.dexmg_env import create_vectorized_env  # noqa: E402


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = successes / n
    den = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    adj = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return float((centre - adj) / den), float((centre + adj) / den)


def run_eval(args: argparse.Namespace) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = load_square_policy(
        args.checkpoint,
        device=device,
        load_ema=True,
        n_action_steps=args.n_action_steps,
    )
    # Same mapping as eval_checkpoint.py:529-541
    expected_image_keys = [k.replace("observation.images.", "") for k in policy.config.image_features]
    env = create_vectorized_env(
        env_name=args.eval_env,
        num_envs=args.num_envs,
        device="cuda" if device == "cuda" else "cpu",
        camera_size=args.camera_size,
        render_size=(240, 320),
        video_key=args.camera_name,
        debug=args.debug,
        expected_image_keys=expected_image_keys,
    )
    policy.init_action_buffers(args.num_envs)
    policy.reset()

    obs, _ = env.reset()
    successes_list = [[] for _ in range(args.num_envs)]
    dones_list = [[] for _ in range(args.num_envs)]
    episode_steps = [0] * args.num_envs
    episode_returns = [0.0] * args.num_envs
    all_lengths: list[int] = []
    all_successes: list[int] = []
    all_returns: list[float] = []
    saved_obs: list[dict[str, np.ndarray]] = []
    total_steps = 0
    t0 = time.perf_counter()
    done_episodes = 0

    while done_episodes < args.num_episodes:
        if args.save_obs and len(saved_obs) < args.save_obs:
            cpu_obs = {
                k: (v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v))
                for k, v in obs.items()
            }
            # store per-env observations
            for i in range(args.num_envs):
                if len(saved_obs) >= args.save_obs:
                    break
                saved_obs.append({k: v[i].copy() for k, v in cpu_obs.items()})

        with torch.inference_mode():
            action, _ = policy.select_action(obs, zero_sampling=args.zero_sampling)
        obs, reward, terminated, truncated, _ = env.step(action)
        for env_idx in range(args.num_envs):
            episode_returns[env_idx] += float(reward[env_idx].item())
            episode_steps[env_idx] += 1
        total_steps += args.num_envs
        done = terminated | truncated
        if any(done):
            terminated_envs = torch.where(done)[0]
            success_envs = set(int(i) for i in torch.where(reward == 1.0)[0].tolist())
            policy.reset(env_ids=terminated_envs)
            for env_idx_tensor in terminated_envs:
                env_idx = int(env_idx_tensor.item())
                is_success = int(env_idx in success_envs)
                dones_list[env_idx].append(1)
                successes_list[env_idx].append(is_success)
                all_returns.append(episode_returns[env_idx])
                all_lengths.append(episode_steps[env_idx])
                all_successes.append(is_success)
                episode_returns[env_idx] = 0.0
                episode_steps[env_idx] = 0
                done_episodes = sum(sum(x) for x in dones_list)
                if done_episodes >= args.num_episodes:
                    break
        if total_steps % 1000 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"steps={total_steps} episodes={done_episodes} "
                f"successes={sum(all_successes)} fps={total_steps / max(elapsed, 1e-9):.2f}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    # Keep only the first num_episodes completed (vectorized eval may overshoot by < num_envs)
    all_successes = all_successes[: args.num_episodes]
    all_lengths = all_lengths[: args.num_episodes]
    all_returns = all_returns[: args.num_episodes]
    n = len(all_successes)
    successes = int(sum(all_successes))
    lo, hi = wilson_interval(successes, n)
    result = {
        "checkpoint": str(args.checkpoint),
        "eval_env": args.eval_env,
        "num_episodes": n,
        "successes": successes,
        "success_rate": successes / n if n else 0.0,
        "wilson95": [lo, hi],
        "avg_episode_length": float(np.mean(all_lengths)) if all_lengths else 0.0,
        "std_episode_length": float(np.std(all_lengths)) if all_lengths else 0.0,
        "avg_return": float(np.mean(all_returns)) if all_returns else 0.0,
        "wall_clock_sec": elapsed,
        "total_env_steps": total_steps,
        "fps": total_steps / elapsed if elapsed > 0 else 0.0,
        "zero_sampling": bool(args.zero_sampling),
        "n_action_steps": int(args.n_action_steps),
        "sampling_steps": int(policy.config.sampling_steps),
        "horizon": int(policy.config.horizon),
        "num_envs": int(args.num_envs),
        "load_ema": True,
        "seed": args.seed,
        "camera_size": args.camera_size,
        "image_keys": expected_image_keys,
        "episode_successes": all_successes,
        "episode_lengths": all_lengths,
        "episode_returns": all_returns,
    }
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    if saved_obs:
        np.savez_compressed(
            out_dir / "observations.npz",
            **{
                k: np.stack([o[k] for o in saved_obs], axis=0)
                for k in saved_obs[0]
            },
        )
    env.close()
    print(json.dumps({k: result[k] for k in result if not k.startswith("episode_")}, indent=2))
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(REPO / "checkpoints/fpo/trc7rbt0_step_110000"))
    p.add_argument("--eval-env", default="Square")
    p.add_argument("--num-episodes", type=int, default=200)
    p.add_argument("--num-envs", type=int, default=30)
    p.add_argument("--n-action-steps", type=int, default=16)
    p.add_argument("--zero-sampling", type=lambda s: str(s).lower() in {"1", "true", "yes"}, default=True)
    p.add_argument("--camera-size", type=int, default=84)
    p.add_argument("--camera-name", default="agentview")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--save-obs", type=int, default=0)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()
    if args.seed is not None:
        import random

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    run_eval(args)


if __name__ == "__main__":
    main()
