#!/usr/bin/env python
"""M1 throughput and timing measurements."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
FPO = REPO / "third_party" / "fpo-control" / "manipulation_experiments"
DOCS = REPO / "Docs" / "response_matched_policy_improvement"
sys.path[:0] = [str(REPO), str(FPO), str(DOCS)]

from rmpi import response  # noqa: E402
from rmpi_square.fpo_policy import load_adapter, load_square_policy  # noqa: E402
from src.dexmg_env import create_vectorized_env  # noqa: E402


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_env_fps(num_envs: int, min_steps: int, n_action_steps: int) -> dict:
    device = "cuda"
    policy = load_square_policy(device=device, load_ema=True, n_action_steps=n_action_steps)
    expected = [k.replace("observation.images.", "") for k in policy.config.image_features]
    env = create_vectorized_env(
        env_name="Square",
        num_envs=num_envs,
        device=device,
        camera_size=84,
        video_key="agentview",
        debug=False if num_envs > 1 else True,
        expected_image_keys=expected,
    )
    policy.init_action_buffers(num_envs)
    obs, _ = env.reset()
    policy.reset()
    # warmup
    for _ in range(20):
        with torch.inference_mode():
            action, _ = policy.select_action(obs, zero_sampling=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated | truncated
        if any(done):
            policy.reset(env_ids=torch.where(done)[0])
    sync()
    t0 = time.perf_counter()
    steps = 0
    while steps < min_steps:
        with torch.inference_mode():
            action, _ = policy.select_action(obs, zero_sampling=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated | truncated
        if any(done):
            policy.reset(env_ids=torch.where(done)[0])
        steps += num_envs
    sync()
    elapsed = time.perf_counter() - t0
    env.close()
    return {
        "num_envs": num_envs,
        "env_steps": steps,
        "elapsed_sec": elapsed,
        "env_steps_per_sec": steps / elapsed,
    }


def measure_infer(adapter, batch: int, repeats: int = 50) -> dict:
    obs = {
        "observation.state": torch.zeros(batch, 9, device=adapter.device),
        "observation.images.agentview": torch.rand(batch, 3, 84, 84, device=adapter.device),
    }
    # warmup
    for _ in range(5):
        cond = adapter.encode(obs)
        xi = adapter.initial_noise(batch)
        _ = adapter.sample(adapter.theta0, cond, xi)
    sync()
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = adapter.encode(obs)
    sync()
    encode_s = (time.perf_counter() - t0) / repeats
    cond = adapter.encode(obs)
    xi = adapter.initial_noise(batch)
    sync()
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = adapter.sample(adapter.theta0, cond, xi)
    sync()
    sample_s = (time.perf_counter() - t0) / repeats
    return {
        "batch": batch,
        "encode_sec": encode_s,
        "sample_sec": sample_s,
        "infer_sec": encode_s + sample_s,
        "repeats": repeats,
    }


def measure_jvp(adapter, obs_npz: Path, n: int = 32, repeats: int = 10) -> dict:
    data = np.load(obs_npz)
    obs = {
        "observation.state": torch.from_numpy(data["observation.state"][:n]).to(adapter.device),
        "observation.images.agentview": torch.from_numpy(data["observation.images.agentview"][:n]).to(adapter.device),
    }
    cond = adapter.encode(obs)
    xi = adapter.initial_noise(n)
    sampler = adapter.make_sampler(cond, xi)
    theta = adapter.theta0.detach()
    g = torch.Generator(device=theta.device)
    g.manual_seed(0)
    p1 = torch.randn(theta.shape, device=theta.device, generator=g)
    p1 = p1 / p1.norm()
    p2 = torch.randn(theta.shape, device=theta.device, generator=g)
    p2 = p2 / p2.norm()

    def full_map(th):
        return sampler.full(th)

    prefix = tuple(t.detach() for t in sampler._prefix(theta))

    def local_map(th):
        return sampler._last(th, prefix)

    # warmup
    _ = response(full_map, theta, p1)
    _ = response(local_map, theta, p1)
    sync()
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = response(full_map, theta, p1)
        _ = response(full_map, theta, p2)
    sync()
    full_s = (time.perf_counter() - t0) / repeats
    sync()
    t0 = time.perf_counter()
    for _ in range(repeats):
        y = local_map(theta)
        v = torch.randn_like(y)
        # local VJP
        th = theta.detach().requires_grad_(True)
        out = local_map(th)
        torch.autograd.grad(out, th, v)
    sync()
    local_s = (time.perf_counter() - t0) / repeats
    return {
        "n_obs": n,
        "full_jvp_2dir_sec": full_s,
        "local_vjp_sec": local_s,
        "repeats": repeats,
    }


def measure_score_replay(adapter, obs_npz: Path, n_traj: int, decisions: int, repeats: int = 3) -> dict:
    data = np.load(obs_npz)
    n_avail = data["observation.state"].shape[0]
    # Use up to n_traj * decisions observations, cycling if needed.
    idx = np.arange(n_traj * decisions) % n_avail
    obs = {
        "observation.state": torch.from_numpy(data["observation.state"][idx]).to(adapter.device),
        "observation.images.agentview": torch.from_numpy(data["observation.images.agentview"][idx]).to(adapter.device),
    }
    theta = adapter.theta0.detach()
    p = torch.randn_like(theta)
    p = p / p.norm()

    def run_once():
        cond = adapter.encode(obs)
        xi = adapter.initial_noise(cond.shape[0])
        sampler = adapter.make_sampler(cond, xi)
        return response(lambda th: sampler.full(th), theta, p)

    _ = run_once()
    sync()
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = run_once()
    sync()
    elapsed = (time.perf_counter() - t0) / repeats
    return {
        "n_traj": n_traj,
        "decisions_per_traj": decisions,
        "n_obs": int(n_traj * decisions),
        "score_replay_sec": elapsed,
        "repeats": repeats,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--obs", default=str(REPO / "runs/M1/obs_rollout.npz"))
    p.add_argument("--avg-episode-length", type=float, default=0.0)
    p.add_argument("--output", default=str(REPO / "runs/M1/throughput.json"))
    args = p.parse_args()

    adapter = load_adapter(device="cuda", n_action_steps=16, zero_sampling=True)
    results = {}
    print("measuring 30-env fps...", flush=True)
    results["fps_30"] = measure_env_fps(30, min_steps=2000, n_action_steps=16)
    print(results["fps_30"], flush=True)
    print("measuring 1-env fps...", flush=True)
    results["fps_1"] = measure_env_fps(1, min_steps=2000, n_action_steps=16)
    print(results["fps_1"], flush=True)
    print("measuring inference...", flush=True)
    results["infer_b30"] = measure_infer(adapter, batch=30)
    print(results["infer_b30"], flush=True)
    obs_path = Path(args.obs)
    if obs_path.exists():
        print("measuring JVP/VJP...", flush=True)
        results["jvp"] = measure_jvp(adapter, obs_path, n=32)
        print(results["jvp"], flush=True)
        avg_len = args.avg_episode_length if args.avg_episode_length > 0 else 320.0
        decisions = max(1, int(round(avg_len / 16.0)))
        print("measuring score replay...", flush=True)
        results["score_replay"] = measure_score_replay(adapter, obs_path, n_traj=32, decisions=decisions)
        print(results["score_replay"], flush=True)
    Path(args.output).write_text(json.dumps(results, indent=2))
    print("wrote", args.output)


if __name__ == "__main__":
    main()
