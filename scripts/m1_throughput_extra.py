#!/usr/bin/env python
"""Longer 30-env FPS window and encode+sample score-replay timing."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
FPO = REPO / "third_party" / "fpo-control" / "manipulation_experiments"
sys.path[:0] = [str(REPO), str(FPO)]

from rmpi_square.fpo_policy import load_adapter  # noqa: E402
from scripts.m1_throughput import measure_env_fps, sync  # noqa: E402


def main() -> None:
    fps = measure_env_fps(30, min_steps=12000, n_action_steps=16)
    print("fps_30_long", fps, flush=True)

    adapter = load_adapter(device="cuda", n_action_steps=16, zero_sampling=True)
    data = np.load(REPO / "runs/M1/obs_rollout.npz")
    n_traj, decisions = 32, 21
    idx = np.arange(n_traj * decisions) % data["observation.state"].shape[0]
    obs = {
        "observation.state": torch.from_numpy(data["observation.state"][idx]).to(adapter.device),
        "observation.images.agentview": torch.from_numpy(data["observation.images.agentview"][idx]).to(
            adapter.device
        ),
    }

    def replay():
        cond = adapter.encode(obs)
        xi = adapter.initial_noise(cond.shape[0])
        return adapter.sample(adapter.theta0, cond, xi)

    _ = replay()
    sync()
    repeats = 5
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = replay()
    sync()
    elapsed = (time.perf_counter() - t0) / repeats
    sample = {
        "n_traj": n_traj,
        "decisions_per_traj": decisions,
        "n_obs": int(n_traj * decisions),
        "encode_sample_sec": elapsed,
        "repeats": repeats,
    }
    print("sample_replay", sample, flush=True)
    out = {"fps_30_long": fps, "sample_replay": sample}
    path = REPO / "runs/M1/throughput_extra.json"
    path.write_text(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
