"""Fixed-scene clean-policy evaluation."""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from rmpi_square.crn import eval_scene_seeds
from rmpi_square.envs import SyncVectorSquare
from rmpi_square.fpo_policy import FPOSquareAdapter
from rmpi_square.rollout import clean_actions, unnormalize_chunk


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = successes / n
    den = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    adj = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return float((centre - adj) / den), float((centre + adj) / den)


def evaluate_policy(
    vec: SyncVectorSquare,
    adapter: FPOSquareAdapter,
    theta: torch.Tensor,
    n_scenes: int = 200,
    max_steps: int = 400,
    chunk: int = 16,
    eval_set: str = "formal",
) -> dict:
    seeds = eval_scene_seeds(n_scenes, eval_set=eval_set)
    num_envs = vec.num_envs
    successes = []
    lengths = []
    t0 = time.perf_counter()
    n_waves = (n_scenes + num_envs - 1) // num_envs
    for wave in range(n_waves):
        start = wave * num_envs
        real = min(num_envs, n_scenes - start)
        wave_seeds = seeds[start : start + real]
        # Dummy seeds keep idle workers busy without touching the eval list.
        while len(wave_seeds) < num_envs:
            wave_seeds.append(20_000_000 + wave * num_envs + len(wave_seeds))
        obs_now = vec.reset_scenes(wave_seeds)
        active = np.zeros(num_envs, dtype=bool)
        active[:real] = True
        elapsed = np.zeros(num_envs, dtype=np.int32)
        success = np.zeros(num_envs, dtype=bool)
        while bool(active.any()):
            active_ids = np.flatnonzero(active)
            bases = clean_actions(adapter, theta, [obs_now[i] for i in active_ids], batch_size=len(active_ids))
            env_chunks = unnormalize_chunk(adapter, bases)
            for k in range(chunk):
                if not bool(active.any()):
                    break
                actions = np.zeros((num_envs, adapter.action_dim), dtype=np.float32)
                for local, i in enumerate(active_ids):
                    if active[i]:
                        actions[i] = env_chunks[local, k]
                stepped = vec.step_active(actions, active)
                for i in np.flatnonzero(active):
                    stored, reward, succ, timeout, _ = stepped[i]
                    elapsed[i] += 1
                    obs_now[i] = stored
                    if succ or timeout or elapsed[i] >= max_steps:
                        success[i] = bool(succ)
                        active[i] = False
        for i in range(real):
            successes.append(int(success[i]))
            lengths.append(int(elapsed[i]))
    n = len(successes)
    succ_n = int(sum(successes))
    lo, hi = wilson_interval(succ_n, n)
    return {
        "n": n,
        "successes": succ_n,
        "success_rate": succ_n / max(n, 1),
        "wilson_low": lo,
        "wilson_high": hi,
        "mean_length": float(np.mean(lengths)) if lengths else 0.0,
        "lengths": lengths,
        "success_flags": successes,
        "seconds": time.perf_counter() - t0,
    }


def trapezoid_auc(points: list[tuple[float, float]], budget: float) -> float:
    """Trapezoid AUC on [0, budget], linearly interpolating the value at budget."""
    if not points:
        return 0.0
    budget = float(budget)
    pts = sorted(points, key=lambda x: x[0])
    clipped: list[tuple[float, float]] = []
    for i, (x, y) in enumerate(pts):
        x = float(x)
        y = float(y)
        if x < budget:
            clipped.append((x, y))
            continue
        if x == budget:
            clipped.append((x, y))
            break
        if clipped:
            x0, y0 = clipped[-1]
            if x != x0:
                yb = y0 + (y - y0) * (budget - x0) / (x - x0)
            else:
                yb = y
            clipped.append((budget, float(yb)))
        elif i > 0:
            x0, y0 = float(pts[i - 1][0]), float(pts[i - 1][1])
            yb = y0 + (y - y0) * (budget - x0) / (x - x0)
            clipped.append((budget, float(yb)))
        else:
            clipped.append((budget, y))
        break
    if not clipped:
        return 0.0
    if clipped[0][0] > 0:
        clipped = [(0.0, clipped[0][1])] + clipped
    area = 0.0
    for (x0, y0), (x1, y1) in zip(clipped, clipped[1:]):
        area += 0.5 * (y0 + y1) * (x1 - x0)
    if clipped[-1][0] < budget:
        area += clipped[-1][1] * (budget - clipped[-1][0])
    return area / budget
