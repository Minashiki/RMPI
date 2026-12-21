"""Common random numbers shared by every method at a given training seed."""
from __future__ import annotations

import numpy as np

EVAL_SEED0 = 10_000_000
FILL_SEED0 = 20_000_000
DEV_EVAL_SEED0 = 30_000_000
MAX_DECISIONS = 25
HORIZON_CHUNK = 16
ACTION_DIM = 7
Z_DIM = 2


def eval_scene_seeds(n: int = 200, eval_set: str = "formal") -> list[int]:
    if eval_set not in {"dev", "formal"}:
        raise ValueError(f"unknown eval_set {eval_set}")
    base = DEV_EVAL_SEED0 if eval_set == "dev" else EVAL_SEED0
    return [base + k for k in range(int(n))]


def _seed_sequence(train_seed: int, round_idx: int, env_idx: int, stream: int) -> np.random.SeedSequence:
    return np.random.SeedSequence([int(train_seed), int(round_idx), int(env_idx), int(stream)])


def _in_reserved_seed_range(value: int) -> bool:
    reserved = (
        (EVAL_SEED0, EVAL_SEED0 + 10_000),
        (FILL_SEED0, FILL_SEED0 + 10_000),
        (DEV_EVAL_SEED0, DEV_EVAL_SEED0 + 10_000),
    )
    return any(lo <= int(value) < hi for lo, hi in reserved)


def train_scene_seed(train_seed: int, round_idx: int, env_idx: int) -> int:
    value = int(_seed_sequence(train_seed, round_idx, env_idx, 1).generate_state(1, dtype=np.uint32)[0])
    # Keep training scenes out of the formal eval, fill, and development eval lists.
    if _in_reserved_seed_range(value):
        value = int(value + 1_000_000)
    return value


def eps_bank(train_seed: int, round_idx: int, env_idx: int) -> np.ndarray:
    rng = np.random.default_rng(_seed_sequence(train_seed, round_idx, env_idx, 2))
    return rng.standard_normal((MAX_DECISIONS, HORIZON_CHUNK, ACTION_DIM), dtype=np.float32)


def z_bank(train_seed: int, round_idx: int, env_idx: int) -> np.ndarray:
    rng = np.random.default_rng(_seed_sequence(train_seed, round_idx, env_idx, 3))
    return rng.standard_normal((Z_DIM,), dtype=np.float32)


def torch_generator(train_seed: int, stream: int = 17):
    import torch

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(train_seed) * 1_000_003 + int(stream))
    return gen
