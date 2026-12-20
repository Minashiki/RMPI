"""Common random numbers shared by every method at a given training seed."""
from __future__ import annotations

import numpy as np

EVAL_SEED0 = 10_000_000
MAX_DECISIONS = 25
HORIZON_CHUNK = 16
ACTION_DIM = 7
Z_DIM = 2


def eval_scene_seeds(n: int = 200) -> list[int]:
    return [EVAL_SEED0 + k for k in range(int(n))]


def _seed_sequence(train_seed: int, round_idx: int, env_idx: int, stream: int) -> np.random.SeedSequence:
    return np.random.SeedSequence([int(train_seed), int(round_idx), int(env_idx), int(stream)])


def train_scene_seed(train_seed: int, round_idx: int, env_idx: int) -> int:
    value = int(_seed_sequence(train_seed, round_idx, env_idx, 1).generate_state(1, dtype=np.uint32)[0])
    # Keep training scenes out of the fixed evaluation list.
    if EVAL_SEED0 <= value < EVAL_SEED0 + 10_000:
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
