"""Shared helpers for actor updates."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Callable

import numpy as np
import torch
from torch import Tensor

from calibrated import Tape, action_response
from matched import Law
from policy_update import Settings
from rmpi import Batch, critic_gradients, response

from rmpi_square.critics import CriticBundle
from rmpi_square.data import Decision, decisions_to_torch_obs
from rmpi_square.fpo_policy import FPOSquareAdapter
from rmpi_square.rollout import unnormalize_chunk


REPLAY_MISMATCH_MARK = "could not replay the clean actions"


def action_rms_aim_from_cfg(cfg: dict) -> float:
    return float(cfg.get("action_rms_aim", 1.0))


@contextmanager
def calibrate_with_action_rms_aim(aim: float):
    """Inject action_rms_aim into Block.finish without editing policy_update.py.

    ``Block.finish`` calls ``policy_update.calibrate`` and cannot pass the new
    keyword. Methods 4, 5 and 7 still go through ``Block.finish``.
    """
    import policy_update

    orig = policy_update.calibrate

    def wrapped(*args, **kwargs):
        kwargs.setdefault("action_rms_aim", float(aim))
        return orig(*args, **kwargs)

    policy_update.calibrate = wrapped
    try:
        yield
    finally:
        policy_update.calibrate = orig


def finish_block(block, tape, cfg: dict):
    aim = action_rms_aim_from_cfg(cfg)
    if aim == 1.0:
        return block.finish(tape)
    with calibrate_with_action_rms_aim(aim):
        return block.finish(tape)


def settings_from_cfg(cfg: dict) -> Settings:
    return Settings(
        sigma=float(cfg["sigma"]),
        floor=float(cfg["floor"]),
        ridge=float(cfg["ridge"]),
        kl=float(cfg["kl"]),
        parameter_rms=float(cfg["parameter_rms"]),
        fd=float(cfg.get("fd", 0.0)),
    )


def isotropic_law(dim: int, device, dtype) -> Law:
    eye = torch.eye(dim, device=device, dtype=dtype)
    return Law(eye, eye, 1.0)


def shared_time_law(horizon: int, channels: int, floor: float, device, dtype) -> Law:
    dim = horizon * channels
    eye = torch.eye(dim, dtype=torch.float64)
    constant = torch.kron(torch.ones(horizon, horizon, dtype=torch.float64) / horizon, torch.eye(channels, dtype=torch.float64))
    top = floor + (1.0 - floor) * horizon
    root = top**0.5 * constant + floor**0.5 * (eye - constant)
    inv = top**-0.5 * constant + floor**-0.5 * (eye - constant)
    return Law(root.to(device=device, dtype=dtype), inv.to(device=device, dtype=dtype), 1.0)


def replace_law_trace(law: Law, R: Tensor | None, batch: int, ridge: float) -> Law:
    if R is None or R.numel() == 0:
        return law
    gram = R.T @ R / len(R) + ridge * torch.eye(R.shape[1], dtype=R.dtype, device=R.device)
    activations = R.view(batch, -1, R.shape[-1])
    structure = (activations @ torch.linalg.inv(gram) @ activations.transpose(1, 2)).mean(0)
    ratio = (law.inverse @ structure @ law.inverse.T).trace() / structure.trace().clamp_min(1e-12)
    return Law(law.root, law.inverse, float(ratio))


def make_full_map(
    adapter: FPOSquareAdapter,
    decisions: list[Decision],
    which: str = "obs",
) -> Callable[[Tensor], Tensor]:
    groups: dict[int, list[int]] = {}
    for i, dec in enumerate(decisions):
        groups.setdefault(int(dec.replay_group), []).append(i)
    order = sorted(groups)
    cached_cond: dict[int, Tensor] = {}
    cached_xi: dict[int, Tensor] = {}
    use_cached_feat = which == "obs" and all(dec.feat is not None for dec in decisions)

    def mapping(theta: Tensor) -> Tensor:
        outs = [None] * len(decisions)
        for gid in order:
            idxs = groups[gid]
            if gid not in cached_cond:
                if use_cached_feat:
                    feat = np.stack([np.asarray(decisions[i].feat, dtype=np.float32) for i in idxs], 0)
                    cached_cond[gid] = torch.from_numpy(feat).to(device=adapter.device, dtype=adapter.dtype)
                else:
                    obs = decisions_to_torch_obs([decisions[i] for i in idxs], which=which)
                    obs = {k: v.to(adapter.device) for k, v in obs.items()}
                    cached_cond[gid] = adapter.encode(obs)
                cached_xi[gid] = adapter.initial_noise(len(idxs))
            sample = adapter.sample(theta.to(dtype=adapter.dtype), cached_cond[gid], cached_xi[gid])
            for local, i in enumerate(idxs):
                outs[i] = sample[local]
        return torch.stack(outs, 0)

    return mapping


def make_local_and_full(
    adapter: FPOSquareAdapter, decisions: list[Decision], theta: Tensor
) -> tuple[Callable, Callable, Tensor, Tensor]:
    if all(dec.feat is not None for dec in decisions):
        feat = np.stack([np.asarray(d.feat, dtype=np.float32) for d in decisions], 0)
        cond = torch.from_numpy(feat).to(device=adapter.device, dtype=adapter.dtype)
    else:
        obs = decisions_to_torch_obs(decisions, "obs")
        obs = {k: v.to(adapter.device) for k, v in obs.items()}
        cond = adapter.encode(obs)
    xi = adapter.initial_noise(len(decisions))
    sampler = adapter.make_sampler(cond, xi)
    with torch.no_grad():
        prefix = tuple(t.detach() for t in sampler._prefix(theta))
        base = sampler.full(theta)

    def full(p: Tensor) -> Tensor:
        return sampler.full(p)

    def local(p: Tensor) -> Tensor:
        return sampler._last(p, prefix)

    return full, local, base, cond


def build_old_batch(
    adapter: FPOSquareAdapter,
    critics: CriticBundle,
    decisions: list[Decision],
    theta: Tensor,
) -> tuple[Batch, Tensor, Callable, Callable]:
    full, local, base, cond = make_local_and_full(adapter, decisions, theta)

    def scores(actions: Tensor) -> Tensor:
        return critics.q_scores(cond.to(dtype=actions.dtype), actions)

    batch = Batch(full, local, base, critic_gradients(base, scores))
    return batch, cond, full, local


def direction_diagnostics(full, local, theta: Tensor, directions: tuple[Tensor, ...]) -> list[dict]:
    rows = []
    for p in directions:
        n = p.norm().clamp_min(1e-12)
        unit = p / n
        j = response(full, theta, unit) * n
        j_last = response(local, theta, unit) * n
        jn = float(j.norm())
        ln = float(j_last.norm())
        cosine = float((j_last.flatten() * j.flatten()).sum() / max(jn * ln, 1e-12))
        rows.append({"j_last_over_j": ln / max(jn, 1e-12), "cosine": cosine})
    return rows


def values_for_decisions(critics: CriticBundle, decisions: list[Decision], horizon: int = 400) -> np.ndarray:
    rows = [d.critic_feat if getattr(d, "critic_feat", None) is not None else d.feat for d in decisions]
    feat = torch.from_numpy(np.stack(rows, 0)).to(critics.device)
    frac = torch.tensor([d.elapsed / float(horizon) for d in decisions], device=critics.device, dtype=feat.dtype)
    return critics.value(feat, frac).detach().cpu().numpy()


def make_tape(
    adapter: FPOSquareAdapter,
    decisions: list[Decision],
    advantages: np.ndarray,
    weights: np.ndarray,
    device,
    dtype,
) -> Tape:
    full = make_full_map(adapter, decisions, "obs")
    base = torch.from_numpy(np.stack([d.base for d in decisions], 0)).to(device=device, dtype=dtype)
    eps = torch.from_numpy(np.stack([d.eps for d in decisions], 0)).to(device=device, dtype=dtype)
    adv = torch.from_numpy(np.asarray(advantages, dtype=np.float32)).to(device=device, dtype=dtype)
    weight = torch.from_numpy(np.asarray(weights, dtype=np.float32)).to(device=device, dtype=dtype)
    episode = torch.tensor([d.episode for d in decisions], device=device, dtype=torch.long)
    return Tape(full, base, eps, adv, weight, episode)


def replay_max_abs(tape: Tape, theta: Tensor) -> float:
    with torch.no_grad():
        replayed = tape.full(theta)
        return float((replayed - tape.base).abs().max())


def action_diagnostics(
    decisions: list[Decision],
    sigma: float,
    clean_env_actions: list[np.ndarray] | None = None,
) -> dict:
    del sigma
    osc = 0
    grip = 0
    steps = 0
    per_channel = np.zeros(6, dtype=np.float64)
    for i, dec in enumerate(decisions):
        executed = dec.env_actions
        clean = dec.clean_env_actions if clean_env_actions is None else clean_env_actions[i]
        if executed is None:
            continue
        for k in range(executed.shape[0]):
            steps += 1
            overflow = np.abs(executed[k, :6]) > 1.0
            per_channel += overflow.astype(np.float64)
            if np.any(overflow):
                osc += 1
            if clean is not None and np.sign(executed[k, 6]) != np.sign(clean[k, 6]) and clean[k, 6] != 0:
                grip += 1
    denom = float(steps) if steps else 1.0
    return {
        "osc_overflow_rate": (osc / steps) if steps else 0.0,
        "osc_overflow_rate_per_channel": (per_channel / denom).tolist() if steps else [0.0] * 6,
        "gripper_sign_flip_rate": (grip / steps) if steps else 0.0,
        "executed_steps": steps,
    }


def whitened_response_energy_share(
    full,
    theta: Tensor,
    directions,
    sigma: float,
    inverse_root: Tensor | None,
    fd: float,
    n_action_steps: int = 16,
    action_dim: int = 7,
) -> list[float] | None:
    if not directions:
        return None
    with torch.no_grad():
        cols = action_response(full, theta, list(directions), fd)
        S = cols / float(sigma)
        if inverse_root is not None:
            S = inverse_root @ S
        energy = S.reshape(S.shape[0], n_action_steps, action_dim, S.shape[-1]).square().sum(dim=(0, 1, 3))
        total = float(energy.sum().clamp_min(1e-12))
        return [float(x) / total for x in energy.detach().cpu().tolist()]


def next_clean_actions_for_replay(
    adapter: FPOSquareAdapter,
    theta: Tensor,
    replay,
    batch_size: int = 1024,
) -> np.ndarray:
    next_feats = replay.next_features()
    if batch_size < 1024:
        raise ValueError("u' sampling batch size must be at least 1024")
    chunks = []
    with torch.no_grad():
        for start in range(0, len(next_feats), batch_size):
            cond = torch.from_numpy(np.ascontiguousarray(next_feats[start : start + batch_size])).to(
                device=adapter.device, dtype=adapter.dtype
            )
            xi = adapter.initial_noise(int(cond.shape[0]))
            chunks.append(adapter.sample(theta.to(dtype=adapter.dtype), cond, xi).detach().cpu().numpy())
    return np.concatenate(chunks, 0)


def rms_np(x: Tensor) -> float:
    return float(x.pow(2).mean().sqrt())
