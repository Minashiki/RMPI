"""On-policy return calibration of directions built by rmpi.writer_basis.

A decision can be a single action or the *executed prefix* of a chunk.
Everything is replayed with the same private generator randomness. eps is
a distinct, logged Gaussian draw applied after sampling, before clipping.
No trajectory graph is retained. Score estimates are valid before the
adaptive solve, conditional on directions chosen before data collection.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import Tensor

from rmpi import response, rms


@dataclass
class Tape:
    full: Callable[[Tensor], Tensor]   # original sampler, fixed observations/seeds
    base: Tensor    # [decisions, ...] normalized unclipped means before added noise
    eps: Tensor     # same shape; logged iid N(0,1) innovations
    advantage: Tensor    # [decisions], return-to-go minus an action-independent baseline
    weight: Tensor       # [decisions], gamma**(primitive time before decision)
    episode: Tensor      # [decisions], episode identifier


def loo_baseline(returns: Tensor) -> Tensor:
    """For iid, single-decision episodes only. Strict leave-one-out."""
    if returns.ndim != 1 or len(returns) < 2:
        raise ValueError("need at least two independent returns")
    return (returns.sum() - returns) / (len(returns) - 1)


def action_response(full, theta, directions, fd=0.0):
    cols = []
    for p in directions:
        norm = p.norm()
        if norm <= 0:
            raise ValueError("empty parameter direction")
        col = response(full, theta, p / norm, fd) * norm
        cols.append(col.flatten(1))
    return torch.stack(cols, -1)


def _solve(S: Tensor, tape: Tape, ridge: float, metric: Optional[Tensor] = None):
    """S[i] = executed response divided by exploration sigma, shape [N,D,r]."""
    w = tape.weight
    episodes, inv = torch.unique(tape.episode, sorted=True, return_inverse=True)
    scores = (S * tape.eps.flatten(1).unsqueeze(-1)).sum(1)
    indiv = scores * (tape.advantage * w)[:, None]
    per_episode = S.new_zeros(len(episodes), S.shape[-1])
    per_episode.index_add_(0, inv, indiv)
    gradient = per_episode.mean(0)
    gram = (S.transpose(1, 2) @ S * w[:, None, None]).sum(0) / w.sum()
    r = S.shape[-1]
    fisher = gram + torch.eye(r, device=S.device, dtype=S.dtype) * (
        ridge * (gram.trace() / r).clamp_min(1e-12))
    H = fisher if metric is None else metric
    inv_times_g = torch.linalg.solve(H, gradient)
    energy = (gradient @ inv_times_g).clamp_min(0)
    # A scale diagnostic, not a statistical bound, especially with LOO baselines.
    centered = per_episode - gradient
    n = len(episodes)
    variance = (torch.linalg.solve(H, centered.T).T * centered).sum() / (n * max(n-1, 1))
    return inv_times_g, energy, variance.clamp_min(0), gradient, n, fisher


@torch.no_grad()
def calibrate(theta: Tensor, directions: list[Tensor], tape: Tape, sigma: float,
              *, kl: float = 0.12, ridge: float = 0.01, fd: float = 0.0,
              param_rms_cap: float = 0.01, halvings: int = 3,
              min_ratio: float = 0.5, shrink: bool = True,
              inverse_root: Optional[Tensor] = None,
              replay_gram: Optional[Tensor] = None,
              action_rms_cap: Optional[float] = None,
              action_rms_aim: float = 1.0) -> tuple[Tensor, dict]:
    """Estimate the projected return derivative and screen the actual update.

    Keep theta and directions fixed throughout collection. Use the original
    pre-actuator (pre-clipping) means, not environment-clipped action values.
    This screen is adaptive and does not certify environment improvement.
    """
    if min(sigma, kl, ridge, param_rms_cap) <= 0 or halvings < 0:
        raise ValueError("positive sigma, KL, ridge and cap are required")
    if action_rms_cap is not None and action_rms_cap <= 0:
        raise ValueError("action RMS cap must be positive")
    if tape.base.shape != tape.eps.shape or tape.base.ndim < 2:
        raise ValueError("one eps vector per executed decision")
    if theta.dtype not in (torch.float32, torch.float64) or theta.dtype != tape.base.dtype:
        raise ValueError("use fp32 or fp64 actions and master parameters")
    if any(x.shape != (len(tape.base),) for x in (tape.weight, tape.episode, tape.advantage)):
        raise ValueError("inconsistent decision counts")
    if (tape.weight < 0).any() or not tape.weight.sum() > 0:
        raise ValueError("weights must be nonnegative with positive sum")
    report = dict(scale=0., kl=0., alpha=0., calls=0, predicted=0., measured=0., action_rms=0.,
                  snr_proxy=0., first_derivative=0., reason="no signal")
    if not directions or not tape.advantage.abs().any():
        return theta.detach(), report
    if not all(torch.isfinite(t).all() for t in
               (tape.base, tape.eps, tape.advantage, tape.weight, *directions)):
        report["reason"] = "nonfinite"
        return theta.detach(), report
    response_cols = action_response(tape.full, theta, directions, fd)
    S = response_cols / sigma
    if inverse_root is not None:
        S = inverse_root @ S
    if not torch.isfinite(S).all():
        report["reason"] = "nonfinite response"
        return theta.detach(), report
    sol, e, v, grad, n, fisher = _solve(S, tape, ridge, replay_gram)
    if not (torch.isfinite(sol).all() and e > 1e-18):
        return theta.detach(), report
    coef = sol * (2 * kl / (e + (v if shrink else 0))).sqrt()
    if replay_gram is not None:
        # Direction from the old response metric, length from the fresh
        # conditional KL. Do not estimate the replay metric on this tape.
        coef = coef * (e / (sol @ fisher @ sol).clamp_min(1e-24)).sqrt()
    delta = sum(c * p for c, p in zip(coef, directions))
    if not torch.isfinite(delta).all():
        report["reason"] = "nonfinite step"
        return theta.detach(), report
    initial = min(1., param_rms_cap / max(float(rms(delta)), 1e-20))
    if action_rms_cap is not None:
        linear_rms = float(rms(response_cols @ coef))
        initial = min(initial, action_rms_aim * action_rms_cap / max(linear_rms, 1e-20))
    report.update(snr_proxy=float(e / (v + 1e-12)), first_derivative=float(grad[0]),
                  reason="screen rejected")
    for j in range(halvings + 1):
        s = initial * 0.5**j
        candidate = theta + s * delta
        shift = (tape.full(candidate) - tape.base).flatten(1)
        mag = float(rms(shift))
        u = shift / sigma
        if inverse_root is not None:
            u = u @ inverse_root.T
        report["calls"] += 1
        cost = (tape.weight * u.square().sum(1)).sum() / (2 * tape.weight.sum())
        actual = ((u * tape.eps.flatten(1)).sum(1) * tape.weight * tape.advantage).sum() / n
        pred = s * (grad @ coef)
        if (torch.isfinite(cost) and torch.isfinite(actual) and pred > 0 and
                (action_rms_cap is None or mag <= action_rms_cap * (1 + 1e-6)) and
                cost <= kl * (1 + 1e-6) and actual >= min_ratio * pred):
            report.update(scale=s, kl=float(cost), alpha=float(s * coef[0]),
                          action_rms=mag,
                          predicted=float(pred), measured=float(actual), reason="accepted")
            return candidate.detach(), report
    return theta.detach(), report
