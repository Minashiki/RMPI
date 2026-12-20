"""Small public interface for one response-matched update.

All model functions are pure maps of a flat trainable vector with fixed
conditioning and fixed internal random draws. Do not change the live model,
the feature extractor, or the action normalizer during an actor block.
No environment, trained actor or critic is bundled with this interface.
"""
from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor

from rmpi import Batch, writer_basis
from matched import Law, match_covariance
from calibrated import Tape, calibrate


@dataclass(frozen=True)
class Settings:
    sigma: float = .07
    floor: float = .25
    ridge: float = .01
    kl: float = .12
    parameter_rms: float = .01
    fd: float = 0.

    def __post_init__(self):
        if not all(math.isfinite(x) for x in vars(self).values()):
            raise ValueError("finite settings required")
        if not (0 < self.floor <= 1 and self.fd >= 0 and
                min(self.kl, self.parameter_rms, self.ridge, self.sigma) > 0):
            raise ValueError("invalid scale, lower bound or regularization")


@dataclass(frozen=True)
class Block:
    theta: Tensor
    directions: tuple[Tensor, ...]
    metric: Optional[Tensor]
    law: Law
    settings: Settings
    action_shape: tuple[int, ...]

    @torch.no_grad()
    def request(self, mean: Tensor, *, generator=None) -> tuple[Tensor, Tensor]:
        """Return pre-clipping command and its external innovation. Log both."""
        if (mean.shape[1:] != self.action_shape or mean.dtype != self.theta.dtype
                or mean.device != self.theta.device or not torch.isfinite(mean).all()):
            raise ValueError("invalid clean generator output")
        eps = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
        return mean + self.settings.sigma * self.law.inject(eps), eps

    @torch.no_grad()
    def finish(self, tape: Tape) -> tuple[Tensor, dict]:
        """Use once on the entire new rollout block; never refit on this tape."""
        if tape.base.shape[1:] != self.action_shape or len(tape.base) == 0:
            raise ValueError("shape of the executed prefix changed")
        if any(t.dtype != self.theta.dtype or t.device != self.theta.device
               for t in (tape.base, tape.eps, tape.weight, tape.advantage)):
            raise ValueError("match device and dtype of all real-valued data")
        if tape.episode.device != self.theta.device or tape.episode.dtype != torch.long:
            raise ValueError("use int64 episode IDs on the actor device")
        if not torch.allclose(tape.full(self.theta), tape.base, atol=2e-6, rtol=1e-5):
            raise ValueError("could not replay the clean actions; check observation and noise tapes")
        s = self.settings
        return calibrate(self.theta, list(self.directions), tape, s.sigma, kl=s.kl,
                         ridge=s.ridge, fd=s.fd, param_rms_cap=s.parameter_rms,
                         inverse_root=self.law.inverse, replay_gram=self.metric,
                         action_rms_cap=s.sigma * math.sqrt(2 * s.kl / self.law.root.shape[0]))


@torch.no_grad()
def prepare_block(theta: Tensor, old: Batch, settings: Settings = Settings()) -> Block:
    """Construct the fixed exploration law before collecting any fresh data."""
    if old.base.ndim < 2 or not old.base.numel() or not torch.isfinite(theta).all():
        raise ValueError("expected a nonempty batch and finite parameters")
    theta = theta.detach().clone()
    for f in (old.full, old.local):
        if not torch.allclose(f(theta), old.base, atol=2e-6, rtol=1e-5):
            raise ValueError("full and detached-prefix outputs must match at the old weights")
    basis = writer_basis(theta, old, fd=settings.fd)
    shape = tuple(old.base.shape[1:])
    if basis is None:
        eye = torch.eye(math.prod(shape), dtype=theta.dtype, device=theta.device)
        return Block(theta, (), None, Law(eye, eye, 1.), settings, shape)
    directions, R, _ = basis
    metric = R.T @ R / len(R) + settings.ridge * torch.eye(
        len(directions), dtype=R.dtype, device=R.device)
    law = match_covariance(R, len(old.base), settings.floor, settings.ridge)
    return Block(theta, tuple(directions), metric, law, settings, shape)


def returns_and_weights(block_rewards: Tensor, lengths: Tensor, episodes: Tensor,
                        gamma: float = .99) -> tuple[Tensor, Tensor]:
    """For ordered *complete* episodes, including finite-horizon terminations.

    Provide one row per decision in temporal order, with episode IDs in
    nondecreasing order. block_rewards[t] is already discounted WITHIN the
    executed chunk. lengths[t] is the actual elapsed primitive-step count.
    Artificially truncated trajectories need a bootstrap correction upstream.
    """
    if (block_rewards.ndim != 1 or block_rewards.numel() == 0 or
            lengths.shape != block_rewards.shape or episodes.shape != lengths.shape):
        raise ValueError("expected one reward, length and episode per decision")
    if (not 0 <= gamma <= 1 or not torch.isfinite(block_rewards).all() or
            not block_rewards.is_floating_point() or lengths.dtype != torch.long or
            episodes.dtype != torch.long or (lengths <= 0).any() or (episodes.diff() < 0).any()):
        raise ValueError("invalid input values, order or types")
    if any(t.device != block_rewards.device for t in (lengths, episodes)):
        raise ValueError("use a common device")
    ret = torch.empty_like(block_rewards)
    w = torch.empty_like(ret)
    for lo, hi in zip(*_episode_ranges(episodes)):
        elapsed = lengths[lo:hi].cumsum(0) - lengths[lo:hi]
        w[lo:hi] = gamma ** elapsed.to(ret.dtype)
        tail = 0.
        for i in reversed(range(lo, hi)):
            tail = block_rewards[i] + gamma ** lengths[i].to(ret.dtype) * tail
            ret[i] = tail
    return ret, w


def _episode_ranges(episodes: Tensor):
    starts = (episodes.diff().nonzero().flatten() + 1).tolist()
    return [0, *starts], [*starts, len(episodes)]
