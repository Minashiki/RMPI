"""Minimal non-mutating interface for a fixed noise tape and action view.

step(weights, state, index) returns a new state, with the current action
tensor first. State is a tuple of tensors so solver history can also be
replayed. Observations, private random draws and time grid live in the
caller's step closure. No training checkpoint is provided.
"""
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor

from rmpi import Batch, critic_gradients

State = tuple[Tensor, ...]
Step = Callable[[Tensor, State, int], State]


@dataclass(frozen=True)
class ActionView:
    start: int
    count: int
    channels: tuple[int, ...]

    def __call__(self, x: Tensor) -> Tensor:
        if (x.ndim != 3 or self.start < 0 or self.count < 1
                or self.start+self.count > x.shape[1] or not self.channels
                or len(set(self.channels)) != len(self.channels)
                or min(self.channels) < 0 or max(self.channels) >= x.shape[2]):
            raise ValueError("invalid action time slice or channels")
        return x[:, self.start:self.start+self.count, list(self.channels)]


@dataclass(frozen=True)
class Sampler:
    initial: State
    steps: int
    step: Step
    select: Callable[[Tensor], Tensor]

    def __post_init__(self):
        if self.steps < 1 or not self.initial:
            raise ValueError("missing initial sample or transition")

    def _prefix(self, theta: Tensor) -> State:
        state = self.initial
        for index in range(self.steps-1):
            state = self.step(theta, state, index)
        return state

    def _last(self, theta: Tensor, state: State) -> Tensor:
        output = self.step(theta, state, self.steps-1)
        return self.select(output[0]).to(theta.dtype)

    def full(self, theta: Tensor) -> Tensor:
        return self._last(theta, self._prefix(theta))

    @torch.no_grad()
    def batch(self, theta: Tensor, critic: Callable[[Tensor], Tensor]) -> Batch:
        prefix = tuple(t.detach() for t in self._prefix(theta))
        local = lambda p: self._last(p, prefix)
        base = local(theta)
        return Batch(self.full, local, base, critic_gradients(base, critic))


def euler_sampler(initial_noise: Tensor, grid: Tensor,
                  velocity: Callable[[Tensor, Tensor, Tensor], Tensor],
                  select: Callable[[Tensor], Tensor]) -> Sampler:
    """grid contains exact native time boundaries, increasing or decreasing."""
    if grid.ndim != 1 or grid.numel() < 2 or not torch.isfinite(grid).all():
        raise ValueError("expected a finite time grid")
    dt = grid.diff()
    if not ((dt > 0).all() or (dt < 0).all()):
        raise ValueError("time grid must have one direction")

    def transition(p: Tensor, state: State, k: int) -> State:
        x = state[0]
        return (x + dt[k] * velocity(p, x, grid[k]),)

    return Sampler((initial_noise,), len(dt), transition, select)


def functional_parameters(module: torch.nn.Module, names: tuple[str, ...]):
    """Return master vector and stateless module call, for evaluation-mode models.

    The chosen parameters should be in a differentiable forward method. An
    inference-only wrapper decorated with no_grad cannot supply a local VJP.
    Leave module weights, buffers and evaluation settings unchanged.
    """
    if (not names or len(names) != len(set(names))
            or any(m.training for m in module.modules())):
        raise ValueError("use distinct trainable names and an eval-mode module")
    parameters = dict(module.named_parameters())
    selected = [parameters[k] for k in names]
    if not all(v.is_floating_point() for v in selected):
        raise ValueError("only floating point parameters are supported")
    dtype = torch.float64 if all(v.dtype == torch.float64 for v in selected) else torch.float32
    vector = torch.cat([v.detach().reshape(-1).to(dtype) for v in selected])
    sizes = [v.numel() for v in selected]

    def call(theta: Tensor, *args, **kwargs):
        chunks = theta.split(sizes)
        replacements = {name: chunk.reshape_as(value).to(value.dtype)
                        for name, chunk, value in zip(names, chunks, selected)}
        return torch.func.functional_call(module, replacements, args, kwargs)

    return vector, call
