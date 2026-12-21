"""SFG helpers: function-space distance, projection, truncated sampling, losses."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from rmpi_square.fpo_policy import FPOSquareAdapter


class NonFiniteError(FloatingPointError):
    """Raised when an SFG loss, parameter, or projection distance is NaN or Inf."""

    def __init__(self, quantity: str, detail: str = ""):
        message = quantity if not detail else f"{quantity}: {detail}"
        super().__init__(message)
        self.quantity = quantity


def require_finite_float(value: float, quantity: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise NonFiniteError(quantity, f"got {number}")
    return number


def require_finite_tensor(value: Tensor, quantity: str) -> Tensor:
    if not torch.isfinite(value).all():
        raise NonFiniteError(quantity)
    return value


def assert_matmul_fp32() -> None:
    """SFG linear layers must stay in fp32. Do not change global precision flags."""
    if bool(torch.backends.cuda.matmul.allow_tf32):
        raise RuntimeError(
            "SFG requires torch.backends.cuda.matmul.allow_tf32 to be False; "
            "refusing to change the global precision flag"
        )


def clean_sample(adapter: FPOSquareAdapter, theta: Tensor, cond: Tensor) -> Tensor:
    xi = adapter.initial_noise(int(cond.shape[0]))
    return adapter.sample(theta.to(dtype=adapter.dtype), cond, xi)


def truncated_sample(adapter: FPOSquareAdapter, theta: Tensor, cond: Tensor) -> Tensor:
    """m=1 sampler: first K-1 Euler steps under no_grad, last step with grad."""
    xi = adapter.initial_noise(int(cond.shape[0]))
    sampler = adapter.make_sampler(cond, xi)
    with torch.no_grad():
        prefix = tuple(t.detach() for t in sampler._prefix(theta))
    return sampler._last(theta, prefix)


def function_distance_from_actions(actions_a: Tensor, actions_b: Tensor) -> Tensor:
    """d = sqrt(mean_rows ||a_b - a_a||_2^2) on flattened 112-D chunks."""
    delta = (actions_b - actions_a).reshape(actions_a.shape[0], -1)
    return delta.norm(dim=1).square().mean().sqrt()


def function_distance(
    adapter: FPOSquareAdapter,
    theta: Tensor,
    theta_prime: Tensor,
    probe_cond: Tensor,
    actions_theta: Tensor | None = None,
) -> tuple[float, Tensor]:
    with torch.no_grad():
        fa = actions_theta if actions_theta is not None else clean_sample(adapter, theta, probe_cond)
        fb = clean_sample(adapter, theta_prime, probe_cond)
        dist = function_distance_from_actions(fa, fb)
    return float(dist), fa.detach()


def _within_tol(dist: float, delta: float, rel: float = 0.05) -> bool:
    return abs(dist - delta) <= rel * delta


def project_proposal(
    adapter: FPOSquareAdapter,
    theta: Tensor,
    theta_tilde: Tensor,
    probe_cond: Tensor,
    delta: float = 0.01,
    actions_theta: Tensor | None = None,
) -> dict:
    """Commit theta_tilde toward theta with the approved line search."""
    require_finite_tensor(theta, "committed_params")
    require_finite_tensor(theta_tilde, "proposal_params")
    d_full, fa = function_distance(adapter, theta, theta_tilde, probe_cond, actions_theta)
    require_finite_float(d_full, "projection_distance")
    direction = (theta_tilde - theta).detach()
    if d_full <= delta:
        committed = theta_tilde.detach().clone()
        require_finite_tensor(committed, "committed_params")
        return {
            "theta": committed,
            "alpha": 1.0,
            "d": float(d_full),
            "d_committed": float(d_full),
            "projected": False,
            "path": "accept",
            "actions_theta": fa,
        }

    def dist_at(alpha: float) -> float:
        candidate = theta + float(alpha) * direction
        d, _ = function_distance(adapter, theta, candidate, probe_cond, fa)
        return require_finite_float(d, "projection_distance")

    alpha = 1.0
    dist = d_full
    path = "ratio"
    for _ in range(8):
        if _within_tol(dist, delta):
            break
        alpha = float(alpha * delta / max(dist, 1e-20))
        alpha = min(max(alpha, 1e-12), 1.0)
        dist = dist_at(alpha)
    if not _within_tol(dist, delta):
        path = "bisection"
        lo = math.log(1e-12)
        hi = 0.0
        best_feas_alpha = 0.0
        best_feas_dist = dist_at(1e-12)
        if best_feas_dist <= delta:
            best_feas_alpha = 1e-12
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            alpha_mid = math.exp(mid)
            dist_mid = dist_at(alpha_mid)
            if dist_mid <= delta:
                best_feas_alpha = alpha_mid
                best_feas_dist = dist_mid
            if dist_mid > delta:
                hi = mid
            else:
                lo = mid
            alpha = alpha_mid
            dist = dist_mid
            if _within_tol(dist, delta):
                break
        if not _within_tol(dist, delta):
            path = "fallback"
            # Largest alpha with d <= delta. Scan the feasible bracket from bisection.
            alpha = float(best_feas_alpha)
            dist = float(best_feas_dist)
            if dist > delta:
                # Even 1e-12 exceeds delta: keep theta and do not form theta + 0 * direction.
                committed = theta.detach().clone()
                require_finite_tensor(committed, "committed_params")
                return {
                    "theta": committed,
                    "alpha": 0.0,
                    "d": float(d_full),
                    "d_committed": 0.0,
                    "projected": True,
                    "path": path,
                    "actions_theta": fa,
                }
    if float(alpha) == 0.0:
        committed = theta.detach().clone()
        d_committed = 0.0
    else:
        committed = (theta + float(alpha) * direction).detach()
        d_committed, _ = function_distance(adapter, theta, committed, probe_cond, fa)
        require_finite_float(d_committed, "projection_distance")
    require_finite_tensor(committed, "committed_params")
    return {
        "theta": committed,
        "alpha": float(alpha),
        "d": float(d_full),
        "d_committed": float(d_committed),
        "projected": True,
        "path": path,
        "actions_theta": fa,
    }


def actor_loss(q: Tensor) -> tuple[Tensor, Tensor]:
    """L = -mean(q / sg(mean|q|)). Returns loss and |q| mean."""
    abs_mean = q.abs().mean()
    scale = abs_mean.detach().clamp_min(1e-12)
    loss = -(q / scale).mean()
    return loss, abs_mean.detach()


def sfg_td_target(
    block_reward: Tensor,
    length: Tensor,
    success: Tensor,
    q_next_min: Tensor,
    gamma: float,
) -> Tensor:
    discount = torch.pow(torch.full_like(block_reward, float(gamma)), length.to(block_reward.dtype))
    bootstrap = (~success).to(block_reward.dtype) * q_next_min
    return block_reward + discount * bootstrap


class PinnedRowGather:
    """Gather host rows into reused pinned buffers, then copy to the device.

    Feature tables stay in host memory. After a table reallocates or grows, the
    cached tensor view is rebuilt from the new array. Each (batch, dim) keeps
    its own pinned buffers so critic and actor gathers do not reallocate.
    """

    def __init__(self, device, n_buffers: int = 4):
        self.device = torch.device(device)
        self.n_buffers = int(n_buffers)
        self._slots: dict[str, tuple[tuple, np.ndarray, Tensor]] = {}
        self._pools: dict[tuple[int, int], dict] = {}
        self.alloc_count = 0

    def _view(self, host: np.ndarray, cache_key: str) -> Tensor:
        arr = np.asarray(host)
        if arr.ndim != 2:
            raise ValueError("feature table must be 2-D")
        if arr.dtype != np.float32 or not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr, dtype=np.float32)
        key = (int(arr.ctypes.data), int(arr.shape[0]), int(arr.shape[1]), tuple(arr.strides))
        cached = self._slots.get(cache_key)
        if cached is not None and cached[0] == key:
            return cached[2]
        tensor = torch.from_numpy(arr)
        self._slots[cache_key] = (key, arr, tensor)
        return tensor

    def _pool(self, batch: int, dim: int) -> dict:
        key = (int(batch), int(dim))
        pool = self._pools.get(key)
        if pool is not None:
            return pool
        pin = self.device.type == "cuda"
        pool = {
            "bufs": [
                torch.empty((key[0], key[1]), dtype=torch.float32, pin_memory=pin)
                for _ in range(self.n_buffers)
            ],
            "events": [None] * self.n_buffers,
            "cursor": 0,
        }
        self._pools[key] = pool
        self.alloc_count += 1
        return pool

    def buffer_ids(self, batch: int, dim: int) -> tuple[int, ...]:
        pool = self._pools[(int(batch), int(dim))]
        return tuple(id(buf) for buf in pool["bufs"])

    def gather(self, host: np.ndarray, rows: np.ndarray, cache_key: str = "table") -> Tensor:
        table = self._view(host, cache_key)
        index = torch.as_tensor(np.asarray(rows), dtype=torch.long).reshape(-1)
        batch = int(index.numel())
        dim = int(table.shape[1])
        if self.device.type != "cuda":
            return torch.index_select(table, 0, index).to(device=self.device, dtype=torch.float32)
        pool = self._pool(batch, dim)
        slot = pool["cursor"] % self.n_buffers
        pool["cursor"] += 1
        event = pool["events"][slot]
        if event is not None:
            event.synchronize()
        torch.index_select(table, 0, index, out=pool["bufs"][slot])
        gpu = pool["bufs"][slot].to(self.device, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        pool["events"][slot] = done
        return gpu


def probe_indices(n_replay: int, n_probe: int, seed: int) -> np.ndarray:
    if n_replay <= 0:
        raise RuntimeError("cannot build a probe set from an empty warmup replay")
    rng = np.random.default_rng(int(seed))
    take = min(int(n_probe), int(n_replay))
    return np.sort(rng.choice(n_replay, size=take, replace=False))
