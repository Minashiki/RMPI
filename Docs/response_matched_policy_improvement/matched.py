"""One exploration law per actor block. No dependence on new rollout rewards.

Given two full-sampler directional responses on an old replay batch, match
the covariance of added action noise to those parameter directions. All
dimensions below are active, continuously controlled, normalized commands.
"""

from dataclasses import dataclass
from typing import Optional
import torch
from torch import Tensor


@dataclass
class Law:
    root: Tensor  # symmetric square root of the normalized covariance
    inverse: Tensor  # inverse square root
    trace_ratio: float  # old-batch unweighted score energy / isotropic energy

    def inject(self, white: Tensor) -> Tensor:
        return (white.flatten(1) @ self.root).reshape_as(white)


def match_covariance(R: Tensor, batch: int, floor: float = 0.25,
                     ridge: float = 0.01, *, fixed_metric: Optional[Tensor] = None) -> Law:
    """R shape [B*D, r]. fixed_metric can hold H0 fixed for a control."""
    if not 0 < floor <= 1 or ridge <= 0:
        raise ValueError("expected 0 < floor <= 1 and a positive ridge")
    if R.ndim != 2 or batch < 1 or R.shape[0] == 0 or R.shape[0] % batch:
        raise ValueError("expected flattened response columns")
    if not torch.isfinite(R).all():
        raise ValueError("finite responses required")
    dim = R.shape[0] // batch
    r = R.shape[1]
    dtype = torch.float32 if R.device.type == "mps" else torch.float64
    eye = torch.eye(dim, device=R.device, dtype=R.dtype)
    if floor == 1 or r == 0 or dim == 1:
        return Law(eye, eye, 1.0)
    R0 = R.to(dtype)
    gram = R0.T @ R0 / R0.shape[0]
    H = gram + ridge * torch.eye(r, device=R.device, dtype=dtype)
    if fixed_metric is not None:
        if fixed_metric.shape != (r, r):
            raise ValueError("reference metric shape does not match the columns")
        H = fixed_metric.to(R0)
    L = torch.linalg.cholesky(H)
    whitened = torch.linalg.solve_triangular(L, R0.T, upper=False).T
    # Sum of the D x D action-space response matrices.
    V = whitened.reshape(batch, dim, r).transpose(0, 1).reshape(dim, -1)
    A = V @ V.T / batch
    lam, U = torch.linalg.eigh(A)
    lam = lam.clamp_min(0)
    if lam.sum() <= 1e-15:
        return Law(eye, eye, 1.0)
    # For m eigenvalues at the floor, remaining ones scale as sqrt(lam).
    s = lam.sqrt()
    m = torch.arange(dim, dtype=dtype, device=s.device)
    remaining = s.flip(0).cumsum(0).flip(0)
    scale = (dim - floor * m) / remaining.clamp_min(1e-25)
    idx = (scale * s >= floor).long().argmax()
    power = (scale[idx] * s).clamp_min(floor)
    root = (U * power.sqrt()) @ U.T
    inverse = (U * power.rsqrt()) @ U.T
    return Law(root.to(R.dtype), inverse.to(R.dtype), float((lam / power).sum() / lam.sum()))
