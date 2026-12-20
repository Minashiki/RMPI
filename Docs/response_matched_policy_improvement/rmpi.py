"""Response-matched policy improvement. Research reference in PyTorch.

Inputs are pure functions of a flat vector of *trainable* parameters. The
caller owns observations, the frozen base, all noise draws, and the critic.
The response probes never change live weights. Use fp32/fp64 master weights.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import Tensor

Map = Callable[[Tensor], Tensor]


def dot(x: Tensor, y: Tensor) -> Tensor:
    return (x.flatten() * y.flatten()).mean()


def rms(x: Tensor) -> Tensor:
    return dot(x, x).sqrt()


@dataclass
class Batch:
    # Output is [batch, executed_steps, actual_action_dims] or [batch, dim].
    # local and full coincide at the expansion point, but their VJPs differ.
    full: Map
    local: Map
    base: Tensor
    gradients: Tensor  # [2, *base.shape], two panel gradients w.r.t. action

    def targets(self, radius: float) -> Tensor:
        return self.gradients * (radius / rms(self.gradients).clamp_min(1e-12))


def critic_gradients(actions: Tensor, critic: Map) -> Tensor:
    """critic(a) returns [2, batch]. Each sample must be independent."""
    with torch.enable_grad():
        a = actions.detach().requires_grad_(True)
        q = critic(a)
        if q.shape != (2, len(a)):
            raise ValueError("expected two panel scores per example")
        return torch.stack([
            torch.autograd.grad(q[j].sum(), a, retain_graph=(j == 0))[0]
            for j in range(2)
        ]).detach()


def vjp(mapping: Map, theta: Tensor, y: Tensor) -> Tensor:
    with torch.enable_grad():
        p = theta.detach().requires_grad_(True)
        out = mapping(p)
        return torch.autograd.grad(out, p, y.detach())[0].detach()


@torch.no_grad()
def response(mapping: Map, theta: Tensor, p: Tensor, fd: float = 0.0) -> Tensor:
    """Use forward AD or a centered difference. p has unit L2 norm."""
    if fd > 0:
        return (mapping(theta + fd * p) - mapping(theta - fd * p)) / (2 * fd)
    return torch.func.jvp(mapping, (theta,), (p,))[1].detach()


def margin(displacement: Tensor, targets: Tensor, rule: str = "sample") -> Tensor:
    """Samplewise lower gain, with two simpler ablations."""
    batch = targets.shape[1] if targets.ndim > 2 else 1
    gains = (displacement * targets).reshape(2, batch, -1).mean(-1)
    if rule == "sample":
        gain = gains.amin(0).mean()
    elif rule == "batch":
        gain = gains.mean(1).amin()
    elif rule == "mean":
        gain = gains.mean()
    else:
        raise ValueError(rule)
    return gain - 0.5 * dot(displacement, displacement)


def nearest_in_sum_of_segments(z: Tensor) -> Tensor:
    """Project 0 onto the mean of N line segments in 1D or 2D.

    z is [2,N,k], containing the two whitened endpoints for each example.
    Traversing sorted, oriented edges costs O(N log N), including ties and
    lower-dimensional polygons. No enumeration of the 2**N assignments.
    """
    if z.ndim != 3 or z.shape[0] != 2 or z.shape[1] == 0 or z.shape[2] not in (1, 2):
        raise ValueError("expected [2, nonempty batch, 1 or 2]")
    center = z.mean((0, 1))
    e = (z[0] - z[1]) / (2 * z.shape[1])
    if z.shape[2] == 1:
        return center.sign() * (center.abs() - e.abs().sum()).clamp_min(0)
    flip = (e[:, 1] < 0) | ((e[:, 1] == 0) & (e[:, 0] < 0))
    e = torch.where(flip[:, None], -e, e)
    e = e[torch.argsort(torch.atan2(e[:, 1], e[:, 0]))]
    start = center - e.sum(0)
    edges = 2 * torch.cat((e, -e))
    a = start + edges.cumsum(0) - edges
    denom = edges.square().sum(1).clamp_min(torch.finfo(z.dtype).tiny)
    t = (-(a * edges).sum(1) / denom).clamp(0, 1)
    pts = a + t[:, None] * edges
    y = pts[pts.square().sum(1).argmin()]
    # If 0 is inside, the closest *boundary* point need not be 0.
    # The minimum support along y is <= 0 precisely in this case.
    support = center @ y - (e @ y).abs().sum()
    return torch.where(support > 0, y, torch.zeros_like(y))


def reachable_solve(R: Tensor, targets: Tensor, ridge: float = 0.01) -> Tensor:
    """Worst panel per example, chosen *after* projecting onto the responses."""
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    n, k = R.shape
    batch = targets.shape[1] if targets.ndim > 2 else 1
    if targets.shape[0] != 2 or targets[0].numel() != n:
        raise ValueError("bad target shape")
    if R.dtype not in (torch.float32, torch.float64) or targets.dtype != R.dtype:
        raise ValueError("use fp32 or fp64 action scores and responses outside autocast")
    # Compute the small polygon in double precision on CPU/CUDA.
    dtype = torch.float32 if R.device.type == "mps" else torch.float64
    gram = (R.T @ R / n).to(dtype) + ridge * torch.eye(k, dtype=dtype, device=R.device)
    L = torch.linalg.cholesky(gram)
    b = (targets.reshape(2, batch, -1, 1) * R.reshape(batch, -1, k)).mean(2).to(dtype)
    z = torch.linalg.solve_triangular(L, b.reshape(-1, k).T, upper=False).T.reshape_as(b)
    y = nearest_in_sum_of_segments(z)
    return torch.linalg.solve_triangular(L.T, y[:, None], upper=True).flatten().to(R.dtype)


def two_panel_solve(R: Tensor, targets: Tensor, ridge: float = 0.01,
                    average_only: bool = False) -> tuple[Tensor, float]:
    """R has unit-RMS columns. Solve the concave max-min model in the span."""
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    n, k = R.shape
    if targets.shape[0] != 2 or targets[0].numel() != n:
        raise ValueError("target and response shapes differ")
    # This solve is at most 2x2; no sampler Jacobian or parameter Hessian.
    gram = R.T @ R / n + ridge * torch.eye(k, dtype=R.dtype, device=R.device)
    b = targets.reshape(2, n) @ R / n
    sol = torch.linalg.solve(gram, b.T).T
    diff, invdiff = b[0] - b[1], sol[0] - sol[1]
    den = diff @ invdiff
    if average_only or den.item() <= 1e-24:
        t = 0.5
    else:
        t = float((-(diff @ sol[1]) / den).clamp(0.0, 1.0))
    return t * sol[0] + (1.0 - t) * sol[1], t


@dataclass
class Plan:
    step: Tensor
    predicted: Tensor
    rank: int  # number of response columns retained, not numerical matrix rank
    rule: str
    first_cosine: float
    predicted_margin: float


def empty_plan(theta: Tensor, w: Batch) -> Plan:
    return Plan(torch.zeros_like(theta), torch.zeros_like(w.base), 0, "sample", 0.0, 0.0)


@torch.no_grad()
def writer_basis(theta: Tensor, w: Batch, radius: float = 0.01, *,
                 mode: str = "rmpi", fd: float = 0.0,
                 metric: Optional[Tensor] = None):
    """Construct parameter directions using past observations only.

    rmpi           local writer, response feedback, worst panel per sample
    batch          single adversarial panel mixture shared by the minibatch
    one            same solver, only one response
    mean           two directions but average instead of robust coefficients
    local          single truncated gradient, best positive scalar in mean model
    full           single full-chain gradient, same positive scalar optimization
    full2          matched two-direction solve using full-chain VJPs
    full_panels    two full-chain VJPs, one per panel, same robust solver
    mgda           minimum-norm combination of full parameter gradients
    random2        control using a deterministic unrelated second vector
    """
    if mode not in ("rmpi", "batch", "one", "mean", "local", "full", "full2",
                    "random2", "mgda", "full_panels"):
        raise ValueError(mode)
    if theta.ndim != 1 or theta.dtype not in (torch.float32, torch.float64):
        raise ValueError("supply a flat fp32/fp64 master vector")
    if radius <= 0 or fd < 0:
        raise ValueError("invalid action radius or finite difference scale")
    if w.gradients.shape != (2, *w.base.shape):
        raise ValueError("two gradients are required")
    if w.base.dtype != theta.dtype or w.gradients.dtype != theta.dtype:
        raise ValueError("cast actions and critic gradients to the master dtype")
    if not torch.isfinite(w.gradients).all() or not torch.isfinite(w.base).all():
        return None
    d = w.targets(radius)
    m = d.mean(0)
    if rms(m).item() < 1e-12:
        return None
    writer = w.full if mode in ("full", "full2", "mgda", "full_panels") else w.local
    nprobes = 1 if mode in ("one", "local", "full", "mgda") else 2
    v1 = m / rms(m)
    v = v1
    ps, rs = [], []
    for j in range(nprobes):
        if mode == "mgda":
            p0 = vjp(writer, theta, d[0])
            p1 = vjp(writer, theta, d[1])
            delta = p0 - p1
            mixture = (-(p1 @ delta) / delta.square().sum().clamp_min(1e-24)).clamp(0, 1)
            p = p1 + mixture * delta
        elif mode == "full_panels":
            p = vjp(writer, theta, d[j])
        else:
            p = vjp(writer, theta, v)
        if metric is not None:
            p = metric * p
        if not torch.isfinite(p).all() or p.norm().item() <= 1e-12:
            break
        p = p / p.norm()
        r = response(w.full, theta, p, fd)
        scale = rms(r)
        if not torch.isfinite(r).all() or scale.item() < 1e-10:
            break
        r = r / scale
        ps.append(p / scale)
        rs.append(r.flatten())
        if j == 0:
            cos = float(dot(r, v1))
            if nprobes > 1 and mode != "full_panels":
                if mode == "random2":
                    gen = torch.Generator(device=r.device).manual_seed(1729)
                    r = torch.randn(r.shape, dtype=r.dtype, device=r.device, generator=gen)
                v = r - v1 * dot(r, v1)
                # Collinearity leaves no response residual. If the panels
                # disagree, one orthogonal disagreement direction is useful.
                if rms(v).item() < 1e-5:
                    e = d[0] - d[1]
                    v = (e - v1 * dot(e, v1)) / radius
                if rms(v).item() < 1e-5:
                    break
                v = v / rms(v)
    if not ps:
        return None
    return ps, torch.stack(rs, dim=1), cos


@torch.no_grad()
def plan(theta: Tensor, w: Batch, radius: float = 0.01, *,
         mode: str = "rmpi", ridge: float = 0.01, fd: float = 0.0,
         metric: Optional[Tensor] = None) -> Plan:
    """Critic-only diagnostic. See calibrated.py for the online algorithm."""
    basis = writer_basis(theta, w, radius, mode=mode, fd=fd, metric=metric)
    if basis is None:
        return empty_plan(theta, w)
    ps, R, cos = basis
    d = w.targets(radius)
    m = d.mean(0)
    rule = "mean" if mode in ("mean", "local", "full") else (
        "batch" if mode in ("batch", "mgda") else "sample")
    if rule == "sample":
        coefs = reachable_solve(R, d, ridge)
    else:
        coefs, _ = two_panel_solve(R, d, ridge, rule == "mean")
    if mode in ("local", "full", "mgda"):
        coefs = coefs.clamp_min(0.0)
    step = sum(p * c for p, c in zip(ps, coefs))
    pred = (R @ coefs).reshape_as(m)
    return Plan(step, pred, len(ps), rule, cos, float(margin(pred, d, rule)))


@torch.no_grad()
def choose(theta: Tensor, proposal: Plan, w: Batch, held: Batch,
           radius: float = 0.01, halvings: int = 2,
           max_rms_factor: float = 1.25, param_rms_cap: float = 0.01) -> tuple[Tensor, dict]:
    """Re-evaluate actual nonlinear endpoint displacements on both batches.

    The held batch is a per-update screen, not an unbiased final test set.
    It should use separate episodes and independently drawn noise.
    """
    info = {"scale": 0.0, "train_margin": 0.0, "held_margin": 0.0,
            "train_rms": 0.0, "held_rms": 0.0, "calls": 0}
    if param_rms_cap <= 0 or radius <= 0 or max_rms_factor <= 0 or halvings < 0:
        raise ValueError("invalid screen parameters")
    if (proposal.rank == 0 or proposal.predicted_margin <= 1e-10 * radius**2
            or not torch.isfinite(proposal.step).all()):
        return theta.detach(), info
    targets = [b.targets(radius) for b in (w, held)]
    initial = min(1.0, param_rms_cap / max(float(rms(proposal.step)), 1e-20))
    for k in range(halvings + 1):
        scale = initial * 0.5 ** k
        candidate = theta + scale * proposal.step
        if not torch.isfinite(candidate).all():
            continue
        values = []
        for batch, d in zip((w, held), targets):
            u = batch.full(candidate) - batch.base
            info["calls"] += 1
            mag = float(rms(u))
            gain = float(margin(u, d, proposal.rule))
            if not (mag <= max_rms_factor * radius and gain > 0.0):
                break
            values.append((mag, gain))
        if len(values) == 2:
            info.update(scale=scale, train_rms=values[0][0],
                        train_margin=values[0][1], held_rms=values[1][0],
                        held_margin=values[1][1])
            return candidate.detach(), info
    return theta.detach(), info
