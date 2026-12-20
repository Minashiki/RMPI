"""Research diagnostic for Section 9 of IMPROVEMENT.md, not an actor rule.

The four groups must be sampled independently with *isotropic* exploration,
at the same old context and private generator draw. Freeze the projector
before seeing the four groups. No in-sample threshold selection.
"""
import math
import torch


@torch.no_grad()
def crossover_moment(unit_basis, white, rewards, floor=.25):
    """Return unbiased moments in the centered linear-probit model only.

    unit_basis: [D,r] orthonormal basis of reachable action directions
    white: [4,N,D] independent N(0,I) innovations; rewards: [4,N] in {0,1}
    A positive expected 'gap' predicts a higher improvement probability
    for matched projection than for unrestricted isotropic action scores.
    Finite-sample moments can be negative, or greater than one.
    """
    if unit_basis.ndim != 2 or white.ndim != 3 or not 0 < floor <= 1:
        raise ValueError("invalid basis, samples, or spectral floor")
    d, r = unit_basis.shape
    if not (0 < r < d and white.shape[0] == 4 and white.shape[1] >= 1
            and white.shape[2] == d and rewards.shape == white.shape[:2]):
        raise ValueError("expected [D,r] basis, [4,N,D] noise, [4,N] labels")
    U = unit_basis.double()
    if not torch.allclose(U.T @ U, torch.eye(r, device=U.device, dtype=U.dtype),
                          atol=1e-6, rtol=1e-5):
        raise ValueError("supply orthonormal columns")
    if not torch.isfinite(white).all() or not ((rewards == 0) | (rewards == 1)).all():
        raise ValueError("expected finite innovations and binary outcomes")
    # The sigma in sqrt(2*pi)*sigma*grad cancels the Gaussian score's 1/sigma.
    g = math.sqrt(2*math.pi) * ((rewards.double()-.5)[...,None] * white.double()).mean(1)
    a = (d - (d-r)*floor)/r
    rows = []
    # Average all six ordered partitions of the four groups into two pairs.
    for i in range(4):
        for j in range(i+1, 4):
            k,l = [idx for idx in range(4) if idx not in (i,j)]
            u = (g[i] @ U) @ (g[j] @ U)
            v = g[i] @ g[j] - u
            q = g[k] @ g[l]
            gap = a*u - q*(1 + (a-1)*u + (floor-1)*v)
            rows.append(torch.stack([u,v,q,gap]))
    values = torch.stack(rows).mean(0)
    return dict(zip(("inside","outside","total","gap"),values.tolist()))
