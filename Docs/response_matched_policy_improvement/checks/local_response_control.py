"""Post-hoc ablation. Only the response used to construct C is replaced.

Same P and old metric as RMPI at every block, same full-chain projection and
replay check on fresh data. H0 is formed in the same precision as the main
covariance code to avoid small numerical differences when K=1.
"""
import torch

from calibrated import action_response
from holdout import (SEEDS, Panel, DirectPanel, pretrain, pretrain8, reach, reach8)
from matched import match_covariance
from online_probe import trial
from rotation_control import replace_law
from visual_probe import ROOT, save


def local_only(w, theta, basis, law):
    directions, R, _ = basis
    n = len(w.base)
    local_R = action_response(w.local, theta, directions).reshape_as(R)
    Rd = R.double()
    H0 = Rd.T @ Rd / len(Rd) + .01 * torch.eye(Rd.shape[1], dtype=Rd.dtype)
    proxy = match_covariance(local_R, n, fixed_metric=H0)
    if w.local is w.full:
        # JVP recomputation can differ by a few ulps after renormalization.
        assert torch.allclose(proxy.root, law.root, atol=2e-6, rtol=1e-5)
        return law
    return replace_law(R, n, proxy.root, proxy.inverse)


def main():
    rows = []
    for seed in SEEDS:
        m, p = pretrain(seed)
        row = trial(seed, m, p, "replay_matched_rmpi", cap=True, horizon=2,
                    panel_type=Panel, reward=reach, response_control=local_only)
        rows.append({**row, "scene": "fm4_h2", "mode": "local_covariance"})
        print(seed, round(row["mean_curve"],4), round(row["end"],4))
    # A single K=1 block is enough to check equivalence.
    m, p = pretrain8(SEEDS[0])
    trial(SEEDS[0], m, p, "replay_matched_rmpi", cap=True, horizon=8, blocks=1,
          panel_type=DirectPanel, reward=reach8, response_control=local_only)
    save(rows, ROOT / "results" / "local_response_control.csv")


if __name__ == "__main__":
    main()
