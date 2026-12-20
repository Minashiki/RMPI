"""Post-hoc diagnostic only. Does not change the locked holdout results.

Each substitute has the same trace and same minimum eigenvalue constraint.
The rotation uses a separate RNG and preserves the matched spectrum on that
block, before the agents' later trajectories / replay batches diverge.
The fixed shared-noise control is deliberately strong on a mean-action task.
"""
import torch

from holdout import SEEDS, Panel, DirectPanel, pretrain, pretrain8, reach, reach8
from visual_probe import ROOT, D, save
from online_probe import trial
from matched import Law


def replace_law(R, batch, root, inv):
    gram = R.T @ R / len(R) + .01 * torch.eye(R.shape[1], dtype=R.dtype, device=R.device)
    activations = R.view(batch, -1, R.shape[-1])
    structure = (activations @ torch.linalg.inv(gram) @ activations.transpose(1, 2)).mean(0)
    ratio = (inv @ structure @ inv.T).trace() / structure.trace()
    return Law(root, inv, float(ratio))


def control(kind, seed, horizon, channels=D):
    dim = horizon * channels
    eye = torch.eye(dim)
    constant = torch.kron(torch.ones(horizon, horizon) / horizon, torch.eye(channels))
    floor = .25

    def apply(law, R, batch, block):
        if kind == "rotated":
            gen = torch.Generator().manual_seed(11000 + 100 * seed + block)
            q, upper = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=torch.float64))
            q = (q * torch.sign(torch.diagonal(upper))).to(R)
            root, inv = q @ law.root @ q.T, q @ law.inverse @ q.T
            assert torch.allclose(torch.linalg.eigvalsh(root),
                                  torch.linalg.eigvalsh(law.root), atol=1e-5)
        elif kind == "shared":
            top = floor + (1 - floor) * horizon
            root = top**.5 * constant + floor**.5 * (eye - constant)
            inv = top**-.5 * constant + floor**-.5 * (eye - constant)
        else:
            raise ValueError(kind)
        assert abs(float(root.square().sum()) - dim) < 1e-4
        assert torch.allclose(root @ inv, eye, atol=1e-5)
        return replace_law(R, batch, root, inv)
    return apply


def main():
    rows = []
    for scene, init, h, panel, reward in [
            ("fm4_h2", pretrain, 2, Panel, reach),
            ("one_h8", pretrain8, 8, DirectPanel, reach8)]:
        for seed in SEEDS:
            model, p = init(seed)
            for kind in ("rotated", "shared"):
                row = trial(seed, model, p, "replay_matched_rmpi", cap=True, horizon=h,
                            panel_type=panel, reward=reward, law_control=control(kind, seed, h))
                rows.append({**row, "scene": scene, "mode": kind})
                print(scene, seed, kind, round(row["mean_curve"], 4), round(row["end"], 4))
    save(rows, ROOT / "results" / "rotation_control.csv")


if __name__ == "__main__":
    main()
