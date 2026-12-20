"""Locked seed check. Protocol in holdout_protocol.md. CPU, synthetic only."""
from pathlib import Path
from collections import defaultdict
import statistics

import torch
from torch import nn
from torch.nn import functional as F

from visual_probe import (ROOT, D, SmallFlow, Panel, scenes, pretrain, reach, save)
from online_probe import trial
from rmpi import Batch, critic_gradients

SEEDS = (101, 131, 151, 181, 211)
ARMS = ("frozen", "score", "replay_rmpi", "replay_matched_one",
        "replay_matched_random2", "replay_matched_full2", "replay_matched_rmpi",
        "replay_matched_rmpi_no_cap")


class Direct(nn.Module):
    """Toy, single forward pass, 8 x 2 stochastic action block."""
    def __init__(self):
        super().__init__()
        self.visual = SmallFlow().visual
        self.body = nn.Sequential(nn.Linear(12 + 16, 32), nn.SiLU(),
                                  nn.Linear(32, 32), nn.SiLU())
        self.head = nn.Linear(32, 16)

    def sample(self, p, e, noise):
        feat = self.body(torch.cat((e, noise.flatten(1)), dim=1))
        return F.linear(feat, p[:-16].view(16, 32), p[-16:]).reshape(-1, 8, D)

    def batch(self, theta, e, noise, scores):
        def full(p):
            return self.sample(p, e, noise)
        a = full(theta)
        return Batch(full, full, a, critic_gradients(a, scores))


class DirectPanel(Panel):
    def __init__(self):
        nn.Module.__init__(self)
        self.net = nn.Sequential(nn.Linear(12 + 32, 48), nn.SiLU(),
                                 nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1))


def reach8(action, center):
    return ((action.mean(dim=1) / 0.825 - center).norm(dim=-1) < 0.16).float()


def pretrain8(seed):
    torch.manual_seed(seed)
    m = Direct()
    gen = torch.Generator().manual_seed(2000 + seed)
    images, c = scenes(512, gen)
    bias = torch.stack((0.123 + 0.12 * c[:, 1], -0.068 + 0.08 * c[:, 0]), -1)
    z = torch.randn(len(c), 8, 2, generator=gen)
    demo = torch.linspace(0.65, 1.0, 8)[None, :, None] * (c + bias)[:, None] + 0.07 * z
    opt = torch.optim.Adam(m.parameters(), lr=0.003)
    for _ in range(420):
        ix = torch.randint(len(c), (64,), generator=gen)
        hidden = m.body(torch.cat((m.visual(images[ix]), z[ix].flatten(1)), 1))
        loss = F.mse_loss(m.head(hidden).reshape(-1, 8, 2), demo[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval().requires_grad_(False)
    return m, torch.cat((m.head.weight.flatten(), m.head.bias.flatten())).detach()


def main():
    rows = []
    for scene, initialize, kwargs in [
        ("fm4_h2", pretrain, {"horizon": 2, "panel_type": Panel, "reward": reach}),
        ("one_h8", pretrain8, {"horizon": 8, "panel_type": DirectPanel, "reward": reach8}),
    ]:
        for seed in SEEDS:
            model, p = initialize(seed)
            for name in ARMS:
                mode = name.removesuffix("_no_cap")
                row = trial(seed, model, p, mode, cap=not name.endswith("_no_cap"), **kwargs)
                rows.append({**row, "mode": name, "scene": scene})
        for arm in ARMS:
            group = [r for r in rows if r["scene"] == scene and r["mode"] == arm]
            print(scene, arm, *(round(statistics.mean(r[k] for r in group), 5)
                  for k in ("start", "end", "mean_curve", "online_success",
                            "mean_motion", "accepted", "score_energy_ratio")), flush=True)
    save(rows, ROOT / "results" / "holdout.csv")


if __name__ == "__main__":
    main()
