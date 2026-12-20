"""Small CPU diagnostic, not a manipulation benchmark.

A one-decision contextual bandit. Only the environment knows the center of a
noisy 8x8 light spot. A flow policy learns from imperfect demonstrations.
Online reward is binary. A separate, labelled oracle section examines the
local transfer problem with an analytic action-space improvement direction.
"""
import argparse
import csv
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from rmpi import Batch, choose, critic_gradients, plan, rms

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]
MODES = ("local", "full", "one", "random2", "mean", "batch",
         "mgda", "full_panels", "full2", "rmpi")
K, H, D, WIDTH = 4, 2, 2, 32
RADIUS = 0.025  # all methods use the same action RMS normalization
WARM, BLOCKS, PER = 64, 24, 8
EVAL = 384


def scenes(n, gen):
    center = torch.rand(n, 2, generator=gen) * 1.3 - 0.65
    grid = torch.linspace(-1, 1, 8)
    xy = torch.stack(torch.meshgrid(grid, grid, indexing="ij"), -1)
    image = torch.exp(-(xy - center[:, None, None]).square().sum(-1) / 0.075)
    return image + 0.025 * torch.randn(image.shape, generator=gen), center


def demonstrations(center, gen):
    # One fixed calibration error in the demonstrations, shared by all runs.
    bias = torch.stack((0.123 + 0.12 * center[:, 1], -0.068 + 0.08 * center[:, 0]), -1)
    target = center + bias
    a = torch.stack((0.65 * target, target), dim=1)
    return a + torch.randn(a.shape, generator=gen) * 0.07


def reach(action, center):
    # Both coordinates of both commands contribute to the reached position.
    end = 0.4 * action[:, 0] + 0.74 * action[:, 1]
    return ((end - center).norm(dim=-1) < 0.16).float()


class SmallFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(nn.Flatten(), nn.Linear(64, 48), nn.SiLU(),
                                    nn.Linear(48, 12), nn.Tanh())
        self.body = nn.Sequential(nn.Linear(12 + H * D + 1, WIDTH), nn.SiLU(),
                                  nn.Linear(WIDTH, WIDTH), nn.SiLU())
        self.head = nn.Linear(WIDTH, H * D)

    def features(self, e, x, time_cond):
        inp = torch.cat([e, x.flatten(1), time_cond], 1)
        return self.body(inp)

    def transition(self, p, e, x, k):
        feat = self.features(e, x, x.new_full((len(x), 1), k / K))
        v = F.linear(feat, p[:-H * D].view(H * D, WIDTH), p[-H * D:])
        return x + v.reshape_as(x) / K

    def sample(self, p, e, noise):
        x = noise
        for k in range(K):
            x = self.transition(p, e, x, k)
        return x

    def batch(self, theta, e, noise, scores):
        # No random draw inside full/local. Prefix inputs frozen per update.
        with torch.no_grad():
            x = noise
            for k in range(K - 1):
                x = self.transition(theta, e, x, k)
            a = self.transition(theta, e, x, K - 1)
        return Batch(lambda p: self.sample(p, e, noise),
                     lambda p: self.transition(p, e, x, K - 1), a,
                     critic_gradients(a, scores))


def pretrain(seed):
    torch.manual_seed(seed)
    m = SmallFlow()
    gen = torch.Generator().manual_seed(2000 + seed)
    images, c = scenes(512, gen)
    demo = demonstrations(c, gen)
    optimizer = torch.optim.Adam(m.parameters(), lr=0.003)
    for _ in range(420):
        idx = torch.randint(len(c), (64,), generator=gen)
        noise = torch.randn(64, H, D, generator=gen)
        t = torch.rand(64, 1, 1, generator=gen)
        x = (1 - t) * noise + t * demo[idx]
        v = m.head(m.features(m.visual(images[idx]), x, t.flatten(1))).view_as(x)
        loss = F.mse_loss(v, demo[idx] - noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    m.eval().requires_grad_(False)
    p = torch.cat((m.head.weight.flatten(), m.head.bias.flatten())).detach()
    return m, p


def measure_transfer(seed, m, p, count=6):
    # Known quadratic target used ONLY here. Its optimizer can see the oracle.
    gen = torch.Generator().manual_seed(3000 + seed)
    for repeat in range(count):
        views = []
        for n in (24, 32, 96):
            image, c = scenes(n, gen)
            e = m.visual(image)
            z = torch.randn(n, H, D, generator=gen)
            target = torch.stack((0.65 * c, c), 1)

            def scores(a, y=target):
                q = -0.5 * (a - y).flatten(1).square().sum(-1)
                return torch.stack((q, q))
            views.append(m.batch(p, e, z, scores))
        w, held, test = views
        for mode in ("local", "full", "one", "random2", "full2", "rmpi"):
            prop = plan(p, w, RADIUS, mode=mode)
            nxt, log = choose(p, prop, w, held, RADIUS)
            row = {"seed": seed, "repeat": repeat, "mode": mode, "scale": log["scale"]}
            for name, view in zip(("fit", "screen", "fresh"), views):
                d = view.targets(RADIUS)[0]
                u = view.full(nxt) - view.base
                row[name] = float(1 - rms(u - d).square() / rms(d).square())
                row[name + "_rms"] = float(rms(u))
            yield row


class Panel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(12 + 2 * H * D, 48), nn.SiLU(),
                                 nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, e, a, ref):
        # ref comes from the frozen pretrained policy at a fixed zero seed.
        x = torch.cat((e, a.flatten(1), (a - ref).flatten(1)), dim=1)
        return self.net(x).flatten()


def online(seed, m, start, mode):
    # All randomness is paired except that each agent generates its own data.
    begin = time.perf_counter()
    torch.manual_seed(4000 + seed)
    gen = torch.Generator().manual_seed(5000 + seed)
    n = WARM + BLOCKS * PER
    images, c = scenes(n + EVAL, gen)
    features = m.visual(images)
    noise = torch.randn(n + EVAL, H, D, generator=gen)
    jitter = torch.randn(n, H, D, generator=gen) * 0.07
    ref = m.sample(start, features, torch.zeros_like(noise))
    actions = torch.empty(n, H, D)
    rewards = torch.empty(n)
    panels = nn.ModuleList([Panel(), Panel()])
    opt = torch.optim.Adam(panels.parameters(), lr=0.003)

    @torch.no_grad()
    def collect(i, j):
        a = m.sample(p, features[i:j], noise[i:j]) + jitter[i:j]
        actions[i:j] = a
        rewards[i:j] = reach(a, c[i:j])

    @torch.no_grad()
    def evaluate():
        return float(reach(m.sample(p, features[n:], noise[n:]), c[n:]).mean())

    p = start.clone()
    collect(0, WARM)
    curve = [evaluate()]
    accepts = calls = attempts = 0
    for t in range(BLOCKS):
        end = WARM + t * PER
        # Every episode contains one decision, so the correct TD target is r.
        for _ in range(32 if t == 0 else 6):
            loss = 0.
            for net in panels:
                idx = torch.randint(end, (32,), generator=gen)
                logits = net(features[idx], actions[idx], ref[idx])
                loss = loss + F.binary_cross_entropy_with_logits(logits, rewards[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

        for _ in range(2):
            ids = torch.randperm(end, generator=gen)[:48]
            views = []
            for idx in ids.chunk(2):
                e, r = features[idx], ref[idx]

                def scores(a):
                    return torch.stack([net(e, a, r).sigmoid() for net in panels])
                z = torch.randn(len(idx), H, D, generator=gen)
                views.append(m.batch(p, e, z, scores))
            if mode != "frozen":
                prop = plan(p, views[0], RADIUS, mode=mode)
                p, log = choose(p, prop, views[0], views[1], RADIUS)
                calls += log["calls"]
                accepts += int(log["scale"] > 0)
                attempts += 1
        collect(end, end + PER)
        curve.append(evaluate())
    elapsed = time.perf_counter() - begin
    return {"seed": seed, "mode": mode, "start": curve[0], "end": curve[-1],
            "mean_curve": sum(curve) / len(curve),
            "online_success": float(rewards.mean()), "warm_success": int(rewards[:WARM].sum()),
            "accepted": accepts, "attempts": attempts, "screen_calls": calls,
            "seconds": round(elapsed, 3), **{f"at_{WARM + PER*i}": y for i, y in enumerate(curve)}}


def save(rows, path):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true", help="one seed with no files")
    opts = parser.parse_args()
    oracle, learned = [], []
    for seed in ((91,) if opts.pilot else (7, 13, 23, 41, 53)):
        m, theta = pretrain(seed)
        oracle.extend(measure_transfer(seed, m, theta))
        for mode in ("frozen", *MODES):
            row = online(seed, m, theta, mode)
            learned.append(row)
            print(seed, mode, *(round(row[k], 4) for k in
                  ("start", "end", "mean_curve", "online_success", "accepted", "seconds")), flush=True)
    if not opts.pilot:
        save(oracle, ROOT / "results" / "transfer.csv")
        save(learned, ROOT / "results" / "visual_bandit.csv")


if __name__ == "__main__":
    main()
