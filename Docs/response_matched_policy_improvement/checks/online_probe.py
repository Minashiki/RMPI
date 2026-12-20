"""Small online return-calibration ablation on the visual contextual bandit.

No evaluation reward, coordinate labels, or current-block innovations are
visible to the writer when it builds its directions. 'score' is a separate
full-chain REINFORCE comparator using the same observation and noise tape.
"""
import argparse
import time

import torch
from torch import nn
from torch.nn import functional as F

from visual_probe import (ROOT, WARM, BLOCKS, PER, EVAL, H, D, Panel, pretrain,
                          scenes, reach, save)
from rmpi import writer_basis, vjp
from calibrated import Tape, calibrate, loo_baseline
from matched import match_covariance


ARMS = ("frozen", "score", "one", "full", "random2", "full2", "rmpi")
SIGMA = 0.07


def trial(seed, m, initial, mode, *, per=PER, blocks=BLOCKS, sigma=SIGMA,
          horizon=H, panel_type=Panel, reward=reach, cap=False,
          law_control=None, response_control=None):
    begin = time.perf_counter()
    torch.manual_seed(4000 + seed)
    gen = torch.Generator().manual_seed(5000 + seed)
    n = WARM + per * blocks
    images, c = scenes(n + EVAL, gen)
    features = m.visual(images)
    noise = torch.randn(n + EVAL, horizon, D, generator=gen)
    eps = torch.randn(n, horizon, D, generator=gen)
    ref = m.sample(initial, features, torch.zeros_like(noise))
    actions = torch.empty(n, horizon, D)
    rewards = torch.empty(n)
    panels = nn.ModuleList([panel_type(), panel_type()])
    opt = torch.optim.Adam(panels.parameters(), lr=0.003)
    p = initial.clone()

    def evaluate():
        return float(reward(m.sample(p, features[n:], noise[n:]), c[n:]).mean())

    def collect(i, j, law=None):
        mean = m.sample(p, features[i:j], noise[i:j])
        perturb = eps[i:j] if law is None else law.inject(eps[i:j])
        a = mean + sigma * perturb
        actions[i:j] = a
        rewards[i:j] = reward(a, c[i:j])
        return mean

    collect(0, WARM)
    curve = [evaluate()]
    accepts = rejected = no_signal = turned = calls = 0
    cost = 0.
    motion = 0.
    ratio = 0.
    use_replay = mode.startswith("replay_")
    kind = mode.removeprefix("replay_")
    matched = kind.startswith("matched_")
    kind = kind.removeprefix("matched_")
    for t in range(blocks):
        end = WARM + t * per
        # The replay buffer stops strictly before the fresh rollout.
        for _ in range(32 if t == 0 else 6):
            loss = 0.
            for net in panels:
                idx = torch.randint(end, (32,), generator=gen)
                logits = net(features[idx], actions[idx], ref[idx])
                loss = loss + F.binary_cross_entropy_with_logits(logits, rewards[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        idx = torch.randperm(end, generator=gen)[:32]
        directions = []
        law = None
        metric = None
        if mode not in ("frozen", "score"):
            def scores(a):
                return torch.stack([net(features[idx], a, ref[idx]).sigmoid() for net in panels])
            fresh_noise = torch.randn(len(idx), horizon, D, generator=gen)
            w = m.batch(p, features[idx], fresh_noise, scores)
            basis = writer_basis(p, w, mode=kind)
            if basis is not None:
                directions = basis[0]
                if use_replay:
                    R = basis[1]
                    metric = R.T @ R / R.shape[0] + 0.01 * torch.eye(len(directions))
                if matched:
                    law = match_covariance(basis[1], len(idx))
                    if law_control is not None:
                        law = law_control(law, basis[1], len(idx), t)
                    if response_control is not None:
                        law = response_control(w, p, basis, law)
        ratio += 1.0 if law is None else law.trace_ratio
        # The proposal is now fixed. Generate this block only once.
        sl = slice(end, end + per)
        mu = collect(end, end + per, law)
        if mode != "frozen":
            adv = rewards[sl] - loo_baseline(rewards[sl])
            tape = Tape(lambda par: m.sample(par, features[sl], noise[sl]), mu,
                        eps[sl], adv, torch.ones(per), torch.arange(per))
            if mode == "score":
                # Gradient of the same Gaussian output likelihood, with all
                # sampler derivatives. Uses this block, not the two-probe basis.
                gradient = vjp(tape.full, p, eps[sl] * adv[:, None, None] / sigma)
                if gradient.norm() > 1e-10:
                    directions = [gradient / gradient.norm()]
            p, report = calibrate(p, directions, tape, sigma,
                                  inverse_root=None if law is None else law.inverse,
                                  replay_gram=metric,
                                  action_rms_cap=sigma*(0.24/(horizon*D))**0.5 if cap else None)
            accepts += int(report["scale"] > 0)
            no_signal += int(report["reason"] == "no signal")
            rejected += int(report["reason"] == "screen rejected")
            turned += int(report["first_derivative"] < 0)
            cost += report["kl"]
            motion += report["action_rms"]
            calls += report["calls"]
        curve.append(evaluate())
    return {"seed": seed, "mode": mode, "start": curve[0], "end": curve[-1],
            "mean_curve": sum(curve) / len(curve),
            "online_success": float(rewards.mean()), "warm_success": int(rewards[:WARM].sum()),
            "accepted": accepts, "screen_rejected": rejected, "no_signal": no_signal,
            "negative_first": turned, "attempts": blocks if mode != "frozen" else 0,
            "kl_per_block": cost/blocks, "screen_calls": calls,
            "score_energy_ratio": ratio / blocks,
            "mean_motion": motion / blocks,
            "seconds": round(time.perf_counter() - begin, 3),
            **{f"at_{WARM + i*per}": y for i, y in enumerate(curve)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--matched", action="store_true")
    args = parser.parse_args()
    rows = []
    arms = ("matched_one", "matched_random2", "matched_full", "matched_full2", "matched_rmpi") if args.matched else ARMS
    for seed in ((91,) if args.pilot else (7, 13, 23, 41, 53)):
        m, theta = pretrain(seed)
        for arm in arms:
            row = trial(seed, m, theta, arm)
            rows.append(row)
            print(seed, arm, *(round(row[k], 4) for k in
                  ("start", "end", "mean_curve", "online_success", "accepted", "negative_first")), flush=True)
    if not args.pilot:
        save(rows, ROOT / "results" / ("matched.csv" if args.matched else "calibrated.csv"))
