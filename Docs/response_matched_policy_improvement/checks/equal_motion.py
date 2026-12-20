"""Post-hoc one-update direction diagnostic. No training on the test set.

Fix the same parameters, past data, response basis and metric. Use four
exploration laws with common white innovations. Compare projected and
full-chain score directions after rescaling to the same actual response RMS
on old observations. This deliberately bypasses the KL, shrink and weight
caps to isolate direction quality. It is not an alternative score for RMPI.
"""
import torch
from torch import nn
from torch.nn import functional as F

from visual_probe import ROOT, WARM, PER, EVAL, D, scenes, save
from holdout import SEEDS, pretrain, pretrain8, reach, reach8, Panel, DirectPanel
from online_probe import SIGMA
from matched import Law, match_covariance
from rotation_control import control
from rmpi import writer_basis, rms, vjp, response
from calibrated import action_response, loo_baseline

REPEATS = 16


def compare(seed, m, theta, h, panel_type, reward, *, es_only=False):
    torch.manual_seed(4000 + seed)
    gen = torch.Generator().manual_seed(18000 + seed)
    n = WARM + PER * REPEATS
    im, centers = scenes(n + EVAL, gen)
    features = m.visual(im)
    z = torch.randn(n + EVAL, h, D, generator=gen)
    white = torch.randn(n, h, D, generator=gen)
    mean = m.sample(theta, features, z)
    ref = m.sample(theta, features[:WARM], torch.zeros_like(z[:WARM]))
    warm_action = mean[:WARM] + SIGMA * white[:WARM]
    warm_y = reward(warm_action, centers[:WARM])
    panels = nn.ModuleList([panel_type(), panel_type()])
    opt = torch.optim.Adam(panels.parameters(), lr=.003)
    for _ in range(32):
        loss = 0.
        for net in panels:
            ix = torch.randint(WARM, (32,), generator=gen)
            logits = net(features[ix], warm_action[ix], ref[ix])
            loss = loss + F.binary_cross_entropy_with_logits(logits, warm_y[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
    idx = torch.randperm(WARM, generator=gen)[:32]
    old = m.batch(theta, features[idx], torch.randn(32, h, D, generator=gen),
                  lambda a: torch.stack([net(features[idx], a, ref[idx]).sigmoid()
                                         for net in panels]))
    P, R, _ = writer_basis(theta, old)
    H0 = R.T @ R / len(R) + .01 * torch.eye(len(P))
    matched = match_covariance(R, len(idx))
    eye = torch.eye(h*D)
    iso = Law(eye, eye, 1.)
    radius = SIGMA * (.24/(h*D))**.5
    before = reward(mean[n:], centers[n:]).mean()

    def normalized(p):
        if p.norm() <= 1e-12:
            return theta
        p = p / p.norm()
        scale = radius / float(rms(response(old.full, theta, p)))
        for _ in range(6):
            dist = float(rms(old.full(theta + p * scale) - old.base))
            if dist <= 1e-10:
                return theta
            if abs(dist/radius-1.) < 1e-5:
                break
            scale *= min(1e7, radius / dist)
        return theta + p * scale

    for t in range(REPEATS):
        sl = slice(WARM + t*PER, WARM + (t+1)*PER)
        local_full = lambda p: m.sample(p, features[sl], z[sl])
        if es_only:
            yield es_trial(seed, t, m, theta, features[sl], z[sl], white[sl],
                           centers[sl], P, R, H0, mean[sl], reward, normalized,
                           old, before, features[n:], z[n:], centers[n:], mean[n:], radius)
            continue
        responses = action_response(local_full, theta, P)
        for kind, law in [
                ("matched", matched), ("iso", iso),
                ("shared", control("shared", seed, h)(matched, R, len(idx), t)),
                ("rotated", control("rotated", seed, h)(matched, R, len(idx), t))]:
            y = reward(mean[sl] + SIGMA * law.inject(white[sl]), centers[sl])
            adv = y - loo_baseline(y)
            score = white[sl].flatten(1) @ law.inverse / SIGMA
            adj = score * adv[:, None] / PER
            g = (responses.transpose(1, 2) @ adj[..., None]).sum(0).flatten()
            step = torch.stack(P, 1) @ torch.linalg.solve(H0, g)
            for update in ["projected", "full"]:
                p = step if update == "projected" else vjp(local_full, theta, adj.reshape_as(white[sl]))
                after = normalized(p)
                move = float(rms(old.full(after) - old.base))
                assert (move == 0. and float(adv.abs().sum()) == 0.) or abs(move/radius - 1.) < .001
                new = m.sample(after, features[n:], z[n:])
                shift = float(rms(new - mean[n:]))
                success = float(reward(new, centers[n:]).mean())
                yield dict(seed=seed, repeat=t, law=kind, update=update, old_rms=move,
                           eval_rms=shift, target_rms=radius, clean_start=float(before),
                           clean_end=success, gain=success-float(before),
                           success_count=int(y.sum()), changed=int(move>0))


def es_trial(seed, t, model, theta, inputs, latent, white, centers, P, R, H0, clean, reward,
             normalized, old, before, eval_inputs, eval_z, eval_centers, eval_mean, radius):
    # Isotropic Gaussian ES in the same r-dimensional whitened coordinates.
    # Set sigma_ES by the *old linearized* mean action energy, not fresh rewards.
    chol = torch.linalg.cholesky(H0)
    U = torch.linalg.solve_triangular(chol, torch.stack(P), upper=False).T
    ref = torch.linalg.solve_triangular(chol, R.T, upper=False).T
    sigma_es = SIGMA / (ref.square().sum() / len(R)).sqrt()
    z = white.flatten(1)[:, :len(P)]
    candidates = theta + sigma_es * (z @ U.T)
    # One policy call per independent episode, each with its own perturbed head.
    action = torch.cat([model.sample(p, inputs[i:i+1], latent[i:i+1])
                        for i,p in enumerate(candidates)])
    y = reward(action, centers)
    adv = y - loo_baseline(y)
    after = normalized(U @ (z.T @ adv / (len(y)*sigma_es)))
    moved = float(rms(old.full(after)-old.base))
    assert moved == 0. or abs(moved/radius-1.) < .001
    new = model.sample(after, eval_inputs, eval_z)
    value = float(reward(new, eval_centers).mean())
    return dict(seed=seed, repeat=t, law="whitened_es", update="projected",
                old_rms=moved, eval_rms=float(rms(new-eval_mean)), target_rms=radius,
                clean_start=float(before), clean_end=value, gain=value-float(before),
                success_count=int(y.sum()), changed=int(moved>0),
                exploration_mse=float((action-clean).square().mean()))


def main(es_only=False):
    rows = []
    for scene, init, h, panel, reward in [
            ("fm4_h2", pretrain, 2, Panel, reach),
            ("one_h8", pretrain8, 8, DirectPanel, reach8)]:
        for seed in SEEDS:
            model, p = init(seed)
            data = list(compare(seed, model, p, h, panel, reward, es_only=es_only))
            rows.extend({**row, "scene": scene} for row in data)
            print(scene, seed, len(data))
    save(rows, ROOT / "results" / ("es_control.csv" if es_only else "equal_motion.csv"))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--es-only", action="store_true")
    main(parser.parse_args().es_only)
