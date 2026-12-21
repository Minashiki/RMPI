#!/usr/bin/env python
"""Aim-coefficient tests for calibrate and the default bitwise match."""
from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
FPO = REPO / "third_party" / "fpo-control" / "manipulation_experiments"
DOCS = REPO / "Docs" / "response_matched_policy_improvement"
sys.path[:0] = [str(REPO), str(FPO), str(DOCS)]

from calibrated import Tape, calibrate  # noqa: E402
from matched import Law  # noqa: E402
from policy_update import Block, Settings  # noqa: E402
from rmpi import rms  # noqa: E402
from rmpi_square.methods.common import finish_block  # noqa: E402
from rmpi_square.methods.es_lowdim import ESLowDim  # noqa: E402


def _snapshot_problem():
    torch.manual_seed(0)
    dtype = torch.float64
    p = 8
    n = 6
    theta = torch.linspace(-0.2, 0.3, p, dtype=dtype)
    W = torch.randn(n, 4, p, dtype=dtype)
    b = torch.randn(n, 4, dtype=dtype)

    def full(th):
        return (torch.einsum("ndp,p->nd", W, th) + b).reshape(n, 2, 2)

    base = full(theta).detach()
    eps = torch.randn_like(base)
    adv = torch.tensor([0.5, -0.2, 0.3, 0.1, -0.4, 0.6], dtype=dtype)
    weight = torch.ones(n, dtype=dtype)
    episode = torch.arange(n, dtype=torch.long)
    tape = Tape(full, base, eps, adv, weight, episode)
    direction = torch.randn(p, dtype=dtype)
    direction = direction / direction.norm()
    return theta, direction, tape


def _overshoot_problem(c: float = 0.1):
    dtype = torch.float64
    p = 6
    n = 8
    theta = torch.zeros(p, dtype=dtype)
    torch.manual_seed(2)
    W = torch.randn(n, 5, p, dtype=dtype)
    eps = torch.randn(n, 1, 5, dtype=dtype)
    adv = torch.linspace(0.2, 0.9, n, dtype=dtype)
    weight = torch.ones(n, dtype=dtype)
    episode = torch.arange(n)
    direction = torch.arange(1, p + 1, dtype=dtype)
    direction = direction / direction.norm()

    def full(th):
        lin = torch.einsum("ndp,p->nd", W, th)
        extra = c * th.norm() * lin
        return (lin + extra).reshape(n, 1, 5)

    base = full(theta).detach()
    tape = Tape(full, base, eps, adv, weight, episode)
    linear_base = torch.einsum("ndp,p->nd", W, theta).reshape(n, 1, 5).detach()
    _, linear = calibrate(
        theta,
        [direction],
        Tape(
            lambda th: torch.einsum("ndp,p->nd", W, th).reshape(n, 1, 5),
            linear_base,
            eps,
            adv,
            weight,
            episode,
        ),
        0.07,
        kl=0.12,
        param_rms_cap=10.0,
        action_rms_cap=None,
    )
    cap = float(linear["action_rms"])
    return theta, direction, tape, cap, full


class TestAimCoefficient(unittest.TestCase):
    def test_default_matches_prechange_bitwise(self):
        theta, direction, tape = _snapshot_problem()
        new_theta, report = calibrate(
            theta,
            [direction],
            tape,
            0.07,
            kl=0.12,
            ridge=0.01,
            param_rms_cap=0.01,
            action_rms_cap=0.01,
        )
        digest = hashlib.sha256(new_theta.detach().cpu().numpy().tobytes()).hexdigest()
        self.assertEqual(digest, "e44afb1f3ad9c0defa7fd2d23866cec30561f75d5e116ce5f12fb22448d03dd4")
        self.assertEqual(report["reason"], "accepted")
        self.assertEqual(report["calls"], 1)
        explicit, report_explicit = calibrate(
            theta,
            [direction],
            tape,
            0.07,
            kl=0.12,
            ridge=0.01,
            param_rms_cap=0.01,
            action_rms_cap=0.01,
            action_rms_aim=1.0,
        )
        self.assertTrue(torch.equal(new_theta, explicit))
        self.assertEqual(report, report_explicit)

    def test_aim_rejects_then_accepts(self):
        theta, direction, tape, cap, full = _overshoot_problem(0.1)
        _, rejected = calibrate(
            theta,
            [direction],
            tape,
            0.07,
            kl=0.12,
            param_rms_cap=10.0,
            action_rms_cap=cap,
            halvings=0,
            action_rms_aim=1.0,
        )
        self.assertEqual(rejected["reason"], "screen rejected")
        self.assertEqual(rejected["calls"], 1)

        accepted_theta, accepted = calibrate(
            theta,
            [direction],
            tape,
            0.07,
            kl=0.12,
            param_rms_cap=10.0,
            action_rms_cap=cap,
            halvings=0,
            action_rms_aim=0.99,
        )
        self.assertEqual(accepted["reason"], "accepted")
        self.assertEqual(accepted["calls"], 1)
        mag = float(rms((full(accepted_theta) - tape.base).flatten(1)))
        self.assertLessEqual(mag, cap)
        self.assertLessEqual(accepted["action_rms"], cap)

    def test_finish_block_aim_accepts_once(self):
        dtype = torch.float64
        p = 6
        n = 8
        dim = 5
        theta = torch.zeros(p, dtype=dtype)
        torch.manual_seed(2)
        W = torch.randn(n, dim, p, dtype=dtype)
        eps = torch.randn(n, 1, dim, dtype=dtype)
        adv = torch.linspace(0.2, 0.9, n, dtype=dtype)
        weight = torch.ones(n, dtype=dtype)
        episode = torch.arange(n)
        direction = torch.arange(1, p + 1, dtype=dtype)
        direction = direction / direction.norm()
        settings = Settings(parameter_rms=10.0)
        cap = float(settings.sigma) * (2.0 * float(settings.kl) / dim) ** 0.5

        def linear_map(th):
            return torch.einsum("ndp,p->nd", W, th).reshape(n, 1, dim)

        linear_base = linear_map(theta).detach()
        _, linear = calibrate(
            theta,
            [direction],
            Tape(linear_map, linear_base, eps, adv, weight, episode),
            0.07,
            kl=0.12,
            param_rms_cap=10.0,
            action_rms_cap=None,
        )
        scale = cap / max(float(linear["action_rms"]), 1e-20)
        W = W * scale
        # Recompute after scaling so the linear step sits on the cap.
        def linear_map_scaled(th):
            return torch.einsum("ndp,p->nd", W, th).reshape(n, 1, dim)

        _, linear_scaled = calibrate(
            theta,
            [direction],
            Tape(linear_map_scaled, linear_map_scaled(theta).detach(), eps, adv, weight, episode),
            0.07,
            kl=0.12,
            param_rms_cap=10.0,
            action_rms_cap=None,
        )
        W = W * (cap / max(float(linear_scaled["action_rms"]), 1e-20))

        def full(th):
            lin = torch.einsum("ndp,p->nd", W, th)
            extra = 0.1 * th.norm() * lin
            return (lin + extra).reshape(n, 1, dim)

        base = full(theta).detach()
        tape = Tape(full, base, eps, adv, weight, episode)
        # Amplify the exploration law so the KL step sits above Block.finish's action cap.
        amp = 2.0
        root = amp * torch.eye(dim, dtype=dtype)
        inv = (1.0 / amp) * torch.eye(dim, dtype=dtype)
        block = Block(theta, (direction,), None, Law(root, inv, 1.0), settings, (1, dim))
        _, rejected = finish_block(block, tape, {"action_rms_aim": 1.0})
        self.assertFalse(rejected["reason"] == "accepted" and rejected["calls"] == 1)
        accepted_theta, accepted = finish_block(block, tape, {"action_rms_aim": 0.99})
        self.assertEqual(accepted["reason"], "accepted")
        self.assertEqual(accepted["calls"], 1)
        mag = float(rms((full(accepted_theta) - tape.base).flatten(1)))
        finish_cap = float(settings.sigma) * (2.0 * float(settings.kl) / dim) ** 0.5
        self.assertLessEqual(mag, finish_cap * (1.0 + 1e-6))

    def test_es_lowdim_aim_accepts_once(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        from rmpi_square.critics import CriticBundle
        from rmpi_square.data import Decision, EpisodeTape
        from rmpi_square.fpo_policy import load_adapter
        import numpy as np
        import rmpi_square.methods.es_lowdim as es_mod

        adapter = load_adapter(device="cuda", n_action_steps=16, zero_sampling=True, source="ema_safetensors")
        critics = CriticBundle(8, action_dim=112, hidden=16, device="cuda", seed=0)
        dtype = adapter.dtype
        p = int(adapter.theta0.numel())
        n = 4
        dim = 112
        theta = torch.zeros(p, device=adapter.device, dtype=dtype)
        torch.manual_seed(3)
        W = torch.randn(n, dim, p, device=adapter.device, dtype=dtype)
        direction = torch.linspace(0.2, 1.0, p, device=adapter.device, dtype=dtype)
        direction = direction / direction.norm()
        cfg = {
            "seed": 0,
            "sigma": 0.07,
            "floor": 0.25,
            "ridge": 0.01,
            "kl": 0.12,
            "parameter_rms": 10.0,
            "halvings": 0,
            "fd": 0.0,
            "gamma": 0.995,
            "horizon_steps": 400,
            "n_episodes": n,
            "n_old": 32,
            "action_rms_cap": 1.0,
            "action_rms_aim": 1.0,
        }
        method = ESLowDim(cfg, adapter, critics, "cuda")
        method.theta = theta
        method.skip_update = False
        method.directions = (direction,)
        method.U = direction.reshape(-1, 1)
        method.sigma_es = 0.05
        method.last_info = {"trace_ratio": 1.0}

        def make_linear(_adapter, decisions, which="obs"):
            def linear(th):
                return torch.einsum("ndp,p->nd", W, th.to(dtype=dtype)).reshape(n, 16, 7)

            return linear

        def make_full(_adapter, decisions, which="obs"):
            def full(th):
                lin = torch.einsum("ndp,p->nd", W, th.to(dtype=dtype))
                extra = 0.1 * th.to(dtype=dtype).norm() * lin
                return (lin + extra).reshape(n, 16, 7)

            return full

        orig = es_mod.make_full_map
        try:
            dummy_obs = {
                "observation.state": np.zeros(9, np.float32),
                "observation.images.agentview": np.zeros((3, 84, 84), np.uint8),
            }
            es_mod.make_full_map = make_linear
            with torch.no_grad():
                linear_base = make_linear(adapter, [], "obs")(theta).detach()
            decisions = []
            for i in range(n):
                dec = Decision(
                    episode=i,
                    decision=0,
                    elapsed=0,
                    obs=dummy_obs,
                    next_obs=dummy_obs,
                    base=linear_base[i].cpu().numpy().astype(np.float32),
                    eps=np.zeros((16, 7), np.float32),
                    request=np.zeros((16, 7), np.float32),
                    length=16,
                    rewards=np.zeros(16, np.float32),
                    success=False,
                    timeout=True,
                    replay_group=i,
                    feat=np.zeros(8, np.float32),
                    env_actions=np.zeros((16, 7), np.float32),
                    clean_env_actions=np.zeros((16, 7), np.float32),
                    z=np.array([0.4 + 0.2 * i, -0.3 + 0.1 * i], np.float32),
                )
                dec.rewards[-1] = float(i + 1)
                decisions.append(dec)
            episodes = [
                EpisodeTape(episode=i, scene_seed=i, decisions=[decisions[i]], success=False, length=16, ret=float(i + 1))
                for i in range(n)
            ]
            method.cfg["action_rms_cap"] = 1e9
            method.cfg["action_rms_aim"] = 1.0
            method.theta = theta.clone()
            _, linear_run = method.end_round(episodes)
            cap = float(linear_run["action_rms"])
            self.assertGreater(cap, 0.0)

            es_mod.make_full_map = make_full
            with torch.no_grad():
                base = make_full(adapter, [], "obs")(theta).detach()
            for i, dec in enumerate(decisions):
                dec.base = base[i].cpu().numpy().astype(np.float32)
            method.cfg["action_rms_cap"] = cap
            method.cfg["halvings"] = 0
            method.theta = theta.clone()
            method.cfg["action_rms_aim"] = 1.0
            _, rejected = method.end_round(episodes)
            method.theta = theta.clone()
            method.cfg["action_rms_aim"] = 0.99
            _, accepted = method.end_round(episodes)
        finally:
            es_mod.make_full_map = orig
        self.assertEqual(rejected["reason"], "screen rejected")
        self.assertEqual(rejected["calls"], 1)
        self.assertEqual(accepted["reason"], "accepted")
        self.assertEqual(accepted["calls"], 1)
        self.assertLessEqual(float(accepted["action_rms"]), cap * (1.0 + 1e-6))


if __name__ == "__main__":
    unittest.main(verbosity=2)
