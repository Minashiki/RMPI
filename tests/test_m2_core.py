#!/usr/bin/env python
"""M2 unit tests that do not all need a live simulator."""
from __future__ import annotations

import hashlib
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
FPO = REPO / "third_party" / "fpo-control" / "manipulation_experiments"
DOCS = REPO / "Docs" / "response_matched_policy_improvement"
sys.path[:0] = [str(REPO), str(FPO), str(DOCS)]

from calibrated import Tape, calibrate  # noqa: E402
from policy_update import Block, Settings  # noqa: E402
from rmpi import vjp  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from rmpi_square.crn import eps_bank, train_scene_seed, z_bank  # noqa: E402
from rmpi_square.critics import CriticBundle  # noqa: E402
from rmpi_square.data import (  # noqa: E402
    Decision,
    ReplayBuffer,
    compute_returns_weights,
    discounted_chunk_reward,
    td_targets,
)
from rmpi_square.eval import trapezoid_auc  # noqa: E402
from rmpi_square.fpo_policy import DEFAULT_CKPT, DEFAULT_EMA_CKPT, load_square_policy  # noqa: E402
from rmpi_square.methods.common import REPLAY_MISMATCH_MARK, shared_time_law  # noqa: E402
from rmpi_square.methods.fullchain_pg import fullchain_gradient  # noqa: E402
from rmpi_square.methods.rmpi_family import ReplayMismatchLimit, RMPIFamily  # noqa: E402


def _dummy_obs(tag: float) -> dict:
    return {
        "observation.state": np.full((9,), tag, dtype=np.float32),
        "observation.images.agentview": np.full((3, 84, 84), int(tag) % 255, dtype=np.uint8),
    }


def _decision(**kwargs) -> Decision:
    base = dict(
        episode=0,
        decision=0,
        elapsed=0,
        obs=_dummy_obs(1),
        next_obs=_dummy_obs(2),
        base=np.zeros((16, 7), np.float32),
        eps=np.ones((16, 7), np.float32),
        request=np.zeros((16, 7), np.float32),
        length=16,
        rewards=np.zeros((16,), np.float32),
        success=False,
        timeout=False,
        replay_group=0,
    )
    base.update(kwargs)
    return Decision(**base)


class TestEMA(unittest.TestCase):
    def test_ema_matches_pickle_and_hash(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        ema_path = DEFAULT_EMA_CKPT / "model.safetensors"
        hash_path = REPO / "env" / "ema_export.sha256"
        self.assertTrue(ema_path.exists(), "run scripts/m2_export_ema.py first")
        digest = hashlib.sha256(ema_path.read_bytes()).hexdigest()
        recorded = hash_path.read_text().split()[0]
        self.assertEqual(digest, recorded)
        pickle_policy = load_square_policy(DEFAULT_CKPT, device="cpu", load_ema=True, source="pickle")
        ema_policy = load_square_policy(DEFAULT_EMA_CKPT, device="cpu", load_ema=True, source="ema_safetensors")
        a = pickle_policy.state_dict()
        b = ema_policy.state_dict()
        self.assertEqual(len(a), 35)
        self.assertEqual(set(a), set(b))
        max_abs = 0.0
        for key in a:
            diff = float((a[key] - b[key]).abs().max())
            max_abs = max(max_abs, diff)
            self.assertEqual(diff, 0.0, msg=key)
        loaded = load_file(str(ema_path))
        self.assertEqual(len(loaded), 35)
        self.assertEqual(max_abs, 0.0)


class TestReturnsTD(unittest.TestCase):
    gamma = 0.995

    def test_success_mid_chunk(self):
        rewards = np.array([0, 0, 1, 0, 0], dtype=np.float32)[:3]
        # success at step k=3 of the chunk, k<16
        dec = _decision(
            length=3,
            rewards=np.array([0.0, 0.0, 1.0], np.float32),
            success=True,
            timeout=False,
            next_obs=_dummy_obs(9),
            elapsed=0,
        )
        r = discounted_chunk_reward(dec.rewards, self.gamma)
        self.assertAlmostEqual(r, self.gamma ** 2 * 1.0)
        g, w, block = compute_returns_weights([dec], self.gamma)
        self.assertAlmostEqual(float(block[0]), r)
        self.assertAlmostEqual(float(g[0]), r)
        self.assertAlmostEqual(float(w[0]), 1.0)
        y = td_targets([dec], block, q_next=np.array([3.5]), gamma=self.gamma)
        self.assertAlmostEqual(float(y[0]), r)  # success: no bootstrap
        self.assertEqual(int(dec.next_obs["observation.images.agentview"][0, 0, 0]), 9)

    def test_timeout_400(self):
        decisions = []
        elapsed = 0
        for t in range(25):
            last = t == 24
            decisions.append(
                _decision(
                    episode=0,
                    decision=t,
                    elapsed=elapsed,
                    length=16,
                    rewards=np.zeros((16,), np.float32),
                    success=False,
                    timeout=last,
                    next_obs=_dummy_obs(40 if last else t + 3),
                )
            )
            elapsed += 16
        self.assertEqual(elapsed, 400)
        g, w, block = compute_returns_weights(decisions, self.gamma)
        self.assertTrue(np.allclose(g, 0.0))
        self.assertAlmostEqual(float(w[0]), 1.0)
        self.assertAlmostEqual(float(w[1]), self.gamma ** 16)
        q_next = np.linspace(0.1, 2.5, 25)
        y = td_targets(decisions, block, q_next, self.gamma)
        # timeout bootstraps, including the last block
        self.assertAlmostEqual(float(y[-1]), (self.gamma ** 16) * float(q_next[-1]))
        self.assertEqual(int(decisions[-1].next_obs["observation.images.agentview"][0, 0, 0]), 40)

    def test_mixed_batch(self):
        success = _decision(
            episode=0,
            decision=0,
            elapsed=0,
            length=5,
            rewards=np.array([0, 0, 0, 0, 1], np.float32),
            success=True,
            next_obs=_dummy_obs(11),
        )
        timeout_eps = []
        elapsed = 0
        for t in range(25):
            timeout_eps.append(
                _decision(
                    episode=1,
                    decision=t,
                    elapsed=elapsed,
                    length=16,
                    rewards=np.zeros((16,), np.float32),
                    success=False,
                    timeout=(t == 24),
                    next_obs=_dummy_obs(22 if t == 24 else 5),
                )
            )
            elapsed += 16
        decisions = [success] + timeout_eps
        g, w, block = compute_returns_weights(decisions, self.gamma)
        self.assertAlmostEqual(float(g[0]), self.gamma ** 4)
        self.assertAlmostEqual(float(w[0]), 1.0)
        self.assertAlmostEqual(float(w[1]), 1.0)
        q_next = np.ones(len(decisions))
        y = td_targets(decisions, block, q_next, self.gamma)
        self.assertAlmostEqual(float(y[0]), float(block[0]))  # success terminates
        self.assertAlmostEqual(float(y[-1]), (self.gamma ** 16) * 1.0)  # timeout bootstraps
        self.assertEqual(int(success.next_obs["observation.images.agentview"][0, 0, 0]), 11)
        self.assertEqual(int(timeout_eps[-1].next_obs["observation.images.agentview"][0, 0, 0]), 22)


class TestSharedNoise(unittest.TestCase):
    def test_shared_covariance(self):
        law = shared_time_law(16, 7, 0.25, torch.device("cpu"), torch.float64)
        C = law.root @ law.root
        self.assertAlmostEqual(float(torch.trace(C)), 112.0, places=5)
        eye = torch.eye(112, dtype=torch.float64)
        self.assertTrue(torch.allclose(law.root @ law.inverse, eye, atol=1e-6))
        const = torch.kron(torch.ones(16, 16, dtype=torch.float64) / 16, torch.eye(7, dtype=torch.float64))
        base = torch.arange(16 * 7, dtype=torch.float64).reshape(1, 16, 7)
        flat = base.flatten(1)
        projected = flat @ const
        manual = base.mean(dim=1, keepdim=True).expand_as(base).flatten(1)
        self.assertTrue(torch.allclose(projected, manual, atol=1e-6))


class TestCRN(unittest.TestCase):
    def test_same_seed_round_env(self):
        a_seed = train_scene_seed(0, 4, 7)
        b_seed = train_scene_seed(0, 4, 7)
        self.assertEqual(a_seed, b_seed)
        self.assertFalse(10_000_000 <= a_seed < 10_000_200)
        eps_a = eps_bank(1, 2, 3)
        eps_b = eps_bank(1, 2, 3)
        self.assertEqual(eps_a.shape, (25, 16, 7))
        self.assertTrue(np.array_equal(eps_a, eps_b))
        z_a = z_bank(1, 2, 3)
        z_b = z_bank(1, 2, 3)
        self.assertEqual(z_a.shape, (2,))
        self.assertTrue(np.array_equal(z_a, z_b))
        # Different methods do not enter the CRN key.
        self.assertEqual(train_scene_seed(2, 0, 0), train_scene_seed(2, 0, 0))
        self.assertFalse(np.array_equal(eps_bank(2, 0, 0), eps_bank(2, 0, 1)))


class TestFullChainPG(unittest.TestCase):
    def test_gradient_matches_autodiff(self):
        torch.manual_seed(0)
        dtype = torch.float64
        p = 11
        n_dec = 6
        theta = torch.randn(p, dtype=dtype)
        weight_mat = torch.randn(n_dec, 4, p, dtype=dtype)
        bias = torch.randn(n_dec, 4, dtype=dtype)

        def full(th):
            out = torch.einsum("ndp,p->nd", weight_mat, th) + bias
            return out.reshape(n_dec, 2, 2)

        base = full(theta).detach()
        eps = torch.randn_like(base)
        advantage = torch.tensor([0.4, -0.2, 0.1, 0.3, -0.5, 0.7], dtype=dtype)
        weight = torch.tensor([1.0, 0.995, 1.0, 0.995, 0.99, 1.0], dtype=dtype)
        episode = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
        tape = Tape(full, base, eps, advantage, weight, episode)
        sigma = 0.07
        n_episodes = 3
        g = fullchain_gradient(tape, theta, sigma, n_episodes)

        th = theta.detach().clone().requires_grad_(True)
        u = base + sigma * eps
        mean = full(th)
        logp = -0.5 * ((u - mean) / sigma).reshape(n_dec, -1).square().sum(-1)
        obj = (weight * advantage * logp).sum() / n_episodes
        g_auto = torch.autograd.grad(obj, th)[0]
        rel = float((g - g_auto).norm() / g_auto.norm().clamp_min(1e-12))
        self.assertLessEqual(rel, 1e-5)


def _chain_replay(chain_len: int = 10, feat_dim: int = 64, action_dim: int = 112, seed: int = 0):
    rng = np.random.default_rng(seed)
    feats = rng.standard_normal((chain_len + 1, feat_dim)).astype(np.float32)
    acts = rng.standard_normal((chain_len, action_dim)).astype(np.float32)
    next_acts = rng.standard_normal((chain_len, action_dim)).astype(np.float32)
    dummy_obs = _dummy_obs(1)
    decisions = []
    for t in range(chain_len):
        last = t == chain_len - 1
        rewards = np.zeros((16,), np.float32)
        if last:
            rewards[-1] = 1.0
        decisions.append(
            _decision(
                episode=0,
                decision=t,
                elapsed=16 * t,
                obs=dummy_obs,
                next_obs=dummy_obs,
                base=acts[t].reshape(16, 7),
                request=acts[t].reshape(16, 7),
                length=16,
                rewards=rewards,
                success=last,
                timeout=False,
                replay_group=t,
                feat=feats[t],
                next_feat=feats[t + 1] if last else None,
            )
        )
    replay = ReplayBuffer(gamma=0.995)
    replay.add_decisions_for_test(decisions)
    replay.pack_features()
    next_u = next_acts.reshape(chain_len, 16, 7)
    # Align u' of non-terminal transitions with the next request so the chain is Markov in (feat, u).
    next_u[:-1] = acts[1:].reshape(chain_len - 1, 16, 7)
    return replay, next_u


def _eval_q0(bundle: CriticBundle, replay: ReplayBuffer) -> float:
    table = replay.feature_table()
    row = int(replay.feature_rows()[0])
    feat = torch.from_numpy(table[row : row + 1]).to(bundle.device)
    act = torch.from_numpy(replay.requests()[:1]).to(bundle.device)
    q1, q2 = bundle.q_values(feat, act, target=False)
    return float(torch.minimum(q1, q2)[0])


def _train_critics_fixed_targets(bundle, replay, next_clean_actions, steps, batch, gamma, gen_q1, gen_q2):
    """Old r1 behaviour: one TD target for the whole round, then regress to it."""
    bundle.q1.train()
    bundle.q2.train()
    table = replay.feature_table()
    feat_rows = replay.feature_rows()
    next_rows = replay.next_feature_rows()
    feats = torch.from_numpy(table[feat_rows]).to(bundle.device)
    next_feats = torch.from_numpy(table[next_rows]).to(bundle.device)
    actions = torch.from_numpy(replay.requests().astype(np.float32)).to(bundle.device)
    next_u = torch.from_numpy(np.asarray(next_clean_actions, dtype=np.float32).reshape(len(replay), -1)).to(
        bundle.device
    )
    block = replay.block_rewards()
    with torch.no_grad():
        q1n, q2n = bundle.q_values(next_feats, next_u, target=True)
        q_next = torch.minimum(q1n, q2n).detach().cpu().numpy()
    targets = torch.from_numpy(td_targets(replay.decisions, block, q_next, gamma).astype(np.float32)).to(bundle.device)
    n = len(replay)
    for _ in range(steps):
        for net, opt, gen in (
            (bundle.q1, bundle.q1_opt, gen_q1),
            (bundle.q2, bundle.q2_opt, gen_q2),
        ):
            idx = torch.randint(n, (batch,), generator=gen).to(bundle.device)
            pred = net(bundle._q_input(feats[idx], actions[idx]))
            loss = torch.mean((pred - targets[idx]) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        bundle._soft_update(bundle.q1, bundle.q1_tgt)
        bundle._soft_update(bundle.q2, bundle.q2_tgt)
    bundle.q1.eval()
    bundle.q2.eval()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestTDBackup(unittest.TestCase):
    def test_first_q_propagates_within_one_round(self):
        # Threshold 0.2: the true Q(s0) on this 10-decision chain is about 0.45.
        # A critic that actually bootstraps through the chain lands near that
        # value; 0.2 is far above 0 and above the old one-backup result (~0 or
        # negative), while remaining below the Monte-Carlo truth.
        replay, next_u = _chain_replay(chain_len=10)
        gamma = 0.995
        true_q0 = gamma ** (16 * 9 + 15)
        self.assertGreater(true_q0, 0.4)

        new_bundle = CriticBundle(64, action_dim=112, hidden=128, device="cuda", seed=0, lr=3e-4, tau=0.005)
        g1 = torch.Generator().manual_seed(1)
        g2 = torch.Generator().manual_seed(2)
        new_bundle.train_critics(replay, next_u, steps=3000, batch=64, gamma=gamma, generator_q1=g1, generator_q2=g2)
        new_q0 = _eval_q0(new_bundle, replay)

        old_bundle = CriticBundle(64, action_dim=112, hidden=128, device="cuda", seed=0, lr=3e-4, tau=0.005)
        g1 = torch.Generator().manual_seed(1)
        g2 = torch.Generator().manual_seed(2)
        _train_critics_fixed_targets(old_bundle, replay, next_u, 3000, 64, gamma, g1, g2)
        old_q0 = _eval_q0(old_bundle, replay)

        print(f"TD chain Q(s0): new={new_q0:.4f} old={old_q0:.4f} true={true_q0:.4f}")
        self.assertGreater(new_q0, 0.2, msg=f"new Q(s0)={new_q0}")
        self.assertLessEqual(old_q0, 0.2, msg=f"old Q(s0)={old_q0} should fail the same threshold")


class TestAUC(unittest.TestCase):
    def test_auc_clips_and_interpolates_at_budget(self):
        budget = 100.0
        # Crosses the budget: interpolate success 0.0 -> 1.0 at step 100.
        points = [(0.0, 0.0), (50.0, 0.0), (150.0, 1.0)]
        auc = trapezoid_auc(points, budget)
        # [0,50] area 0; [50,100] success goes 0 -> 0.5, trapezoid 12.5; /100 = 0.125
        self.assertAlmostEqual(auc, 0.125, places=6)
        over = trapezoid_auc([(0.0, 0.4), (120.0, 0.8)], 100.0)
        # interpolate at 100: 0.4 + 0.4*(100/120)=0.7333..., area = 0.5*(0.4+0.7333)*100 / 100
        self.assertAlmostEqual(over, 0.5 * (0.4 + (0.4 + 0.4 * 100.0 / 120.0)), places=6)
        inside = trapezoid_auc([(0.0, 0.5), (40.0, 0.5)], 100.0)
        self.assertAlmostEqual(inside, 0.5, places=6)


class _DummyTape:
    def __init__(self, err: float = 1.0):
        self.base = torch.zeros(2, 16, 7)
        self._err = err

    def full(self, theta):
        return self.base + self._err


class TestReplayErrors(unittest.TestCase):
    def _prepared_method(self, finish_exc: str):
        method = RMPIFamily.__new__(RMPIFamily)
        method.cfg = {"gamma": 0.995, "sigma": 0.07, "horizon_steps": 400, "fd": 0.0}
        method.theta = torch.zeros(4)
        method.skip_update = False
        method.directions = ()
        method.law = None
        method.last_info = {}
        method.replay_fail_count = 0
        method.critics = None
        method.adapter = type("A", (), {"n_action_steps": 16, "action_dim": 7})()

        class Boom:
            def finish(self, tape):
                raise ValueError(finish_exc)

        method.block = Boom()
        return method

    def _patch_end_round(self):
        import rmpi_square.methods.rmpi_family as fam

        dec = _decision(feat=np.zeros(4, np.float32), request=np.zeros((16, 7), np.float32))
        tape = _DummyTape(1.0e-3)

        def fake_returns(episodes, gamma):
            return np.array([0.0]), np.array([1.0])

        patches = {
            "flatten_decisions": lambda episodes: [dec],
            "episode_returns_weights": fake_returns,
            "values_for_decisions": lambda *a, **k: np.array([0.0]),
            "make_tape": lambda *a, **k: tape,
            "action_diagnostics": lambda *a, **k: {
                "osc_overflow_rate": 0.0,
                "osc_overflow_rate_per_channel": [0.0] * 6,
                "gripper_sign_flip_rate": 0.0,
                "executed_steps": 0,
            },
            "replay_max_abs": lambda tape, theta: 1.0e-3,
        }
        originals = {name: getattr(fam, name) for name in patches}
        for name, value in patches.items():
            setattr(fam, name, value)
        return originals

    def _restore(self, originals):
        import rmpi_square.methods.rmpi_family as fam

        for name, value in originals.items():
            setattr(fam, name, value)

    def test_non_replay_value_error_is_raised(self):
        method = self._prepared_method("shape of the executed prefix changed")
        originals = self._patch_end_round()
        try:
            with self.assertRaises(ValueError) as ctx:
                method.end_round([object()])
            self.assertIn("shape of the executed prefix changed", str(ctx.exception))
            self.assertEqual(method.replay_fail_count, 0)
        finally:
            self._restore(originals)

    def test_fourth_replay_mismatch_exits(self):
        method = self._prepared_method(
            "could not replay the clean actions; check observation and noise tapes"
        )
        originals = self._patch_end_round()
        try:
            for _ in range(3):
                _theta, info = method.end_round([object()])
                self.assertIn("replay failed", info["reason"])
            self.assertEqual(method.replay_fail_count, 3)
            with self.assertRaises(ReplayMismatchLimit):
                method.end_round([object()])
            self.assertEqual(method.replay_fail_count, 4)
        finally:
            self._restore(originals)


if __name__ == "__main__":
    unittest.main(verbosity=2)
