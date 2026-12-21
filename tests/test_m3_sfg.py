#!/usr/bin/env python
"""SFG unit tests: distance, projection, truncated backup, loss, TD, counts."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
FPO = REPO / "third_party" / "fpo-control" / "manipulation_experiments"
DOCS = REPO / "Docs" / "response_matched_policy_improvement"
sys.path[:0] = [str(REPO), str(FPO), str(DOCS)]

from rmpi_square.fpo_policy import load_adapter  # noqa: E402
from rmpi_square.methods.sfg import SFGMethod  # noqa: E402
from rmpi import rms  # noqa: E402
from rmpi_square.sfg import (  # noqa: E402
    NonFiniteError,
    PinnedRowGather,
    actor_loss,
    clean_sample,
    function_distance,
    function_distance_from_actions,
    project_proposal,
    sfg_td_target,
    truncated_sample,
)
from torch import nn  # noqa: E402
from rmpi_square.sfg_critics import _to_device  # noqa: E402
from rmpi_square.sfg_critics import SFGCriticEnsemble  # noqa: E402


def _hand_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    rows = []
    for i in range(a.shape[0]):
        diff = (b[i] - a[i]).reshape(-1)
        rows.append(float(diff.square().sum().sqrt()))
    mean_sq = sum(r * r for r in rows) / len(rows)
    return mean_sq ** 0.5


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestSFGAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = load_adapter(device="cuda", n_action_steps=16, zero_sampling=True, source="ema_safetensors")
        dummy = cls.adapter.encode(
            {
                "observation.state": torch.zeros(4, 9, device="cuda"),
                "observation.images.agentview": torch.zeros(4, 3, 84, 84, device="cuda"),
            }
        )
        cls.cond = dummy
        cls.theta = cls.adapter.theta0.detach().clone()

    def test_distance_matches_definition(self):
        theta_b = self.theta + 1e-3 * torch.randn_like(self.theta)
        with torch.no_grad():
            fa = clean_sample(self.adapter, self.theta, self.cond)
            fb = clean_sample(self.adapter, theta_b, self.cond)
        dist, _ = function_distance(self.adapter, self.theta, theta_b, self.cond)
        hand = _hand_distance(fa, fb)
        tensor = float(function_distance_from_actions(fa, fb))
        self.assertAlmostEqual(dist, hand, places=6)
        self.assertAlmostEqual(tensor, hand, places=6)
        # Whole-chunk L2, not per-element RMS.
        per_elem = float((fb - fa).pow(2).mean().sqrt())
        self.assertGreater(abs(hand - per_elem), 1e-6)

    def test_projection_accept_and_line_search(self):
        probe = self.cond
        result = project_proposal(self.adapter, self.theta, self.theta.clone(), probe, delta=0.01)
        self.assertEqual(result["alpha"], 1.0)
        self.assertFalse(result["projected"])
        self.assertLessEqual(result["d"], 0.01)

        far = self.theta + 0.05 * torch.randn_like(self.theta)
        d_far, _ = function_distance(self.adapter, self.theta, far, probe)
        self.assertGreater(d_far, 0.01)
        projected = project_proposal(self.adapter, self.theta, far, probe, delta=0.01)
        self.assertTrue(projected["projected"])
        self.assertGreater(projected["alpha"], 0.0)
        self.assertLess(projected["alpha"], 1.0)
        d_new = projected["d_committed"]
        in_band = abs(d_new - 0.01) <= 0.05 * 0.01
        fallback_ok = projected["path"] == "fallback" and d_new <= 0.01 + 1e-8
        self.assertTrue(in_band or fallback_ok, msg=f"d={d_new} path={projected['path']}")

    def test_truncated_backward_matches_handwritten(self):
        theta = self.theta.detach().clone().requires_grad_(True)
        cond = self.cond
        sampled = truncated_sample(self.adapter, theta, cond)
        loss = sampled.square().mean()
        grad = torch.autograd.grad(loss, theta, retain_graph=False)[0]

        theta_h = self.theta.detach().clone().requires_grad_(True)
        xi = self.adapter.initial_noise(int(cond.shape[0]))
        sampler = self.adapter.make_sampler(cond, xi)
        with torch.no_grad():
            prefix = tuple(t.detach() for t in sampler._prefix(theta_h))
        hand = sampler._last(theta_h, prefix)
        loss_h = hand.square().mean()
        grad_h = torch.autograd.grad(loss_h, theta_h)[0]
        self.assertTrue(torch.allclose(sampled.detach(), hand.detach(), atol=1e-6, rtol=1e-5))
        self.assertTrue(torch.allclose(grad, grad_h, atol=1e-6, rtol=1e-5))

        theta_p = self.theta.detach().clone().requires_grad_(True)
        with torch.no_grad():
            prefix_only = sampler._prefix(theta_p)
        self.assertIsNone(theta_p.grad)
        for tensor in prefix_only:
            self.assertFalse(tensor.requires_grad)

        # Prefix must not contribute: a last-step-only graph equals truncated_sample.
        theta_f = self.theta.detach().clone().requires_grad_(True)
        full = self.adapter.sample(theta_f, cond, xi)
        grad_full = torch.autograd.grad(full.square().mean(), theta_f)[0]
        self.assertGreater(float((grad_full - grad).norm()), 1e-8)

    def test_commit_keeps_optimizer_and_syncs_proposal(self):
        cfg = {
            "seed": 0,
            "D": 112,
            "sigma": 0.07,
            "gamma": 0.995,
            "sfg_actor_lr": 3e-6,
            "sfg_probe_size": 4,
        }
        method = SFGMethod(cfg, self.adapter, critics=None, device="cuda")
        method.probe_cond = self.cond
        with torch.no_grad():
            method.probe_actions = clean_sample(self.adapter, method.theta, method.probe_cond).detach()
        method.actor_opt.zero_grad(set_to_none=True)
        method.theta_tilde.grad = torch.ones_like(method.theta_tilde)
        method.actor_opt.step()
        state_before = copy.deepcopy(method.actor_opt.state_dict())
        with torch.no_grad():
            method.theta_tilde.add_(1e-3)
        method._commit()
        self.assertTrue(torch.equal(method.theta_tilde.detach(), method.theta))
        state_after = method.actor_opt.state_dict()
        self.assertEqual(state_before["param_groups"][0]["lr"], state_after["param_groups"][0]["lr"])
        before_id = list(state_before["state"].keys())
        after_id = list(state_after["state"].keys())
        self.assertEqual(before_id, after_id)
        for key in state_before["state"]:
            for name in state_before["state"][key]:
                a = state_before["state"][key][name]
                b = state_after["state"][key][name]
                if torch.is_tensor(a):
                    self.assertTrue(torch.equal(a, b), msg=name)
                else:
                    self.assertEqual(a, b)


class TestSFGMath(unittest.TestCase):
    def test_actor_loss_stops_scale_gradient(self):
        q = torch.tensor([0.4, -0.2, 0.8, -0.5], dtype=torch.float64, requires_grad=True)
        loss, abs_mean = actor_loss(q)
        loss.backward()
        scale = q.detach().abs().mean().clamp_min(1e-12)
        expected = -1.0 / (scale * q.numel())
        self.assertTrue(torch.allclose(q.grad, torch.full_like(q, expected)))
        self.assertFalse(abs_mean.requires_grad)

        q2 = torch.tensor([0.4, -0.2, 0.8, -0.5], dtype=torch.float64, requires_grad=True)
        leaked = -(q2 / q2.abs().mean().clamp_min(1e-12)).mean()
        leaked.backward()
        self.assertFalse(torch.allclose(q2.grad, q.grad))

    def test_td_target_success_timeout_discount_and_min(self):
        gamma = 0.995
        block = torch.tensor([0.2, 0.0, 0.5], dtype=torch.float32)
        length = torch.tensor([3, 16, 5], dtype=torch.int64)
        success = torch.tensor([True, False, False])
        q_heads = torch.tensor(
            [
                [1.0, 2.0, 3.0],
                [0.5, 4.0, 1.5],
                [9.0, 9.0, 9.0],
            ],
            dtype=torch.float32,
        )
        subset = torch.tensor([0, 1])
        q_min = q_heads.index_select(0, subset).min(0).values
        y = sfg_td_target(block, length, success, q_min, gamma)
        g = torch.tensor(gamma, dtype=torch.float32)
        self.assertAlmostEqual(float(y[0]), 0.2, places=6)  # success terminates
        self.assertAlmostEqual(float(y[1]), float(torch.pow(g, 16) * 2.0), places=6)  # timeout bootstraps
        self.assertAlmostEqual(float(y[2]), float(0.5 + torch.pow(g, 5) * 1.5), places=6)
        self.assertEqual(float(q_min[1]), 2.0)
        self.assertAlmostEqual(float(q_min[1]), min(2.0, 4.0), places=6)

    def test_update_counts_and_warmup(self):
        method = SFGMethod.__new__(SFGMethod)
        method.updates_per_step = 1.0
        method._upd_credit = 0.0
        method.critic_updates = 0
        method.actor_updates = 0
        method.commits = 0
        method.warmup_critic_updates = 0
        method.delta = 0.01
        method.theta = torch.zeros(3)
        method.last_info = {}
        method.cfg = {"sigma": 0.07}
        method.probe_cond = torch.zeros(1)

        class Ep:
            def __init__(self, length, n_dec=1):
                self.length = length
                self.decisions = []

        critic_calls = {"n": 0}
        actor_calls = {"n": 0}

        def fake_critic(replay):
            critic_calls["n"] += 1
            method.critic_updates += 1
            return {"q_loss": 0.1}

        def fake_actor(replay):
            actor_calls["n"] += 1
            method.actor_updates += 1
            return {"actor_loss": 0.2, "abs_q": 0.3}

        def fake_commit():
            method.commits += 1
            return {
                "d": 0.001,
                "d_committed": 0.001,
                "alpha": 1.0,
                "projected": False,
                "path": "accept",
            }

        method._critic_update = fake_critic
        method._actor_update = fake_actor
        method._commit = fake_commit
        method.round_action_rms = lambda decisions: 0.0
        method.round_probe_action_rms = lambda probe_before: 0.0
        method.probe_actions = None
        method._replay = object()
        episodes = [Ep(5), Ep(7), Ep(3)]
        # flatten_decisions is imported inside end_round; stub diagnostics via empty decisions.
        from rmpi_square.data import Decision

        dummy = Decision(
            episode=0,
            decision=0,
            elapsed=0,
            obs={
                "observation.state": np.zeros(9, np.float32),
                "observation.images.agentview": np.zeros((3, 84, 84), np.uint8),
            },
            next_obs={
                "observation.state": np.zeros(9, np.float32),
                "observation.images.agentview": np.zeros((3, 84, 84), np.uint8),
            },
            base=np.zeros((16, 7), np.float32),
            eps=np.zeros((16, 7), np.float32),
            request=np.zeros((16, 7), np.float32),
            length=1,
            rewards=np.zeros(1, np.float32),
            success=False,
            timeout=False,
            replay_group=0,
            env_actions=np.zeros((1, 7), np.float32),
            clean_env_actions=np.zeros((1, 7), np.float32),
        )
        for i, ep in enumerate(episodes):
            dec = dummy
            ep.decisions = [dec]
        _, info = method.end_round(episodes)
        self.assertEqual(info["q_steps"], 15)
        self.assertEqual(info["actor_steps"], 15)
        self.assertEqual(info["commit_count"], 3)
        self.assertEqual(critic_calls["n"], 15)
        self.assertEqual(actor_calls["n"], 15)

        # Warmup critic count equals W.
        warm = {"n": 0}

        def fake_warm_critic(replay):
            warm["n"] += 1
            return {"q_loss": 0.0}

        method._critic_update = fake_warm_critic
        method._build_probe_set = lambda replay: None
        info_w = method.after_warmup(replay=object(), warmup_env_steps=11)
        self.assertEqual(info_w["q_steps"], 11)
        self.assertEqual(warm["n"], 11)
        self.assertEqual(method.warmup_critic_updates, 11)


class _FakeReplay:
    def __init__(self, n: int, feat_dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self._n = int(n)
        self._table = rng.standard_normal((n + 4, feat_dim), dtype=np.float32)
        self._rows = np.arange(n, dtype=np.int64)
        self._next = rng.standard_normal((n, feat_dim), dtype=np.float32)
        self._req = rng.standard_normal((n, 112), dtype=np.float32)
        self._block = rng.random(n).astype(np.float64)
        self._len = np.full(n, 16, dtype=np.int32)
        self._succ = np.zeros(n, dtype=np.bool_)
        self._succ[::17] = True

    def __len__(self) -> int:
        return self._n

    def feature_table(self) -> np.ndarray:
        return self._table

    def feature_rows(self) -> np.ndarray:
        return self._rows

    def next_features(self) -> np.ndarray:
        return self._next

    def requests(self) -> np.ndarray:
        return self._req

    def block_rewards(self) -> np.ndarray:
        return self._block

    def lengths(self) -> np.ndarray:
        return self._len

    def successes(self) -> np.ndarray:
        return self._succ

    def sample_indices(self, n: int, generator: torch.Generator) -> np.ndarray:
        idx = torch.randint(self._n, (n,), generator=generator)
        return idx.numpy()


def _sfg_cfg() -> dict:
    return {
        "seed": 0,
        "D": 112,
        "sigma": 0.07,
        "gamma": 0.995,
        "sfg_actor_lr": 3e-6,
        "sfg_probe_size": 4,
        "sfg_critic_hidden": 512,
        "sfg_critic_layers": 4,
        "sfg_critic_heads": 10,
    }


def _old_gather_features(method: SFGMethod, replay, idx: np.ndarray, which: str):
    if which == "feat":
        table = replay.feature_table()
        feat_rows = replay.feature_rows()
        return _to_device(table[feat_rows[idx]], method.sfg_critics.device)
    return _to_device(replay.next_features()[idx], method.adapter.device)


def _configure_old_path(method: SFGMethod) -> None:
    method.sfg_critics.opt = torch.optim.AdamW(
        method.sfg_critics.heads.parameters(), lr=3e-4, weight_decay=1e-5, fused=False
    )
    method.actor_opt = torch.optim.Adam(
        [method.theta_tilde], lr=float(method.cfg.get("sfg_actor_lr", 3e-6)), fused=False
    )
    method._gather_features = lambda replay, idx, which: _old_gather_features(method, replay, idx, which)

    def actor_update(replay):
        idx = method._sample_indices(replay, method.actor_batch, method.gen_actor)
        cond = method._gather_features(replay, idx, "feat")
        actions = truncated_sample(method.adapter, method.theta_tilde, cond)
        subset = method.sfg_critics.sample_subset(method.gen_actor_subset)
        q = method.sfg_critics.q_min_subset(
            cond.to(method.sfg_critics.device),
            actions.reshape(actions.shape[0], -1).to(method.sfg_critics.device),
            subset,
            target=False,
        )
        loss, abs_mean = actor_loss(q)
        method.actor_opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_([method.theta_tilde], float(method.cfg.get("sfg_actor_clip", 1.0)))
        method.actor_opt.step()
        method.actor_updates += 1
        return {"actor_loss": float(loss.detach()), "abs_q": float(abs_mean)}

    method._actor_update = actor_update


def _max_param_diff(left, right) -> float:
    diffs = []
    for a, b in zip(left, right):
        diffs.append(float((a.detach() - b.detach()).abs().max()))
    return max(diffs) if diffs else 0.0


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestSFGSpeedPath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = load_adapter(device="cuda", n_action_steps=16, zero_sampling=True, source="ema_safetensors")
        dummy = cls.adapter.encode(
            {
                "observation.state": torch.zeros(1, 9, device="cuda"),
                "observation.images.agentview": torch.zeros(1, 3, 84, 84, device="cuda"),
            }
        )
        cls.feat_dim = int(dummy.shape[-1])

    def test_pinned_gather_matches_old_path_bitwise(self):
        rng = np.random.default_rng(0)
        gather = PinnedRowGather("cuda", n_buffers=4)
        host = rng.standard_normal((1200, 32), dtype=np.float32)
        # Reuse the four pinned buffers across consecutive batches.
        for step in range(10):
            rows = rng.integers(0, host.shape[0], size=256)
            new = gather.gather(host, rows, cache_key="feat").cpu().numpy()
            old = _to_device(host[rows], torch.device("cuda")).cpu().numpy()
            self.assertEqual(new.tobytes(), old.tobytes(), msg=f"reuse step {step}")
            self.assertEqual(new.tobytes(), host[rows].tobytes(), msg=f"host step {step}")
        # Table growth reallocates storage; the cached view must be rebuilt.
        grown = rng.standard_normal((5000, 32), dtype=np.float32)
        grown[: host.shape[0]] = host
        self.assertNotEqual(int(grown.ctypes.data), int(host.ctypes.data))
        for step in range(6):
            rows = rng.integers(0, grown.shape[0], size=128)
            new = gather.gather(grown, rows, cache_key="feat").cpu().numpy()
            old = _to_device(grown[rows], torch.device("cuda")).cpu().numpy()
            self.assertEqual(new.tobytes(), old.tobytes(), msg=f"grow step {step}")
            self.assertEqual(new.tobytes(), grown[rows].tobytes(), msg=f"grow host {step}")

    def test_alternating_batch_keeps_pinned_buffers(self):
        rng = np.random.default_rng(1)
        gather = PinnedRowGather("cuda", n_buffers=4)
        host = rng.standard_normal((2000, 32), dtype=np.float32)
        rows256 = rng.integers(0, host.shape[0], size=256)
        rows128 = rng.integers(0, host.shape[0], size=128)
        gather.gather(host, rows256, cache_key="feat")
        gather.gather(host, rows128, cache_key="feat")
        alloc_after_setup = gather.alloc_count
        ids256 = gather.buffer_ids(256, 32)
        ids128 = gather.buffer_ids(128, 32)
        self.assertEqual(alloc_after_setup, 2)
        for step in range(8):
            new256 = gather.gather(host, rows256, cache_key="feat").cpu().numpy()
            new128 = gather.gather(host, rows128, cache_key="feat").cpu().numpy()
            old256 = _to_device(host[rows256], torch.device("cuda")).cpu().numpy()
            old128 = _to_device(host[rows128], torch.device("cuda")).cpu().numpy()
            self.assertEqual(new256.tobytes(), old256.tobytes(), msg=f"alt256 step {step}")
            self.assertEqual(new128.tobytes(), old128.tobytes(), msg=f"alt128 step {step}")
            self.assertEqual(gather.alloc_count, alloc_after_setup)
            self.assertEqual(gather.buffer_ids(256, 32), ids256)
            self.assertEqual(gather.buffer_ids(128, 32), ids128)

        method = SFGMethod(_sfg_cfg(), self.adapter, critics=None, device="cuda")
        self.assertIsNot(method.critic_gather, method.actor_gather)
        self.assertFalse(bool(torch.backends.cuda.matmul.allow_tf32))
        self.assertTrue(bool(torch.backends.cudnn.allow_tf32))

    def test_old_and_new_update_paths(self):
        replay = _FakeReplay(300, self.feat_dim, seed=3)
        old = SFGMethod(_sfg_cfg(), self.adapter, critics=None, device="cuda")
        new = SFGMethod(_sfg_cfg(), self.adapter, critics=None, device="cuda")
        _configure_old_path(old)
        new.sfg_critics.heads.load_state_dict(old.sfg_critics.heads.state_dict())
        new.sfg_critics.targets.load_state_dict(old.sfg_critics.targets.state_dict())
        with torch.no_grad():
            new.theta.copy_(old.theta)
            new.theta_tilde.copy_(old.theta_tilde)

        idx = np.arange(256, dtype=np.int64) % len(replay)
        old_feat = old._gather_features(replay, idx, "feat").detach().cpu().numpy()
        new_feat = new._gather_features(replay, idx, "feat").detach().cpu().numpy()
        old_next = old._gather_features(replay, idx, "next").detach().cpu().numpy()
        new_next = new._gather_features(replay, idx, "next").detach().cpu().numpy()
        self.assertEqual(old_feat.tobytes(), new_feat.tobytes())
        self.assertEqual(old_next.tobytes(), new_next.tobytes())

        for _ in range(4):
            old._critic_update(replay)
            new._critic_update(replay)
            old._actor_update(replay)
            new._actor_update(replay)

        critic_diff = _max_param_diff(old.sfg_critics.heads.parameters(), new.sfg_critics.heads.parameters())
        target_diff = _max_param_diff(old.sfg_critics.targets.parameters(), new.sfg_critics.targets.parameters())
        actor_diff = float((old.theta_tilde.detach() - new.theta_tilde.detach()).abs().max())
        print(
            f"old vs new max abs: critic={critic_diff:.3e} target={target_diff:.3e} actor={actor_diff:.3e}"
        )
        # fused Adam/AdamW may differ at rounding level; gather itself is bitwise.
        self.assertLessEqual(critic_diff, 1e-5)
        self.assertLessEqual(target_diff, 1e-5)
        self.assertLessEqual(actor_diff, 1e-5)

        theta = torch.randn(64, device="cuda", requires_grad=True)
        feat = torch.randn(16, self.feat_dim, device="cuda")
        actions = theta[:16].reshape(16, 1).expand(16, 112)
        subset = torch.tensor([0, 1], device="cuda")
        new.sfg_critics.heads.requires_grad_(False)
        q_frozen = new.sfg_critics.q_min_subset(feat, actions, subset, target=False)
        loss_f, _ = actor_loss(q_frozen)
        grad_f = torch.autograd.grad(loss_f, theta, retain_graph=False)[0]
        new.sfg_critics.heads.requires_grad_(True)
        q_full = new.sfg_critics.q_min_subset(feat, actions, subset, target=False)
        loss_u, _ = actor_loss(q_full)
        grad_u = torch.autograd.grad(loss_u, theta)[0]
        freeze_diff = float((grad_f - grad_u).abs().max())
        print(f"frozen-critic actor grad max abs diff {freeze_diff:.3e}")
        self.assertEqual(freeze_diff, 0.0)

        # Actor backward must not write critic-weight grads.
        new.sfg_critics.opt.zero_grad(set_to_none=True)
        idx_a = np.arange(128, dtype=np.int64) % len(replay)
        cond = new._gather_features(replay, idx_a, "feat")
        actions_a = truncated_sample(new.adapter, new.theta_tilde, cond)
        subset_a = new.sfg_critics.sample_subset(new.gen_actor_subset)
        critic_params = list(new.sfg_critics.heads.parameters())
        requires = [p.requires_grad for p in critic_params]
        for p in critic_params:
            p.requires_grad_(False)
        try:
            q = new.sfg_critics.q_min_subset(
                cond.to(new.sfg_critics.device),
                actions_a.reshape(actions_a.shape[0], -1).to(new.sfg_critics.device),
                subset_a,
                target=False,
            )
            loss_a, _ = actor_loss(q)
            new.actor_opt.zero_grad(set_to_none=True)
            loss_a.backward()
        finally:
            for p, flag in zip(critic_params, requires):
                p.requires_grad_(flag)
        self.assertTrue(all(p.grad is None for p in new.sfg_critics.heads.parameters()))
        self.assertIsNotNone(new.theta_tilde.grad)

    def test_action_rms_matches_hand_calculation(self):
        method = SFGMethod(_sfg_cfg(), self.adapter, critics=None, device="cuda")
        n = 4
        obs = {
            "observation.state": torch.zeros(n, 9, device="cuda"),
            "observation.images.agentview": torch.zeros(n, 3, 84, 84, device="cuda"),
        }
        feat = self.adapter.encode(obs).detach().cpu().numpy().astype(np.float32)
        with torch.no_grad():
            before = clean_sample(self.adapter, method.theta, self.adapter.encode(obs)).detach()
        decisions = []
        from rmpi_square.data import Decision

        for i in range(n):
            decisions.append(
                Decision(
                    episode=0,
                    decision=i,
                    elapsed=0,
                    obs={
                        "observation.state": np.zeros(9, np.float32),
                        "observation.images.agentview": np.zeros((3, 84, 84), np.uint8),
                    },
                    next_obs={
                        "observation.state": np.zeros(9, np.float32),
                        "observation.images.agentview": np.zeros((3, 84, 84), np.uint8),
                    },
                    base=before[i].cpu().numpy().astype(np.float32),
                    eps=np.zeros((16, 7), np.float32),
                    request=np.zeros((16, 7), np.float32),
                    length=1,
                    rewards=np.zeros(1, np.float32),
                    success=False,
                    timeout=False,
                    replay_group=0,
                    feat=feat[i],
                    env_actions=np.zeros((1, 7), np.float32),
                    clean_env_actions=np.zeros((1, 7), np.float32),
                )
            )
        with torch.no_grad():
            method.theta = method.theta + 1e-3
            after = clean_sample(self.adapter, method.theta, self.adapter.encode(obs)).detach()
        hand = float(rms(after - before))
        got = method.round_action_rms(decisions)
        self.assertAlmostEqual(got, hand, places=6)
        probe_before = before.detach().clone()
        method.probe_actions = after.detach().clone()
        probe = method.round_probe_action_rms(probe_before)
        self.assertAlmostEqual(probe, hand, places=6)
        self.assertGreater(got, 0.0)

    def test_nonfinite_proposal_and_alpha_zero(self):
        probe = self.adapter.encode(
            {
                "observation.state": torch.zeros(4, 9, device="cuda"),
                "observation.images.agentview": torch.zeros(4, 3, 84, 84, device="cuda"),
            }
        )
        theta = self.adapter.theta0.detach().clone()
        bad = theta.clone()
        bad[0] = float("nan")
        with self.assertRaises(NonFiniteError) as ctx:
            project_proposal(self.adapter, theta, bad, probe, delta=0.01)
        self.assertEqual(ctx.exception.quantity, "proposal_params")
        bad_inf = theta.clone()
        bad_inf[1] = float("inf")
        with self.assertRaises(NonFiniteError):
            project_proposal(self.adapter, theta, bad_inf, probe, delta=0.01)
        torch.manual_seed(0)
        # Scale the proposal so d(1e-12) still exceeds delta, while d(1) stays finite.
        far = theta + 10.0 * torch.randn_like(theta)
        result = project_proposal(self.adapter, theta, far, probe, delta=1e-6)
        self.assertEqual(result["alpha"], 0.0)
        self.assertTrue(torch.equal(result["theta"], theta.detach()))
        self.assertEqual(result["d_committed"], 0.0)
        self.assertIsNot(result["theta"], theta)

    def test_nonfinite_critic_and_actor_loss(self):
        replay = _FakeReplay(300, self.feat_dim, seed=4)
        method = SFGMethod(_sfg_cfg(), self.adapter, critics=None, device="cuda")
        with torch.no_grad():
            method.sfg_critics.heads.out_weight.fill_(float("nan"))
        with self.assertRaises(NonFiniteError) as ctx:
            method._critic_update(replay)
        self.assertEqual(ctx.exception.quantity, "critic_loss")

        method = SFGMethod(_sfg_cfg(), self.adapter, critics=None, device="cuda")
        with torch.no_grad():
            method.theta_tilde.fill_(float("nan"))
        with self.assertRaises(NonFiniteError) as ctx:
            method._actor_update(replay)
        self.assertEqual(ctx.exception.quantity, "actor_loss")

        method = SFGMethod(_sfg_cfg(), self.adapter, critics=None, device="cuda")
        method.probe_cond = self.adapter.encode(
            {
                "observation.state": torch.zeros(4, 9, device="cuda"),
                "observation.images.agentview": torch.zeros(4, 3, 84, 84, device="cuda"),
            }
        )
        with torch.no_grad():
            method.probe_actions = clean_sample(self.adapter, method.theta, method.probe_cond).detach()
            method.theta_tilde.fill_(float("inf"))
        with self.assertRaises(NonFiniteError) as ctx:
            method._commit()
        self.assertEqual(ctx.exception.quantity, "proposal_params")


class TestSFGCriticHeads(unittest.TestCase):
    def test_ensemble_shapes(self):
        ens = SFGCriticEnsemble(feat_dim=8, action_dim=112, hidden=16, layers=4, n_heads=10, device="cpu", seed=0)
        feat = torch.randn(5, 8)
        act = torch.randn(5, 112)
        q = ens.q_all(feat, act)
        self.assertEqual(tuple(q.shape), (10, 5))
        gen = torch.Generator().manual_seed(0)
        idx = ens.sample_subset(gen)
        self.assertEqual(int(idx.numel()), 2)
        self.assertEqual(len(set(idx.tolist())), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
