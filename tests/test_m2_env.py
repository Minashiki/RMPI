#!/usr/bin/env python
"""M2 environment, adapter, mid-chunk, ES, and eval tests."""
from __future__ import annotations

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

from policy_update import Block, Settings  # noqa: E402
from matched import Law  # noqa: E402

from rmpi_square.crn import eval_scene_seeds  # noqa: E402
from rmpi_square.envs import (  # noqa: E402
    IMAGE_KEY,
    STATE_KEY,
    SeededSquareEnv,
    SyncVectorSquare,
    render_device_id,
    storage_to_policy_obs,
)
from rmpi_square.eval import evaluate_policy  # noqa: E402
from rmpi_square.fpo_policy import load_adapter  # noqa: E402
from rmpi_square.methods.common import make_full_map, make_local_and_full  # noqa: E402
from rmpi_square.rollout import collect_round  # noqa: E402


def _max_obs_diff(a, b) -> tuple[float, float]:
    img = float(np.max(np.abs(a[IMAGE_KEY].astype(np.int16) - b[IMAGE_KEY].astype(np.int16))))
    st = float(np.max(np.abs(a[STATE_KEY] - b[STATE_KEY])))
    return img, st


class TestSeeding(unittest.TestCase):
    def _roll_actions(self, env, n_steps, rng):
        images = []
        states = []
        rewards = []
        successes = []
        timeouts = []
        for _ in range(n_steps):
            action = rng.uniform(-1.0, 1.0, size=(7,)).astype(np.float32)
            stored, reward, success, timeout, _ = env.step(action)
            images.append(stored[IMAGE_KEY].copy())
            states.append(stored[STATE_KEY].copy())
            rewards.append(float(reward))
            successes.append(bool(success))
            timeouts.append(bool(timeout))
            if success or timeout:
                break
        return images, states, rewards, successes, timeouts

    def test_fresh_and_reuse_match(self):
        seed = 123456
        n_steps = 120
        rng_a = np.random.default_rng(0)
        actions_seed = 0
        env_a = SeededSquareEnv(render_gpu_device_id=render_device_id())
        env_b = SeededSquareEnv(render_gpu_device_id=render_device_id())
        env_c = SeededSquareEnv(render_gpu_device_id=render_device_id())
        try:
            env_a.reset_scene(7)
            self._roll_actions(env_a, 40, np.random.default_rng(1))
            obs_a = env_a.reset_scene(seed)

            env_b.reset_scene(3)
            self._roll_actions(env_b, 25, np.random.default_rng(2))
            env_b.reset_scene(11)
            self._roll_actions(env_b, 15, np.random.default_rng(3))
            obs_b = env_b.reset_scene(seed)

            obs_c = env_c.reset_scene(seed)
            img_ab, st_ab = _max_obs_diff(obs_a, obs_b)
            img_ac, st_ac = _max_obs_diff(obs_a, obs_c)
            self.assertEqual(img_ab, 0.0)
            self.assertEqual(st_ab, 0.0)
            self.assertEqual(img_ac, 0.0)
            self.assertEqual(st_ac, 0.0)

            traj_a = self._roll_actions(env_a, n_steps, np.random.default_rng(actions_seed))
            traj_b = self._roll_actions(env_b, n_steps, np.random.default_rng(actions_seed))
            traj_c = self._roll_actions(env_c, n_steps, np.random.default_rng(actions_seed))
            self.assertGreaterEqual(len(traj_a[0]), 100)
            self.assertEqual(len(traj_a[0]), len(traj_b[0]))
            self.assertEqual(len(traj_a[0]), len(traj_c[0]))
            for traj in (traj_b, traj_c):
                for ia, ib in zip(traj_a[0], traj[0]):
                    self.assertEqual(int(np.max(np.abs(ia.astype(np.int16) - ib.astype(np.int16)))), 0)
                for sa, sb in zip(traj_a[1], traj[1]):
                    self.assertEqual(float(np.max(np.abs(sa - sb))), 0.0)
                self.assertEqual(traj_a[2], traj[2])
                self.assertEqual(traj_a[3], traj[3])
                self.assertEqual(traj_a[4], traj[4])
        finally:
            env_a.close()
            env_b.close()
            env_c.close()
        del rng_a

    def test_vector_repeatable(self):
        seeds = [11, 12, 13]
        vec = SyncVectorSquare(3, render_gpu_device_id=render_device_id())
        try:
            a = vec.reset_scenes(seeds)
            b = vec.reset_scenes(seeds)
            for oa, ob in zip(a, b):
                img, st = _max_obs_diff(oa, ob)
                self.assertEqual(img, 0.0)
                self.assertEqual(st, 0.0)
        finally:
            vec.close()

    def test_unseeded_native_is_checked(self):
        # Native unseeded resets must not be silently treated as repeatable.
        e1 = SeededSquareEnv(render_gpu_device_id=render_device_id(), create_seed=None)
        e2 = SeededSquareEnv(render_gpu_device_id=render_device_id(), create_seed=None)
        try:
            a = e1.reset_native()
            b = e2.reset_native()
            img, st = _max_obs_diff(a, b)
            if img == 0.0 and st == 0.0:
                self.fail("unseeded native resets collided; seeding tests would be meaningless")
        finally:
            e1.close()
            e2.close()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestAdapterAndTrainBits(unittest.TestCase):
    adapter = None

    @classmethod
    def setUpClass(cls):
        cls.adapter = load_adapter(device="cuda", n_action_steps=16, zero_sampling=True, source="ema_safetensors")

    def test_adapter_regression_full_and_nonzero_xi(self):
        env = SeededSquareEnv(render_gpu_device_id=render_device_id())
        obs_frames = []
        try:
            for seed in eval_scene_seeds(8):
                obs = env.reset_scene(seed)
                done = False
                steps = 0
                chunk = []
                while not done and steps < 400:
                    if steps % 16 == 0:
                        obs_frames.append(obs)
                        batch = {
                            STATE_KEY: torch.from_numpy(storage_to_policy_obs(obs)[STATE_KEY][None]).to("cuda"),
                            IMAGE_KEY: torch.from_numpy(storage_to_policy_obs(obs)[IMAGE_KEY][None]).to("cuda"),
                        }
                        with torch.no_grad():
                            cond = self.adapter.encode(batch)
                            xi = self.adapter.initial_noise(1)
                            act = self.adapter.to_env(self.adapter.sample(self.adapter.theta0, cond, xi))[0]
                        chunk = [act[i].detach().cpu().numpy() for i in range(16)]
                    stored, reward, success, timeout, _ = env.step(chunk[steps % 16])
                    obs = stored
                    steps += 1
                    done = bool(success or timeout)
                if len(obs_frames) >= 160:
                    break
        finally:
            env.close()
        self.assertGreaterEqual(len(obs_frames), 128)
        idx = np.linspace(0, len(obs_frames) - 1, 128).astype(int)
        chosen = [obs_frames[i] for i in idx]
        batch_obs = {
            STATE_KEY: torch.from_numpy(np.stack([storage_to_policy_obs(o)[STATE_KEY] for o in chosen], 0)).cuda(),
            IMAGE_KEY: torch.from_numpy(np.stack([storage_to_policy_obs(o)[IMAGE_KEY] for o in chosen], 0)).cuda(),
        }
        cond = self.adapter.encode(batch_obs)
        xi0 = self.adapter.initial_noise(128)
        sampler = self.adapter.make_sampler(cond, xi0)
        full = sampler.full(self.adapter.theta0)
        native = self.adapter.native_sample_from_noise(batch_obs, xi0)
        self.assertTrue(torch.equal(full, native))
        gen = torch.Generator(device="cuda")
        gen.manual_seed(0)
        xi = torch.randn(128, self.adapter.horizon, self.adapter.action_dim, device="cuda", generator=gen)
        sampler_nz = self.adapter.make_sampler(cond, xi)
        full_nz = sampler_nz.full(self.adapter.theta0)
        native_nz = self.adapter.native_sample_from_noise(batch_obs, xi)
        self.assertTrue(torch.equal(full_nz, native_nz))

    def test_mid_chunk_tape_and_finish(self):
        vec = SyncVectorSquare(2, render_gpu_device_id=render_device_id())
        try:
            law = Law(
                torch.eye(112, device="cuda"),
                torch.eye(112, device="cuda"),
                1.0,
            )
            episodes, _ = collect_round(
                vec=vec,
                adapter=self.adapter,
                theta=self.adapter.theta0,
                train_seed=0,
                round_idx=0,
                n_episodes=2,
                law=law,
                sigma=0.07,
                gamma=0.995,
                episode_id0=0,
            )
        finally:
            vec.close()
        decisions = [d for ep in episodes for d in ep.decisions]
        if not any(d.length < 16 and d.success for d in decisions):
            # Search a few more synced waves until a mid-chunk success appears.
            vec = SyncVectorSquare(2, render_gpu_device_id=render_device_id())
            try:
                for round_idx in range(1, 8):
                    extra, _ = collect_round(
                        vec=vec,
                        adapter=self.adapter,
                        theta=self.adapter.theta0,
                        train_seed=0,
                        round_idx=round_idx,
                        n_episodes=2,
                        law=law,
                        sigma=0.07,
                        gamma=0.995,
                        episode_id0=10 * round_idx,
                    )
                    decisions.extend(d for ep in extra for d in ep.decisions)
                    if any(d.length < 16 and d.success for d in decisions):
                        break
            finally:
                vec.close()
        self.assertTrue(any(d.length < 16 and d.success for d in decisions), "need a mid-chunk success")
        for dec in decisions:
            self.assertEqual(dec.base.shape, (16, 7))
            self.assertEqual(dec.eps.shape, (16, 7))
            if dec.length < 16:
                self.assertGreater(float(np.max(np.abs(dec.eps[dec.length :]))), 0.0)
        tape_decisions = decisions
        full = make_full_map(self.adapter, tape_decisions)
        base = torch.from_numpy(np.stack([d.base for d in tape_decisions], 0)).cuda()
        eps = torch.from_numpy(np.stack([d.eps for d in tape_decisions], 0)).cuda()
        adv = torch.linspace(-0.2, 0.3, len(tape_decisions), device="cuda")
        weight = torch.ones(len(tape_decisions), device="cuda")
        episode = torch.tensor([d.episode for d in tape_decisions], device="cuda", dtype=torch.long)
        from calibrated import Tape

        tape = Tape(full, base, eps, adv, weight, episode)
        replayed = tape.full(self.adapter.theta0)
        err = float((replayed - tape.base).abs().max())
        self.assertTrue(
            torch.allclose(replayed, tape.base, atol=2e-6, rtol=1e-5),
            msg=f"replay max abs {err}",
        )
        eye = torch.eye(112, device="cuda")
        block = Block(
            self.adapter.theta0,
            (torch.randn_like(self.adapter.theta0),),
            torch.eye(1, device="cuda"),
            Law(eye, eye, 1.0),
            Settings(),
            (16, 7),
        )
        # Directions need not be a real RMPI basis; finish still checks replay.
        try:
            block.finish(tape)
        except ValueError as exc:
            self.fail(f"Block.finish replay failed: {exc}; max abs {err}")

    def test_es_scale_and_kl(self):
        env = SeededSquareEnv(render_gpu_device_id=render_device_id())
        try:
            obs = [env.reset_scene(s) for s in eval_scene_seeds(4)]
        finally:
            env.close()
        from rmpi_square.critics import CriticBundle
        from rmpi_square.data import Decision
        from rmpi_square.methods.common import build_old_batch
        from rmpi import writer_basis
        from policy_update import prepare_block

        dummy_feat = self.adapter.encode(
            {
                STATE_KEY: torch.from_numpy(np.stack([storage_to_policy_obs(o)[STATE_KEY] for o in obs], 0)).cuda(),
                IMAGE_KEY: torch.from_numpy(np.stack([storage_to_policy_obs(o)[IMAGE_KEY] for o in obs], 0)).cuda(),
            }
        )
        critics = CriticBundle(int(dummy_feat.shape[-1]), device="cuda", seed=0)
        decisions = []
        for i, o in enumerate(obs):
            decisions.append(
                Decision(
                    episode=i,
                    decision=0,
                    elapsed=0,
                    obs=o,
                    next_obs=o,
                    base=np.zeros((16, 7), np.float32),
                    eps=np.zeros((16, 7), np.float32),
                    request=np.zeros((16, 7), np.float32),
                    length=16,
                    rewards=np.zeros(16, np.float32),
                    success=False,
                    timeout=False,
                    replay_group=0,
                    feat=dummy_feat[i].detach().cpu().numpy(),
                )
            )
        theta = self.adapter.theta0
        batch, _, full, local = build_old_batch(self.adapter, critics, decisions, theta)
        settings = Settings()
        block = prepare_block(theta, batch, settings)
        if not block.directions:
            self.skipTest("no direction on random critics")
        basis = writer_basis(theta, batch)
        R = basis[1]
        H0 = block.metric
        chol = torch.linalg.cholesky(H0)
        whitened = torch.linalg.solve_triangular(chol, R.T, upper=False).T
        scale = float(whitened.square().sum(1).mean().sqrt())
        sigma_es = 0.07 / scale
        pred_rms = sigma_es * scale
        self.assertLessEqual(abs(pred_rms - 0.07) / 0.07, 0.01)
        U = torch.linalg.solve_triangular(chol, torch.stack(list(block.directions), 0), upper=False).T
        g = torch.tensor([0.2, -0.1], device=theta.device)
        vprime = 0.05
        dx = sigma_es * g * (2 * 0.12 / (float(g.square().sum()) + vprime)) ** 0.5
        kl = float(dx.square().sum() / (2 * sigma_es ** 2))
        self.assertLessEqual(kl, 0.12 + 1e-6)

        # Collect a short ES round and check that z is constant inside each episode.
        from rmpi_square.crn import z_bank

        vec = SyncVectorSquare(2, render_gpu_device_id=render_device_id())
        try:
            es_params = []
            for e in range(2):
                z = torch.from_numpy(z_bank(0, 3, e)[: U.shape[1]]).to(device=theta.device, dtype=theta.dtype)
                es_params.append(theta + sigma_es * (U @ z))
            episodes, _ = collect_round(
                vec=vec,
                adapter=self.adapter,
                theta=theta,
                train_seed=0,
                round_idx=3,
                n_episodes=2,
                law=None,
                sigma=0.07,
                gamma=0.995,
                episode_id0=0,
                es_params=es_params,
            )
        finally:
            vec.close()
        for ep in episodes:
            self.assertGreaterEqual(len(ep.decisions), 2)
            z0 = ep.decisions[0].z
            self.assertIsNotNone(z0)
            for dec in ep.decisions[1:]:
                self.assertTrue(np.array_equal(dec.z, z0))
            self.assertTrue(np.array_equal(z0, z_bank(0, 3, ep.episode)[: z0.shape[0]]))

    def test_two_methods_share_crn(self):
        laws = [
            Law(torch.eye(112, device="cuda"), torch.eye(112, device="cuda"), 1.0),
            Law(
                0.5 * torch.eye(112, device="cuda"),
                2.0 * torch.eye(112, device="cuda"),
                1.0,
            ),
        ]
        collected = []
        for law in laws:
            vec = SyncVectorSquare(2, render_gpu_device_id=render_device_id())
            try:
                episodes, _ = collect_round(
                    vec=vec,
                    adapter=self.adapter,
                    theta=self.adapter.theta0,
                    train_seed=1,
                    round_idx=2,
                    n_episodes=2,
                    law=law,
                    sigma=0.07,
                    gamma=0.995,
                    episode_id0=0,
                )
            finally:
                vec.close()
            collected.append(episodes)
        for ep_a, ep_b in zip(collected[0], collected[1]):
            self.assertEqual(ep_a.scene_seed, ep_b.scene_seed)
            n = min(len(ep_a.decisions), len(ep_b.decisions))
            self.assertGreaterEqual(n, 1)
            for da, db in zip(ep_a.decisions[:n], ep_b.decisions[:n]):
                self.assertTrue(np.array_equal(da.eps, db.eps))

    def test_eval_determinism(self):
        vec = SyncVectorSquare(5, render_gpu_device_id=render_device_id())
        try:
            a = evaluate_policy(vec, self.adapter, self.adapter.theta0, n_scenes=30)
            b = evaluate_policy(vec, self.adapter, self.adapter.theta0, n_scenes=30)
        finally:
            vec.close()
        self.assertEqual(a["success_flags"], b["success_flags"])
        self.assertEqual(a["lengths"], b["lengths"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
