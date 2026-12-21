#!/usr/bin/env python
"""CPU tests for the M3 direction diagnosis probe. Does not start robosuite."""
from __future__ import annotations

import fcntl
import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[1]
FPO = REPO / "third_party" / "fpo-control" / "manipulation_experiments"
DOCS = REPO / "Docs" / "response_matched_policy_improvement"
sys.path[:0] = [str(REPO), str(FPO), str(DOCS), str(REPO / "scripts")]

import m3_direction_probe as probe  # noqa: E402
from rmpi_square.critics import CriticBundle  # noqa: E402
from rmpi_square.data import Decision  # noqa: E402
from rmpi_square.eval import evaluate_policy  # noqa: E402
from rmpi_square.fpo_policy import load_adapter, snapshot_with_theta  # noqa: E402
from rmpi_square.methods.common import make_local_and_full  # noqa: E402

TMP = Path("/tmp/rmpi_m3_r8")
PY = sys.executable
SCRIPT = REPO / "scripts" / "m3_direction_probe.py"
OBS_PATH = REPO / "runs" / "M1" / "obs_rollout.npz"


def _env():
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["WANDB_MODE"] = "disabled"
    env["PYTHONPATH"] = f"{REPO}:{FPO}:{DOCS}"
    env["M3_PROBE_TEST_FAKE_ENV"] = "1"
    env["M3_PROBE_FAKE_HORIZON"] = "32"
    return env


def _dummy_decision(adapter, feat, action, idx=0) -> Decision:
    obs = {
        "observation.state": np.zeros((9,), np.float32),
        "observation.images.agentview": np.zeros((3, 84, 84), np.uint8),
    }
    obs["observation.state"][0] = np.float32(idx) / 10.0
    return Decision(
        episode=0,
        decision=idx,
        elapsed=idx * 16,
        obs=obs,
        next_obs=obs,
        base=np.asarray(action, dtype=np.float32),
        eps=np.zeros((16, 7), np.float32),
        request=np.asarray(action, dtype=np.float32),
        length=16,
        rewards=np.zeros((16,), np.float32),
        success=False,
        timeout=False,
        replay_group=0,
        feat=np.asarray(feat, dtype=np.float32),
    )


def _write_fake_prepare(out: Path, adapter, n_scenes=4, num_envs=2, prep_id="prep-test") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    theta0 = adapter.theta0.detach().cpu()
    critics = CriticBundle(10377, action_dim=112, hidden=512, device="cpu", seed=0)
    probe.save_critics(critics, out / "critics.safetensors")
    rand = torch.randn_like(theta0)
    payload = {
        "theta0": theta0.numpy(),
        "theta_es": (theta0 + 0.01 * rand).numpy(),
        "old_direction": rand.numpy(),
        "new_direction": (rand * 0.5).numpy(),
        "rand_direction": rand.numpy(),
        "d_bar": np.zeros((16, 7), np.float32),
        "kappa_0.05": np.asarray([0.05], np.float64),
        "kappa_0.10": np.asarray([0.10], np.float64),
        "kappa_0.02": np.asarray([0.02], np.float64),
        "step_old_0.05": np.asarray([1e-4], np.float64),
        "step_new_0.05": np.asarray([1e-4], np.float64),
        "step_rand_0.05": np.asarray([1e-4], np.float64),
        "step_old_0.10": np.asarray([2e-4], np.float64),
        "step_new_0.10": np.asarray([2e-4], np.float64),
        "step_rand_0.10": np.asarray([2e-4], np.float64),
        "step_old_0.02": np.asarray([4e-5], np.float64),
        "step_new_0.02": np.asarray([4e-5], np.float64),
        "step_rand_0.02": np.asarray([4e-5], np.float64),
        "old_coef": np.asarray([1.0, 0.0]),
        "new_coef": np.asarray([1.0, 0.0]),
    }
    probe.save_npz(out / "directions.npz", payload)
    # Minimal reference decisions for chi.
    n = 4
    ref = {
        "obs_state": np.zeros((n, 9), np.float32),
        "obs_image": np.zeros((n, 3, 84, 84), np.uint8),
        "next_state": np.zeros((n, 9), np.float32),
        "next_image": np.zeros((n, 3, 84, 84), np.uint8),
        "feat": np.zeros((n, 10377), np.float32),
        "base": np.zeros((n, 16, 7), np.float32),
        "eps": np.zeros((n, 16, 7), np.float32),
        "request": np.zeros((n, 16, 7), np.float32),
        "rewards": np.zeros((n, 16), np.float32),
        "length": np.full((n,), 16, np.int32),
        "elapsed": np.asarray([0, 80, 160, 240], np.int32),
        "success": np.asarray([True, False, True, False]),
        "timeout": np.asarray([False, True, False, True]),
        "episode": np.asarray([0, 0, 1, 1], np.int32),
        "decision": np.asarray([0, 1, 0, 1], np.int32),
        "replay_group": np.arange(n, dtype=np.int32),
        "scene_seed": np.arange(n, dtype=np.int64),
        "episode_success": np.asarray([1, 0], np.int32),
        "episode_length": np.asarray([32, 32], np.int32),
        "episode_scene_seed": np.asarray([1, 2], np.int64),
        "episode_id": np.asarray([0, 1], np.int32),
    }
    probe.save_npz(out / "reference_decisions.npz", ref)
    prep = {
        "prep_id": prep_id,
        "config": str(REPO / "configs" / "m3_dev" / "sigma_0.070.yaml"),
        "seed": 100,
        "n_scenes": n_scenes,
        "num_envs": num_envs,
        "groups": probe.default_group_names(False),
        "restore": {"ok": True},
        "amplitude": {},
        "extras": {},
    }
    probe.atomic_write_json(out / "prepare.json", prep)
    return prep


def _wipe(path: Path) -> None:
    if not path.exists():
        return
    for item in sorted(path.rglob("*"), reverse=True):
        if item.is_file():
            item.unlink()


def _read_until(proc: subprocess.Popen, needle: str, timeout: float) -> str:
    deadline = time.time() + timeout
    buf = ""
    fd = proc.stdout.fileno()
    flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
    while time.time() < deadline:
        ready, _, _ = select.select([proc.stdout], [], [], 0.2)
        if ready:
            chunk = proc.stdout.read()
            if chunk:
                buf += chunk
                if needle in buf:
                    return buf
        if proc.poll() is not None:
            rest = proc.stdout.read() or ""
            buf += rest
            break
    raise AssertionError(f"did not see {needle!r} within {timeout}s; output={buf[-2000:]}")


def _drain(proc: subprocess.Popen, bucket: list[str]) -> None:
    bucket.append(proc.stdout.read() or "")


class AdapterTests(unittest.TestCase):
    adapter = None

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.adapter = load_adapter(device="cpu", n_action_steps=16, zero_sampling=True, source="ema_safetensors")

    def test_01_diagnosis_table(self):
        rows = probe.reproduce_diagnosis_table(self.adapter, OBS_PATH)
        expected = {
            "y_first": (0.550, 0.686),
            "y_second": (0.432, 0.671),
            "centered_first": (0.414, 0.517),
            "centered_second": (0.493, 0.507),
            "rotated_first": (0.260, 0.435),
            "rotated_second": (0.386, 0.407),
        }
        for key, (old, new) in expected.items():
            self.assertLessEqual(abs(rows[key]["old"] - old), 0.002, msg=f"{key} old {rows[key]}")
            self.assertLessEqual(abs(rows[key]["new"] - new), 0.002, msg=f"{key} new {rows[key]}")

    def test_02_constant_target_falls_back(self):
        data = np.load(OBS_PATH)
        idx = np.arange(8)
        feats = []
        actions = []
        obs = {
            "observation.state": torch.from_numpy(np.asarray(data["observation.state"][idx])),
            "observation.images.agentview": torch.from_numpy(np.asarray(data["observation.images.agentview"][idx])),
        }
        cond = self.adapter.encode(obs)
        xi = self.adapter.initial_noise(len(idx))
        with torch.no_grad():
            y = self.adapter.sample(self.adapter.theta0, cond, xi)
        decisions = probe._obs_decisions_from_m1(
            self.adapter,
            data["observation.state"],
            data["observation.images.agentview"],
            cond.detach().cpu().numpy(),
            y.detach().cpu().numpy(),
            idx,
        )
        full, local, base, cond_b = make_local_and_full(self.adapter, decisions, self.adapter.theta0)
        del full, base
        target = y.mean(dim=0, keepdim=True).expand_as(y).contiguous()
        old_second = torch.randn_like(self.adapter.theta0)
        p_c, info = probe.build_new_second_column(
            self.adapter, self.adapter.theta0, local, target, cond_b, old_second
        )
        self.assertTrue(info["fallback"])
        self.assertTrue(torch.equal(p_c.cpu(), old_second.cpu()))

    def test_03_new_column_constraint(self):
        data = np.load(OBS_PATH)
        idx = np.arange(8)
        obs = {
            "observation.state": torch.from_numpy(np.asarray(data["observation.state"][idx])),
            "observation.images.agentview": torch.from_numpy(np.asarray(data["observation.images.agentview"][idx])),
        }
        cond = self.adapter.encode(obs)
        xi = self.adapter.initial_noise(len(idx))
        with torch.no_grad():
            y = self.adapter.sample(self.adapter.theta0, cond, xi)
        decisions = probe._obs_decisions_from_m1(
            self.adapter,
            data["observation.state"],
            data["observation.images.agentview"],
            cond.detach().cpu().numpy(),
            y.detach().cpu().numpy(),
            idx,
        )
        _, local, _, cond_b = make_local_and_full(self.adapter, decisions, self.adapter.theta0)
        target = y - y.mean(dim=0, keepdim=True)
        old_second = torch.zeros_like(self.adapter.theta0)
        p_c, info = probe.build_new_second_column(
            self.adapter, self.adapter.theta0, local, target, cond_b, old_second
        )
        self.assertFalse(info["fallback"])
        hidden = probe.collect_mlp6_inputs(self.adapter, self.adapter.theta0, cond_b)
        ones = torch.ones(hidden.shape[0], hidden.shape[1], 1)
        h = torch.cat([hidden, ones], dim=-1).reshape(-1, 1025)
        m = h.mean(dim=0).to(dtype=p_c.dtype)
        residual = probe.pack_head_matrix(p_c).double() @ m.double()
        self.assertLess(float(residual.norm()), 1e-5)

    def test_04_sim_loop_matches_evaluate_policy(self):
        os.environ["M3_PROBE_TEST_FAKE_ENV"] = "1"
        os.environ["M3_PROBE_FAKE_HORIZON"] = "32"
        vec_a = probe.FakeVectorSquare(2, horizon=32)
        vec_b = probe.FakeVectorSquare(2, horizon=32)
        seeds = [50_000_000 + k for k in range(4)]
        critics = CriticBundle(10377, device="cpu", seed=0)
        directions = {"kappa_0.05": 0.0}
        got = probe.simulate_group(
            vec=vec_a,
            adapter=self.adapter,
            critics=critics,
            group_name="start",
            seeds=seeds,
            theta0=self.adapter.theta0,
            theta_es=self.adapter.theta0,
            directions=directions,
            d_bar=torch.zeros(16, 7),
            max_steps=400,
            chunk=16,
        )
        with patch("rmpi_square.eval.eval_scene_seeds", return_value=seeds):
            ref = evaluate_policy(vec_b, self.adapter, self.adapter.theta0, n_scenes=4, max_steps=400, chunk=16)
        self.assertEqual(got["success_flags"], ref["success_flags"])
        self.assertEqual(got["lengths"], ref["lengths"])
        vec_a.close()
        vec_b.close()

    def test_05_amplitude_matching(self):
        data = np.load(OBS_PATH)
        idx = np.arange(4)
        obs = {
            "observation.state": torch.from_numpy(np.asarray(data["observation.state"][idx])),
            "observation.images.agentview": torch.from_numpy(np.asarray(data["observation.images.agentview"][idx])),
        }
        cond = self.adapter.encode(obs)
        xi = self.adapter.initial_noise(len(idx))
        with torch.no_grad():
            y = self.adapter.sample(self.adapter.theta0, cond, xi)
        decisions = probe._obs_decisions_from_m1(
            self.adapter,
            data["observation.state"],
            data["observation.images.agentview"],
            cond.detach().cpu().numpy(),
            y.detach().cpu().numpy(),
            idx,
        )
        theta0 = self.adapter.theta0
        direction = torch.randn_like(theta0)
        direction = direction / direction.norm()
        base = probe.sample_theta_actions(self.adapter, theta0, decisions)

        def measure_pair(step):
            pos = probe.sample_theta_actions(self.adapter, theta0 + float(step) * direction, decisions)
            neg = probe.sample_theta_actions(self.adapter, theta0 - float(step) * direction, decisions)
            return probe.rms_tensor(pos - base), probe.rms_tensor(neg - base)

        matched = probe.match_parameter_step(measure_pair, 0.05)
        self.assertLessEqual(abs(matched["rms_mix"] - 0.05) / 0.05, 1e-3)
        pos = probe.sample_theta_actions(self.adapter, theta0 + matched["step"] * direction, decisions)
        neg = probe.sample_theta_actions(self.adapter, theta0 - matched["step"] * direction, decisions)
        cosine = probe.cosine_np((pos - base).cpu().numpy(), (neg - base).cpu().numpy())
        self.assertLess(cosine, 0.0)

        converted = [
            {
                "observation.state": obs["observation.state"][i].numpy(),
                "observation.images.agentview": obs["observation.images.agentview"][i].numpy(),
            }
            for i in range(len(idx))
        ]
        critics = CriticBundle(int(cond.shape[-1]), action_dim=112, hidden=512, device="cpu", seed=1)
        directions = {"kappa_0.05": 1.25}
        kwargs = dict(
            adapter=self.adapter,
            critics=critics,
            theta0=self.adapter.theta0,
            theta_es=self.adapter.theta0,
            directions=directions,
            d_bar=torch.zeros(16, 7),
        )
        pos_group = probe.parse_group_name("dq_pos_0.05")
        neg_group = probe.parse_group_name("dq_neg_0.05")
        mu_one, mu0_one = probe.compute_group_requests(group=pos_group, obs_active=[converted[1]], **kwargs)
        mu_batch, mu0_batch = probe.compute_group_requests(group=pos_group, obs_active=converted, **kwargs)
        mu_other, mu0_other = probe.compute_group_requests(
            group=pos_group,
            obs_active=[converted[1], converted[3], converted[0]],
            **kwargs,
        )
        disp_one = (mu_one - mu0_one)[0]
        self.assertTrue(torch.allclose(disp_one, (mu_batch - mu0_batch)[1], atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(disp_one, (mu_other - mu0_other)[0], atol=1e-5, rtol=1e-5))
        mu_neg, mu0_neg = probe.compute_group_requests(group=neg_group, obs_active=converted, **kwargs)
        self.assertTrue(torch.allclose(mu_batch - mu0_batch, -(mu_neg - mu0_neg), atol=1e-5, rtol=1e-5))

    def test_06_es_offset_and_checkpoint_checks(self):
        obs = {
            "observation.state": torch.zeros(2, 9),
            "observation.images.agentview": torch.zeros(2, 3, 84, 84),
        }
        converted = [
            {"observation.state": obs["observation.state"][i].numpy(), "observation.images.agentview": obs["observation.images.agentview"][i].numpy()}
            for i in range(2)
        ]
        d_bar = torch.linspace(-0.1, 0.1, 16 * 7).reshape(16, 7)
        critics = CriticBundle(10377, device="cpu", seed=1)
        mu_off, mu0 = probe.compute_group_requests(
            adapter=self.adapter,
            critics=critics,
            group=probe.parse_group_name("es_offset"),
            obs_active=converted,
            theta0=self.adapter.theta0,
            theta_es=self.adapter.theta0,
            directions={},
            d_bar=d_bar,
        )
        self.assertTrue(torch.allclose(mu_off, mu0 + d_bar, atol=1e-6))
        theta_es = self.adapter.theta0 + 0.001
        mu_minus, _ = probe.compute_group_requests(
            adapter=self.adapter,
            critics=critics,
            group=probe.parse_group_name("es_minus_offset"),
            obs_active=converted,
            theta0=self.adapter.theta0,
            theta_es=theta_es,
            directions={},
            d_bar=d_bar,
        )
        cond = self.adapter.encode(obs)
        xi = self.adapter.initial_noise(2)
        with torch.no_grad():
            mu_es = self.adapter.sample(theta_es, cond, xi)
        self.assertTrue(torch.allclose(mu_minus, mu_es - d_bar, atol=1e-5))

        ckpt = probe.DEFAULT_ES_CKPT
        with self.assertRaises(probe.ProbeError):
            probe.load_es_theta(self.adapter, ckpt, "0" * 64)
        TMP.mkdir(parents=True, exist_ok=True)
        bad = TMP / "bad_es.safetensors"
        state = snapshot_with_theta(self.adapter, self.adapter.theta0)
        key = next(k for k in state if "mlp.6" not in k)
        state[key] = state[key] + 1
        save_file({k: v.contiguous() for k, v in state.items()}, str(bad))
        with self.assertRaises(probe.ProbeError):
            probe.load_es_theta(self.adapter, bad, None)


class StatsAndProtocolTests(unittest.TestCase):
    def test_07_paired_stats_identities_bootstrap_missing(self):
        rng = np.random.default_rng(0)
        n = 400
        y0 = (rng.random(n) < 0.4).astype(np.float64)
        yp = (rng.random(n) < 0.5).astype(np.float64)
        yn = (rng.random(n) < 0.3).astype(np.float64)
        dplus = yp - y0
        dminus = yn - y0
        dodd = (yp - yn) / 2.0
        deven = (yp + yn) / 2.0 - y0
        self.assertAlmostEqual(float(dodd.mean()), 0.5 * (float(dplus.mean()) - float(dminus.mean())), places=12)
        self.assertAlmostEqual(float(deven.mean()), 0.5 * (float(dplus.mean()) + float(dminus.mean())), places=12)
        boot = np.random.default_rng(probe.BOOTSTRAP_SEED).integers(0, n, size=(probe.BOOTSTRAP_N, n))
        s1 = probe.paired_stats(dplus, boot)
        s2 = probe.paired_stats(dplus, boot)
        self.assertEqual(s1["bootstrap_low"], s2["bootstrap_low"])
        self.assertAlmostEqual(s1["mean"], float(dplus.mean()), places=12)
        self.assertLess(abs(s1["bootstrap_high"] - s1["bootstrap_low"]) / 2.0 - s1["normal_halfwidth"], 0.03)

        out = TMP / "report_missing"
        if out.exists():
            for p in out.rglob("*"):
                if p.is_file():
                    p.unlink()
        out.mkdir(parents=True, exist_ok=True)
        prep = {
            "prep_id": "abc",
            "n_scenes": 4,
            "groups": probe.default_group_names(False),
            "restore": {},
            "amplitude": {},
            "extras": {},
        }
        probe.atomic_write_json(out / "prepare.json", prep)
        (out / "groups").mkdir(exist_ok=True)
        start = {
            "prep_id": "abc",
            "complete": True,
            "n": 4,
            "successes": 2,
            "success_flags": [1, 0, 1, 0],
            "lengths": [10, 40, 12, 40],
            "closed_loop_rms": 0.0,
            "osc_overflow_rate": 0.0,
            "gripper_sign_flip_rate": 0.0,
        }
        probe.atomic_write_json(out / "groups" / "start.json", start)
        report = probe.write_report(out)
        self.assertIn("es_final", report["missing_groups"])
        md = (out / "report.md").read_text()
        self.assertIn("未完成的组", md)
        self.assertIn("缺失，未完成", md)
        self.assertFalse(any("0.02" in name for name in report.get("paired_directions") or {}))
        self.assertFalse(any("0.02" in name for name in report.get("direction_effects") or {}))
        self.assertNotIn("0.02", md)

    def test_09_chi_hand_and_checkpoint_order(self):
        disp = np.zeros((4, 16, 7), dtype=np.float64)
        disp[0] = 1.0
        disp[1] = 1.0
        disp[2] = -1.0
        disp[3] = 3.0
        stats = probe.chi_from_displacements(disp)
        mean = disp.reshape(4, -1).mean(0)
        energy = np.mean(np.sum(disp.reshape(4, -1) ** 2, axis=1))
        self.assertAlmostEqual(stats["chi"], float(np.dot(mean, mean) / energy), places=12)
        explained = probe.explained_by_global_mean(disp[:2], mean.reshape(16, 7))
        arr = disp[:2].reshape(2, -1)
        expect = 1.0 - np.sum((arr - mean) ** 2) / np.sum(arr ** 2)
        self.assertAlmostEqual(explained, float(expect), places=12)

        job = TMP / "ckpt_order"
        job.mkdir(parents=True, exist_ok=True)
        for step in (9, 100, 20):
            (job / f"theta_step_{step}.safetensors").write_bytes(b"x")
        last = probe.last_checkpoint(job)
        self.assertEqual(last.name, "theta_step_100.safetensors")

    def test_10_launch_guard(self):
        proc = subprocess.Popen(
            [PY, "-c", "import time; time.sleep(30)", "rmpi_square.train"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            time.sleep(0.2)
            found = probe.own_training_processes()
            self.assertTrue(any(pid == proc.pid for pid, _ in found))
            run = subprocess.run(
                [PY, "-B", str(SCRIPT), "prepare", "--device", "cpu", "--out", str(TMP / "guard_out")],
                cwd=str(REPO),
                capture_output=True,
                text=True,
                env=_env(),
                timeout=30,
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("训练", run.stdout + run.stderr)
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    def test_11_restore_repeat_and_confirm(self):
        actual = {
            "warmup": [
                {"successes": 17, "env_steps": 9044},
                {"successes": 12, "env_steps": 19205},
                {"successes": 11, "env_steps": 29456},
            ],
            "round3": {
                "q_loss": 5.50575914530782e-05,
                "v_loss": 5.2077448344789445e-05,
                "trace_ratio": 0.09204297624847667,
                "direction_diag": [
                    {"j_last_over_j": 0.12735914685238933, "cosine": 0.6971395611763},
                    {"j_last_over_j": 0.11609737799029403, "cosine": 0.7876259684562683},
                ],
            },
        }
        expected = probe.restore_rows_from_metrics(probe.DEFAULT_RESTORE_METRICS)
        ok = probe.compare_restore(actual, expected)
        self.assertTrue(ok["ok"], msg=ok)
        bad = json.loads(json.dumps(actual))
        bad["warmup"][0]["successes"] = 16
        self.assertFalse(probe.compare_restore(bad, expected)["ok"])
        bad = json.loads(json.dumps(actual))
        bad["round3"]["q_loss"] *= 1.01
        self.assertFalse(probe.compare_restore(bad, expected)["ok"])

        out = TMP / "repeat_report"
        out.mkdir(parents=True, exist_ok=True)
        (out / "groups").mkdir(exist_ok=True)
        prep = {
            "prep_id": "r1",
            "n_scenes": 4,
            "groups": ["start", "start_repeat"],
            "restore": {},
            "amplitude": {},
            "extras": {},
        }
        probe.atomic_write_json(out / "prepare.json", prep)
        probe.atomic_write_json(
            out / "groups" / "start.json",
            {
                "prep_id": "r1",
                "complete": True,
                "n": 4,
                "successes": 2,
                "success_flags": [1, 0, 1, 0],
                "lengths": [10, 20, 30, 40],
            },
        )
        probe.atomic_write_json(
            out / "groups" / "start_repeat.json",
            {
                "prep_id": "r1",
                "complete": True,
                "n": 4,
                "successes": 1,
                "success_flags": [1, 1, 1, 0],
                "lengths": [10, 20, 30, 40],
            },
        )
        probe.write_report(out)
        md = (out / "report.md").read_text().splitlines()
        self.assertTrue(any("起点重现核对" in line and "不一致" in line for line in md[:6]))

        # confirm results live in a subdirectory and are not read as main.
        confirm = out / "confirm" / "groups"
        confirm.mkdir(parents=True, exist_ok=True)
        probe.atomic_write_json(
            confirm / "start.json",
            {
                "prep_id": "r1",
                "complete": True,
                "n": 4,
                "successes": 4,
                "success_flags": [1, 1, 1, 1],
                "lengths": [1, 1, 1, 1],
                "scene_set": "confirm",
            },
        )
        main_report = probe.write_report(out, scene_set="main")
        self.assertEqual(main_report["groups"]["start"]["successes"], 2)
        confirm_report = probe.write_report(out, scene_set="confirm")
        self.assertEqual(confirm_report["groups"]["start"]["successes"], 4)

        parser = probe.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["prepare", "--skip-restore"])


class WorkerAndE2ETests(unittest.TestCase):
    adapter = None

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.adapter = load_adapter(device="cpu", n_action_steps=16, zero_sampling=True, source="ema_safetensors")

    def test_08_two_workers_kill_and_prepid(self):
        out = TMP / "workers"
        _wipe(out)
        prep = _write_fake_prepare(out, self.adapter, n_scenes=4, num_envs=2, prep_id="live-prep")
        # Stale result with wrong prep_id must not count as complete.
        (out / "groups").mkdir(exist_ok=True)
        probe.atomic_write_json(
            out / "groups" / "start.json",
            {"prep_id": "old-prep", "complete": True, "n": 4, "successes": 0, "success_flags": [0, 0, 0, 0], "lengths": [1, 1, 1, 1]},
        )
        self.assertFalse(probe.result_is_complete(out / "groups" / "start.json", prep["prep_id"]))

        env = _env()
        env["M3_PROBE_FAKE_HORIZON"] = "96"
        cmd = [PY, "-B", str(SCRIPT), "worker", "--out", str(out), "--device", "cpu", "--allow-busy"]
        p1 = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        p2 = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log1 = _read_until(p1, "running group", timeout=60)
        running = None
        for line in log1.splitlines():
            if line.startswith("running group "):
                running = line.split()[2]
                break
        self.assertIsNotNone(running)
        self.assertFalse(probe.result_is_complete(out / "groups" / f"{running}.json", prep["prep_id"]))
        os.kill(p1.pid, signal.SIGKILL)
        p1.wait(timeout=10)
        log2_box: list[str] = []
        t2 = threading.Thread(target=_drain, args=(p2, log2_box), daemon=True)
        t2.start()
        rc2 = p2.wait(timeout=300)
        t2.join(timeout=10)
        out2 = log2_box[0] if log2_box else ""
        self.assertEqual(rc2, 0, msg=out2[-2000:])
        done = []
        for name in prep["groups"]:
            path = out / "groups" / f"{name}.json"
            self.assertTrue(probe.result_is_complete(path, prep["prep_id"]), msg=name)
            done.append(name)
        self.assertEqual(sorted(done), sorted(prep["groups"]))
        self.assertEqual(len(done), 21)
        self.assertIn(f"running group {running}", out2)

    def test_13_idle_worker_waits_without_timeout(self):
        self.assertEqual(probe.GROUP_IDLE_WAIT_S, 5.0)
        out = TMP / "idle_wait"
        _wipe(out)
        prep = _write_fake_prepare(out, self.adapter, n_scenes=2, num_envs=2, prep_id="idle-prep")
        (out / "groups").mkdir(exist_ok=True)
        (out / "locks").mkdir(exist_ok=True)
        last = prep["groups"][-1]
        for name in prep["groups"][:-1]:
            n = 2
            probe.atomic_write_json(
                out / "groups" / f"{name}.json",
                {
                    "prep_id": prep["prep_id"],
                    "complete": True,
                    "n": n,
                    "successes": 0,
                    "success_flags": [0] * n,
                    "lengths": [1] * n,
                    "closed_loop_rms": 0.0,
                    "osc_overflow_rate": 0.0,
                    "gripper_sign_flip_rate": 0.0,
                },
            )
        lock_path = out / "locks" / f"{last}.lock"
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX)
        env = _env()
        cmd = [PY, "-B", str(SCRIPT), "worker", "--out", str(out), "--device", "cpu", "--allow-busy"]
        proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            time.sleep(65.0)
            self.assertIsNone(proc.poll(), msg="idle worker exited while the last group lock was held")
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
            fd = None
            rc = proc.wait(timeout=180)
            output = proc.stdout.read() if proc.stdout else ""
            self.assertEqual(rc, 0, msg=output[-2000:])
            self.assertTrue(probe.result_is_complete(out / "groups" / f"{last}.json", prep["prep_id"]))
        finally:
            if fd is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                os.close(fd)
            if proc.poll() is None:
                os.kill(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)

    def test_14_prepare_failed_flag(self):
        os.environ["M3_PROBE_TEST_FAKE_ENV"] = "1"
        os.environ["M3_PROBE_FAKE_HORIZON"] = "32"

        out_load = TMP / "prepare_fail_load"
        _wipe(out_load)
        with patch.object(probe, "load_adapter", side_effect=RuntimeError("load failed")):
            with self.assertRaises(RuntimeError):
                probe.prepare_run(out=out_load, device="cpu", n_scenes=2, check_restore=False)
        self.assertTrue((out_load / "prepare.failed").is_file())
        self.assertFalse((out_load / "prepare.json").is_file())
        failed = json.loads((out_load / "prepare.failed").read_text())
        self.assertEqual(failed["reason"], "RuntimeError")

        out_env = TMP / "prepare_fail_env"
        _wipe(out_env)
        with patch.object(probe, "make_vector_env", side_effect=RuntimeError("env failed")):
            with self.assertRaises(RuntimeError):
                probe.prepare_run(out=out_env, device="cpu", n_scenes=2, check_restore=False)
        self.assertTrue((out_env / "prepare.failed").is_file())
        self.assertFalse((out_env / "prepare.json").is_file())

        out_int = TMP / "prepare_fail_interrupt"
        _wipe(out_int)

        def _interrupt(*_args, **_kwargs):
            raise SystemExit(130)

        with patch.object(probe, "collect_round", side_effect=_interrupt):
            with self.assertRaises(SystemExit):
                probe.prepare_run(
                    out=out_int,
                    device="cpu",
                    n_scenes=2,
                    warmup_rounds=1,
                    n_episodes=2,
                    num_envs=2,
                    critic_steps=2,
                    n_old=2,
                    ref_episodes=2,
                    check_restore=False,
                )
        self.assertTrue((out_int / "prepare.failed").is_file())
        self.assertFalse((out_int / "prepare.json").is_file())
        interrupted = json.loads((out_int / "prepare.failed").read_text())
        self.assertEqual(interrupted["reason"], "SystemExit")

        wait_out = TMP / "prepare_fail_wait"
        _wipe(wait_out)
        wait_out.mkdir(parents=True, exist_ok=True)
        probe.atomic_write_json(wait_out / "prepare.failed", {"reason": "RuntimeError", "message": "boom"})
        run = subprocess.run(
            [PY, "-B", str(SCRIPT), "worker", "--out", str(wait_out), "--device", "cpu", "--allow-busy"],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            env=_env(),
            timeout=30,
        )
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("prepare failed", run.stdout + run.stderr)

    def test_15_print_tmux(self):
        run = subprocess.run(
            [PY, "-B", str(SCRIPT), "--print-tmux"],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            env=_env(),
            timeout=60,
        )
        self.assertEqual(run.returncode, 0, msg=run.stderr[-2000:])
        text = run.stdout
        out = str((REPO / "runs" / "M3" / "diagnosis" / "r1").resolve())
        self.assertIn(f"mkdir -p {REPO / 'runs' / 'M3' / 'logs'} {out}", text)
        self.assertIn(f"rm -f {out}/prepare.failed", text)
        self.assertNotIn("rm -f " + out + "/prepare.json", text)
        tmux_lines = [line for line in text.splitlines() if line.startswith("tmux ")]
        self.assertEqual(len(tmux_lines), 4)
        first = tmux_lines[0]
        self.assertIn(f"test -f {out}/prepare.json", first)
        self.assertIn("prepare --out", first)
        self.assertIn("chi --out", first)
        self.assertIn("worker --out", first)
        self.assertIn("{ ", first)
        chi_at = first.find("chi --out")
        worker_at = first.find("worker --out")
        self.assertGreater(worker_at, chi_at)
        between = first[chi_at:worker_at]
        self.assertIn(";", between)
        self.assertNotIn("&&", between)
        redirect_at = first.rfind(">>")
        self.assertGreater(redirect_at, worker_at)
        self.assertIn("2>&1", first[redirect_at:])
        wrap_at = first.find("{ { test -f")
        self.assertGreaterEqual(wrap_at, 0)
        self.assertLess(wrap_at, redirect_at)
        for line in tmux_lines[1:]:
            self.assertIn("worker --out", line)
            self.assertNotIn("prepare --out", line)
            self.assertNotIn("chi --out", line)
            self.assertIn(">>", line)
            self.assertIn("2>&1", line)

    def test_12_end_to_end(self):
        out = TMP / "e2e"
        if out.exists():
            for p in sorted(out.rglob("*"), reverse=True):
                if p.is_file():
                    p.unlink()
        os.environ["M3_PROBE_TEST_FAKE_ENV"] = "1"
        os.environ["M3_PROBE_FAKE_HORIZON"] = "32"
        # First collect once with restore disabled so we can write matching test logs.
        preview = TMP / "e2e_preview"
        if preview.exists():
            for p in sorted(preview.rglob("*"), reverse=True):
                if p.is_file():
                    p.unlink()
        probe.prepare_run(
            out=preview,
            device="cpu",
            n_scenes=2,
            warmup_rounds=1,
            n_episodes=2,
            num_envs=2,
            critic_steps=2,
            n_old=2,
            ref_episodes=2,
            check_restore=False,
            es_sha256=probe.DEFAULT_ES_SHA256,
        )
        actual = json.loads((preview / "prepare.json").read_text())["restore"]["actual"]
        metrics = TMP / "e2e_metrics.jsonl"
        with metrics.open("w") as handle:
            for row in actual["warmup"]:
                handle.write(json.dumps({"phase": "warmup", "round": row["round"], **row}) + "\n")
            handle.write(json.dumps({"phase": "train", "round": 3, **actual["round3"]}) + "\n")
        probe.prepare_run(
            out=out,
            device="cpu",
            n_scenes=2,
            restore_metrics_path=metrics,
            warmup_rounds=1,
            n_episodes=2,
            num_envs=2,
            critic_steps=2,
            n_old=2,
            ref_episodes=2,
            check_restore=True,
        )
        probe.worker_run(out=out, device="cpu", groups=["start", "start_repeat", "es_final"], scene_set="main", wait=False)
        # chi on a tiny fake phase1 tree
        phase1 = TMP / "e2e_phase1" / "sigma_x" / "job_ok"
        phase1.mkdir(parents=True, exist_ok=True)
        (phase1 / "summary.json").write_text("{}")
        save_file(
            {k: v.contiguous() for k, v in snapshot_with_theta(self.adapter, self.adapter.theta0).items()},
            str(phase1 / "theta_step_3.safetensors"),
        )
        save_file(
            {k: v.contiguous() for k, v in snapshot_with_theta(self.adapter, self.adapter.theta0).items()},
            str(phase1 / "theta_step_12.safetensors"),
        )
        skipped = TMP / "e2e_phase1" / "sigma_x" / "job_skip"
        skipped.mkdir(parents=True, exist_ok=True)
        chi = probe.chi_run(out=out, device="cpu", phase1_root=TMP / "e2e_phase1")
        self.assertIn("sigma_x/job_skip", chi["skipped_no_summary"])
        self.assertEqual(chi["jobs"][0]["step"], 12)
        report = probe.write_report(out)
        self.assertIn("start", report["groups"])
        self.assertTrue((out / "report.md").is_file())
        self.assertFalse(any("0.02" in name for name in report.get("paired_directions") or {}))
        md = (out / "report.md").read_text()
        self.assertFalse(any(line.startswith("### ") and "0.02" in line for line in md.splitlines()))


if __name__ == "__main__":
    TMP.mkdir(parents=True, exist_ok=True)
    unittest.main()
