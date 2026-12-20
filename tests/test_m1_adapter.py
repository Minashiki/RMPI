#!/usr/bin/env python
"""M1 consistency checks for the Square FPO sampler adapter."""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import robosuite
import torch

REPO = Path(__file__).resolve().parents[1]
FPO = REPO / "third_party" / "fpo-control" / "manipulation_experiments"
DOCS = REPO / "Docs" / "response_matched_policy_improvement"
sys.path[:0] = [str(REPO), str(FPO), str(DOCS)]

from rmpi import response, vjp  # noqa: E402
from rmpi_square.fpo_policy import LAST_LAYER_NAMES, load_adapter  # noqa: E402
from sampler_adapter import functional_parameters  # noqa: E402
from src.dexmg_env import RobosuiteGymWrapper  # noqa: E402

OBS_PATH = REPO / "runs" / "M1" / "obs_rollout.npz"
RESULT_PATH = Path(os.environ.get("M1_ADAPTER_RESULT", str(REPO / "runs" / "M2" / "regression" / "consistency.json")))
CKPT = REPO / "checkpoints" / "fpo" / "trc7rbt0_step_110000"

_SEED = {"value": None}
_ORIG_MAKE = robosuite.make


def _seeded_make(*args, **kwargs):
    if _SEED["value"] is not None:
        kwargs["seed"] = _SEED["value"]
    return _ORIG_MAKE(*args, **kwargs)


robosuite.make = _seeded_make


def _obs_batch(data, device, n=None, dtype=None):
    sl = slice(None if n is None else n)
    obs = {
        "observation.state": torch.from_numpy(np.asarray(data["observation.state"][sl])).to(device),
        "observation.images.agentview": torch.from_numpy(
            np.asarray(data["observation.images.agentview"][sl])
        ).to(device),
    }
    if dtype is not None:
        obs = {k: v.to(dtype) for k, v in obs.items()}
    return obs


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(b.norm().clamp_min(1e-12))
    return float((a - b).norm() / denom)


def _rms(x: torch.Tensor) -> float:
    return float(x.pow(2).mean().sqrt())


class M1AdapterTests(unittest.TestCase):
    adapter = None
    obs_np = None
    snapshot = None
    report: dict = {}

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required")
        if not OBS_PATH.exists():
            raise unittest.SkipTest(f"missing observations {OBS_PATH}")
        cls.adapter = load_adapter(CKPT, device="cuda", n_action_steps=16, zero_sampling=True)
        cls.obs_np = np.load(OBS_PATH)
        if cls.obs_np["observation.state"].shape[0] < 256:
            raise AssertionError("need at least 256 real observations")
        cls.snapshot = cls.adapter.snapshot_state_dict()
        cls.report = {
            "p": cls.adapter.p,
            "param_names": list(LAST_LAYER_NAMES),
            "D": cls.adapter.D,
            "n_obs": int(cls.obs_np["observation.state"].shape[0]),
            "horizon": cls.adapter.horizon,
            "n_action_steps": cls.adapter.n_action_steps,
            "action_dim": cls.adapter.action_dim,
        }

    @classmethod
    def tearDownClass(cls):
        robosuite.make = _ORIG_MAKE
        RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULT_PATH.write_text(json.dumps(cls.report, indent=2))

    def _fp64_bundle(self, n=8):
        """Encode in fp32, then run the velocity net / Euler map in fp64.

        CUDA SDPA does not support float64, so the frozen ViT stays in fp32.
        The trainable last layer and the sampler live in fp64.
        """
        ad64 = load_adapter(CKPT, device="cuda", n_action_steps=16, zero_sampling=True)
        obs = _obs_batch(self.obs_np, ad64.device, n=n)
        cond = ad64.encode(obs).to(torch.float64)
        xi = ad64.initial_noise(n).to(torch.float64)
        ad64.policy.model.double()
        ad64.model = ad64.policy.model
        ad64.model.eval()
        ad64.dtype = torch.float64
        ad64.theta0, ad64._call_model = functional_parameters(ad64.model, LAST_LAYER_NAMES)
        ad64.theta0 = ad64.theta0.to(device=ad64.device, dtype=torch.float64)
        sampler = ad64.make_sampler(cond, xi)
        return ad64, sampler

    def test_01_zero_update_match(self):
        ad = self.adapter
        obs = _obs_batch(self.obs_np, ad.device)
        n = obs["observation.state"].shape[0]
        cond = ad.encode(obs)
        xi = ad.initial_noise(n)
        a = ad.sample(ad.theta0, cond, xi)
        native = ad.native_sample_from_noise(obs, xi)
        max_norm = float((a - native).abs().max())
        env_a = ad.to_env(a)
        with torch.no_grad():
            env_native, _ = ad.policy.predict_action_chunk(obs, zero_sampling=True, sde_sampling=False)
        max_env = float((env_a - env_native).abs().max())
        pred = ad.native_normalized_chunk(obs, xi, zero_sampling=True)
        max_pred = float((a - pred).abs().max())
        self.report["zero_update"] = {
            "n": n,
            "max_abs_norm": max_norm,
            "max_abs_env": max_env,
            "max_abs_vs_inverted_native": max_pred,
            "threshold": 1e-5,
        }
        self.assertLessEqual(max_norm, 1e-5)
        self.assertLessEqual(max_env, 1e-5)

    def _make_env(self, seed: int):
        _SEED["value"] = int(seed)
        return RobosuiteGymWrapper(
            env_name="Square",
            camera_size=84,
            expected_image_keys=["agentview"],
            render_gpu_device_id=1,
            video_key="agentview",
        )

    def _rollout(self, kind: str, seed: int):
        ad = self.adapter
        env = self._make_env(seed)
        try:
            obs, _ = env.reset()
            policy = ad.policy
            policy.init_action_buffers(1)
            policy.reset()
            actions = []
            done = False
            success = False
            steps = 0
            adapter_buffers: list[np.ndarray] = []
            same_obs_max = 0.0
            while not done and steps < env.horizon:
                batch = {
                    "observation.state": torch.from_numpy(obs["observation.state"][None]).to(ad.device),
                    "observation.images.agentview": torch.from_numpy(
                        obs["observation.images.agentview"][None]
                    ).to(ad.device),
                }
                with torch.inference_mode():
                    native_act, _ = policy.select_action(batch, zero_sampling=True)
                native_np = native_act[0].detach().cpu().numpy()
                if kind == "native":
                    act_np = native_np
                else:
                    if not adapter_buffers:
                        cond = ad.encode(batch)
                        xi = ad.initial_noise(1)
                        chunk = ad.to_env(ad.sample(ad.theta0, cond, xi))[0, : ad.n_action_steps]
                        adapter_buffers = [chunk[i].detach().cpu().numpy() for i in range(chunk.shape[0])]
                    act_np = adapter_buffers.pop(0)
                    same_obs_max = max(same_obs_max, float(np.max(np.abs(act_np - native_np))))
                actions.append(np.asarray(act_np, dtype=np.float32).copy())
                obs, rew, term, trunc, info = env.step(act_np)
                steps += 1
                done = bool(term or trunc)
                success = bool(rew == 1.0) or bool(info.get("success", False))
            return np.stack(actions, 0), success, steps, same_obs_max
        finally:
            env.close()

    def test_02_closed_loop(self):
        seeds = list(range(10))
        native_repeat = []
        pair = []
        for seed in seeds:
            a1, s1, n1, _ = self._rollout("native", seed)
            a2, s2, n2, _ = self._rollout("native", seed)
            m = min(len(a1), len(a2))
            max_diff = float(np.max(np.abs(a1[:m] - a2[:m]))) if m else float("nan")
            native_repeat.append(
                {
                    "seed": seed,
                    "len1": int(n1),
                    "len2": int(n2),
                    "success1": bool(s1),
                    "success2": bool(s2),
                    "max_abs": max_diff,
                    "same_success": bool(s1) == bool(s2),
                    "same_len": int(n1) == int(n2),
                }
            )
        for seed in seeds:
            an, sn, nn_, _ = self._rollout("native", seed)
            aa, sa, na, same_obs = self._rollout("adapter", seed)
            m = min(len(an), len(aa))
            max_diff = float(np.max(np.abs(an[:m] - aa[:m]))) if m else float("nan")
            pair.append(
                {
                    "seed": seed,
                    "native_len": int(nn_),
                    "adapter_len": int(na),
                    "native_success": bool(sn),
                    "adapter_success": bool(sa),
                    "max_abs": max_diff,
                    "same_obs_max_abs": same_obs,
                    "same_success": bool(sn) == bool(sa),
                    "same_len": int(nn_) == int(na),
                }
            )

        native_max = max(x["max_abs"] for x in native_repeat)
        pair_max = max(x["max_abs"] for x in pair)
        same_obs_max = max(x["same_obs_max_abs"] for x in pair)
        self.report["closed_loop"] = {
            "seed_method": "robosuite.make(..., seed=seed); FPO wrapper seed() is a no-op",
            "native_repeat": native_repeat,
            "adapter_vs_native": pair,
            "native_repeat_max_abs": native_max,
            "adapter_vs_native_max_abs": pair_max,
            "same_obs_max_abs": same_obs_max,
            "threshold": 1e-4,
        }
        self.assertLessEqual(same_obs_max, 1e-4)
        if native_max <= 1e-4 and all(x["same_success"] and x["same_len"] for x in native_repeat):
            self.assertLessEqual(pair_max, 1e-4)
            self.assertTrue(all(x["same_success"] for x in pair))
        else:
            # Keep the spec threshold. If the simulator itself is not repeatable,
            # the native-vs-native numbers are the required first report.
            self.assertGreater(native_max, 1e-4)

    def _jvp_fd(self, mapping, theta, n_dirs=3):
        rms = _rms(theta)
        gen = torch.Generator(device=theta.device)
        gen.manual_seed(123)
        rows = []
        worst_best = 0.0
        for i in range(n_dirs):
            p = torch.randn(theta.shape, device=theta.device, generator=gen, dtype=theta.dtype)
            p = p / p.norm()
            jvp = response(mapping, theta, p)
            dir_best = float("inf")
            eps_rows = []
            for scale in (1e-2, 1e-3, 1e-4):
                eps = scale * rms
                fd = (mapping(theta + eps * p) - mapping(theta - eps * p)) / (2 * eps)
                rel = _rel(jvp, fd)
                dir_best = min(dir_best, rel)
                eps_rows.append({"scale": scale, "eps": float(eps), "rel_err": rel})
            worst_best = max(worst_best, dir_best)
            rows.append(
                {
                    "dir": i,
                    "best_rel": dir_best,
                    "eps": eps_rows,
                    "jvp_norm": float(jvp.norm()),
                }
            )
        return rows, worst_best, rms

    def test_03_full_jvp_fd(self):
        ad = self.adapter
        obs = _obs_batch(self.obs_np, ad.device, n=8)
        cond = ad.encode(obs)
        xi = ad.initial_noise(8)
        theta = ad.theta0.detach()
        sampler = ad.make_sampler(cond, xi)
        rows32, best32, rms = self._jvp_fd(lambda th: sampler.full(th), theta)
        payload = {
            "fp32": rows32,
            "fp32_worst_best_rel": best32,
            "rms_theta": rms,
            "threshold": 1e-3,
        }
        if best32 > 1e-3:
            ad64, sampler64 = self._fp64_bundle(n=8)
            rows64, best64, _ = self._jvp_fd(lambda th: sampler64.full(th), ad64.theta0.detach())
            payload["fp64"] = rows64
            payload["fp64_worst_best_rel"] = best64
            payload["fp64_note"] = (
                "fp32 best-step error exceeded 1e-3; fp64 keeps the frozen ViT encode in fp32 "
                "because CUDA SDPA has no float64 kernel, and runs the velocity MLP / Euler map in fp64."
            )
            self.report["full_jvp"] = payload
            self.assertLessEqual(best64, 1e-3)
        else:
            self.report["full_jvp"] = payload
            self.assertLessEqual(best32, 1e-3)

    def test_04_adjoint(self):
        ad = self.adapter
        obs = _obs_batch(self.obs_np, ad.device, n=8)
        cond = ad.encode(obs)
        xi = ad.initial_noise(8)
        out = {}

        def adjoint_of(mapping, theta):
            gen = torch.Generator(device=theta.device)
            gen.manual_seed(7)
            p = torch.randn(theta.shape, device=theta.device, generator=gen, dtype=theta.dtype)
            p = p / p.norm()
            y = mapping(theta)
            v = torch.randn(y.shape, device=y.device, generator=gen, dtype=theta.dtype)
            jp = response(mapping, theta, p).to(theta.dtype)
            jtv = vjp(mapping, theta, v).to(theta.dtype)
            lhs = float((v.flatten() * jp.flatten()).sum())
            rhs = float((jtv.flatten() * p.flatten()).sum())
            rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-12)
            return {"lhs": lhs, "rhs": rhs, "rel_err": rel}

        sampler32 = ad.make_sampler(cond, xi)
        out["fp32"] = adjoint_of(lambda th: sampler32.full(th), ad.theta0.detach())
        ad64, sampler64 = self._fp64_bundle(n=8)
        out["fp64"] = adjoint_of(lambda th: sampler64.full(th), ad64.theta0.detach())
        self.report["adjoint"] = out
        self.assertLessEqual(out["fp64"]["rel_err"], 1e-5)

    def test_05_local_vjp(self):
        ad = self.adapter
        obs = _obs_batch(self.obs_np, ad.device, n=8)
        cond = ad.encode(obs)
        xi = ad.initial_noise(8)
        theta = ad.theta0.detach()
        sampler = ad.make_sampler(cond, xi)
        prefix = tuple(t.detach() for t in sampler._prefix(theta))

        def local_map(th):
            return sampler._last(th, prefix)

        def full_map(th):
            return sampler.full(th)

        rows, best, rms = self._jvp_fd(local_map, theta)
        ratios = []
        gen = torch.Generator(device=theta.device)
        gen.manual_seed(99)
        for i in range(3):
            p = torch.randn(theta.shape, device=theta.device, generator=gen)
            p = p / p.norm()
            j_last = response(local_map, theta, p)
            j_full = response(full_map, theta, p)
            ratios.append(float(j_last.norm() / j_full.norm().clamp_min(1e-12)))
        payload = {
            "fp32": rows,
            "fp32_worst_best_rel": best,
            "rms_theta": rms,
            "j_last_over_j_full": ratios,
            "threshold": 1e-3,
        }
        if best > 1e-3:
            ad64, sampler64 = self._fp64_bundle(n=8)
            theta64 = ad64.theta0.detach()
            prefix64 = tuple(t.detach() for t in sampler64._prefix(theta64))

            def local64(th):
                return sampler64._last(th, prefix64)

            rows64, best64, _ = self._jvp_fd(local64, theta64)
            payload["fp64"] = rows64
            payload["fp64_worst_best_rel"] = best64
            payload["fp64_note"] = (
                "fp32 best-step error exceeded 1e-3; fp64 uses the same frozen fp32 encode "
                "and a float64 velocity / Euler map."
            )
            self.report["local_jvp"] = payload
            self.assertLessEqual(best64, 1e-3)
        else:
            self.report["local_jvp"] = payload
            self.assertLessEqual(best, 1e-3)

    def test_06_state_dict_unchanged(self):
        now = self.adapter.snapshot_state_dict()
        max_abs = 0.0
        for k, v in self.snapshot.items():
            d = float((now[k] - v).abs().max())
            max_abs = max(max_abs, d)
            self.assertTrue(torch.equal(now[k], v), msg=k)
        self.report["state_dict_max_abs"] = max_abs


if __name__ == "__main__":
    unittest.main(verbosity=2)
