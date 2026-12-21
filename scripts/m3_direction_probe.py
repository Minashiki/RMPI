#!/usr/bin/env python
"""M3 direction diagnosis: reconstruct Q, pair clean rollouts, measure shared offsets.

This script only measures. It does not update the policy or change training code.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
FPO_ROOT = REPO_ROOT / "third_party" / "fpo-control" / "manipulation_experiments"
DOCS_ROOT = REPO_ROOT / "Docs" / "response_matched_policy_improvement"
for _p in (str(REPO_ROOT), str(FPO_ROOT), str(DOCS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from calibrated import action_response  # noqa: E402
from policy_update import prepare_block  # noqa: E402
from rmpi import critic_gradients, response, vjp, writer_basis  # noqa: E402

from rmpi_square.config import load_config  # noqa: E402
from rmpi_square.crn import (  # noqa: E402
    DEV_EVAL_SEED0,
    EVAL_SEED0,
    FILL_SEED0,
    torch_generator,
    train_scene_seed,
)
from rmpi_square.critics import CriticBundle  # noqa: E402
from rmpi_square.data import Decision, ReplayBuffer, flatten_decisions  # noqa: E402
from rmpi_square.envs import IMAGE_KEY, STATE_KEY, SyncVectorSquare, render_device_id, storage_to_policy_obs  # noqa: E402
from rmpi_square.eval import evaluate_policy  # noqa: E402
from rmpi_square.fpo_policy import LAST_LAYER_NAMES, load_adapter, snapshot_with_theta  # noqa: E402
from rmpi_square.methods.common import (  # noqa: E402
    action_diagnostics,
    build_old_batch,
    direction_diagnostics,
    isotropic_law,
    make_full_map,
    make_local_and_full,
    settings_from_cfg,
)
from rmpi_square.methods.rmpi_family import RMPIMethod  # noqa: E402
from rmpi_square.rollout import clean_actions, collect_round, unnormalize_chunk  # noqa: E402
from rmpi_square.train import cache_new_episodes, train_models  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "runs" / "M3" / "diagnosis" / "r1"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "m3_dev" / "sigma_0.070.yaml"
DEFAULT_RESTORE_METRICS = REPO_ROOT / "runs" / "M3" / "dev" / "phase1" / "sigma_0.070" / "rmpi" / "metrics.jsonl"
DEFAULT_ES_CKPT = REPO_ROOT / "runs" / "M3" / "dev" / "phase1" / "sigma_0.070" / "es_lowdim" / "theta_step_1001984.safetensors"
DEFAULT_ES_SHA256 = "66dc6a30df7aca3fa1d4533bd4f32f1eaf6c9189159b60f7b9a8c73434ffcf1a"
PHASE1_ROOT = REPO_ROOT / "runs" / "M3" / "dev" / "phase1"
LOG_DIR = REPO_ROOT / "runs" / "M3" / "logs"
PYTHON = Path.home() / "anaconda3" / "envs" / "RMPI" / "bin" / "python"

TRAIN_SEED = 100
OLD_ROUND = 3
REF_ROUND = 1000
REF_EPISODES = 60
N_SCENES_DEFAULT = 1000
START_REPEAT_SCENES = 120
MAIN_SEED0 = 50_000_000
CONFIRM_SEED0 = 51_000_000
SCENE_SEED_HI = 52_000_000
FILL_SEED0_LOCAL = 20_000_000
RAND_SEED = 900001
BOOTSTRAP_N = 10000
BOOTSTRAP_SEED = 20261222
GAMMA_J = 0.995
TARGET_RMS = (0.05, 0.10, 0.02)
PRIMARY_RMS = (0.05, 0.10)
DIRECTIONS = ("dq", "old", "new", "rand")
PREPARE_WAIT_S = 5.0
PREPARE_WAIT_MAX_S = 60.0 * 60.0
GROUP_IDLE_WAIT_S = 5.0
REL_RESTORE = 1e-4
RMS_MATCH_REL = 1e-3
CHI_BOUNDS = ((0, 79), (80, 159), (160, 239), (240, 319), (320, 399))

_INTERRUPT = {"flag": False, "vec": None}


class ProbeError(RuntimeError):
    pass


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def json_default(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.{uuid.uuid4().hex}")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: dict) -> None:
    text = json.dumps(payload, indent=2, default=json_default, ensure_ascii=False) + "\n"
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rms_tensor(x: torch.Tensor) -> float:
    return float(x.detach().float().pow(2).mean().sqrt())


def rms_np(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(arr))))


def cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    nx = float(np.linalg.norm(x))
    ny = float(np.linalg.norm(y))
    if nx <= 0.0 or ny <= 0.0:
        return float("nan")
    return float(np.dot(x, y) / (nx * ny))


def rel_error(actual: float, expected: float) -> float:
    denom = max(abs(float(expected)), 1e-12)
    return abs(float(actual) - float(expected)) / denom


def encode_batch(adapter, batch):
    return adapter.encode({k: v.to(adapter.device) for k, v in batch.items()})


def resolve_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    if requested != "cuda":
        raise ProbeError(f"unknown device {requested}")
    if not torch.cuda.is_available():
        raise ProbeError("CUDA is required; pass --device cpu only for debugging.")
    return "cuda"


def _uid_of_pid(pid: int) -> int | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("Uid:"):
                return int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
        return None
    return None


def own_training_processes() -> list[tuple[int, str]]:
    me = os.getuid()
    found: list[tuple[int, str]] = []
    proc = Path("/proc")
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        uid = _uid_of_pid(pid)
        if uid != me:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        cmd = raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()
        if not cmd:
            continue
        if "rmpi_square.train" in cmd or "m3_run_queue.py" in cmd:
            found.append((pid, cmd))
    return found


def check_launch_guards(device: str, allow_busy: bool) -> None:
    if not allow_busy:
        busy = own_training_processes()
        if busy:
            print("检测到当前用户正在运行训练或训练队列，诊断脚本拒绝使用 GPU/启动仿真。", flush=True)
            for pid, cmd in busy:
                print(f"  pid={pid} cmd={cmd}", flush=True)
            print("若确认可以并行，请加 --allow-busy。", flush=True)
            raise SystemExit(2)
    if device != "cpu":
        resolve_device(device)


def reserved_seed(value: int) -> bool:
    reserved = (
        (EVAL_SEED0, EVAL_SEED0 + 10_000),
        (FILL_SEED0, FILL_SEED0 + 10_000),
        (DEV_EVAL_SEED0, DEV_EVAL_SEED0 + 10_000),
    )
    return any(lo <= int(value) < hi for lo, hi in reserved)


def diagnosis_scene_seeds(n: int, scene_set: str) -> list[int]:
    base = MAIN_SEED0 if scene_set == "main" else CONFIRM_SEED0
    seeds = [base + k for k in range(int(n))]
    for seed in seeds:
        if reserved_seed(seed):
            raise ProbeError(f"diagnosis seed {seed} falls in a reserved crn.py range")
    return seeds


def assert_collect_seeds_safe(seeds: list[int], label: str) -> None:
    for seed in seeds:
        if MAIN_SEED0 <= int(seed) < SCENE_SEED_HI:
            raise ProbeError(f"{label} scene seed {seed} falls in [{MAIN_SEED0}, {SCENE_SEED_HI})")


def default_group_names(include_002: bool = False) -> list[str]:
    names = ["start", "start_repeat", "es_final", "es_offset", "es_minus_offset"]
    radii = list(PRIMARY_RMS) + ([0.02] if include_002 else [])
    for radius in radii:
        tag = f"{radius:.2f}"
        for direction in DIRECTIONS:
            names.append(f"{direction}_pos_{tag}")
            names.append(f"{direction}_neg_{tag}")
    return names


def parse_group_name(name: str) -> dict:
    if name in {"start", "start_repeat", "es_final", "es_offset", "es_minus_offset"}:
        return {"name": name, "kind": name}
    parts = name.split("_")
    if len(parts) != 3 or parts[0] not in DIRECTIONS or parts[1] not in {"pos", "neg"}:
        raise ProbeError(f"unknown group name {name}")
    radius = float(parts[2])
    return {"name": name, "kind": "direction", "direction": parts[0], "sign": 1 if parts[1] == "pos" else -1, "radius": radius}


class FakeVectorSquare:
    """Deterministic stand-in for SyncVectorSquare. Does not import robosuite."""

    def __init__(self, num_envs: int, horizon: int = 48, camera_size: int = 84, render_gpu_device_id: int = 0):
        del camera_size, render_gpu_device_id
        self.num_envs = int(num_envs)
        self.horizon = int(horizon)
        self._seeds = [0] * self.num_envs
        self._t = np.zeros(self.num_envs, dtype=np.int32)
        self._obs: list[dict[str, np.ndarray] | None] = [None] * self.num_envs

    def _make_obs(self, seed: int, t: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(int(seed) * 1009 + int(t) * 17 + 3)
        image = rng.integers(0, 256, size=(3, 84, 84), dtype=np.uint8)
        state = rng.standard_normal(9).astype(np.float32)
        state[0] = np.float32((int(seed) % 1000) / 1000.0)
        state[1] = np.float32(t / 400.0)
        return {STATE_KEY: state, IMAGE_KEY: image}

    def reset_scenes(self, scene_seeds: list[int]) -> list[dict[str, np.ndarray]]:
        if len(scene_seeds) != self.num_envs:
            raise ValueError("need one scene seed per environment")
        out = []
        for i, seed in enumerate(scene_seeds):
            self._seeds[i] = int(seed)
            self._t[i] = 0
            obs = self._make_obs(int(seed), 0)
            self._obs[i] = obs
            out.append(obs)
        return out

    def step_active(self, actions: np.ndarray, active: np.ndarray):
        actions = np.asarray(actions, dtype=np.float32)
        active = np.asarray(active, dtype=bool)
        out = []
        for i in range(self.num_envs):
            if not active[i]:
                out.append(None)
                continue
            self._t[i] += 1
            t = int(self._t[i])
            seed = int(self._seeds[i])
            success_at = 16 + (seed % 3) * 16
            success = bool((seed % 2 == 0) and t >= success_at)
            timeout = bool((not success) and t >= self.horizon)
            obs = self._make_obs(seed, t)
            self._obs[i] = obs
            reward = 1.0 if success else 0.0
            out.append((obs, reward, success, timeout, {"success": success}))
        return out

    def close(self) -> None:
        return None


def make_vector_env(num_envs: int, camera_size: int, horizon: int):
    if os.environ.get("M3_PROBE_TEST_FAKE_ENV") == "1":
        fake_horizon = int(os.environ.get("M3_PROBE_FAKE_HORIZON", str(min(horizon, 48))))
        return FakeVectorSquare(num_envs, horizon=fake_horizon, camera_size=camera_size)
    return SyncVectorSquare(num_envs, camera_size=camera_size, render_gpu_device_id=render_device_id())


def _on_interrupt(signum, _frame) -> None:
    _INTERRUPT["flag"] = True
    vec = _INTERRUPT.get("vec")
    if vec is not None:
        try:
            vec.close()
        except Exception:
            pass
    raise SystemExit(128 + int(signum))


def install_interrupt_handlers() -> None:
    signal.signal(signal.SIGINT, _on_interrupt)
    signal.signal(signal.SIGTERM, _on_interrupt)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pack_head_matrix(theta: torch.Tensor) -> torch.Tensor:
    weight_n = 112 * 1024
    weight = theta[:weight_n].reshape(112, 1024)
    bias = theta[weight_n:].reshape(112, 1)
    return torch.cat([weight, bias], dim=1)


def unpack_head_matrix(mat: torch.Tensor) -> torch.Tensor:
    weight = mat[:, :1024].reshape(-1)
    bias = mat[:, 1024].reshape(-1)
    return torch.cat([weight, bias], dim=0)


def collect_mlp6_inputs(adapter, theta: torch.Tensor, cond: torch.Tensor, batch_size: int = 32) -> torch.Tensor:
    """Return mlp.6 inputs for every Euler step, shape [N, K, 1024]."""
    n = int(cond.shape[0])
    chunks = []
    for start in range(0, n, batch_size):
        sl = cond[start : start + batch_size]
        captured: list[torch.Tensor] = []

        def hook(_module, inp, _out):
            captured.append(inp[0].detach())

        handle = adapter.model.mlp[6].register_forward_hook(hook)
        try:
            xi = adapter.initial_noise(int(sl.shape[0]))
            with torch.no_grad():
                adapter.sample(theta.to(dtype=adapter.dtype), sl.to(device=adapter.device, dtype=adapter.dtype), xi)
        finally:
            handle.remove()
        if len(captured) != int(adapter.sampling_steps):
            raise ProbeError(f"expected {adapter.sampling_steps} mlp.6 calls, got {len(captured)}")
        chunks.append(torch.stack(captured, dim=1).cpu())
    return torch.cat(chunks, 0)


def build_new_second_column(
    adapter,
    theta: torch.Tensor,
    local_map,
    d: torch.Tensor,
    cond: torch.Tensor,
    old_second: torch.Tensor | None,
) -> tuple[torch.Tensor, dict]:
    """Construct p_c from the diagnosis formula. Fall back to old_second when needed."""
    info = {"fallback": False, "reason": None, "centered_norm": None, "d_norm": None, "m_norm": None}
    d_flat = d.detach()
    d_mean = d_flat.mean(dim=0, keepdim=True)
    centered = d_flat - d_mean
    d_norm = float(d_flat.reshape(-1).norm())
    c_norm = float(centered.reshape(-1).norm())
    info["d_norm"] = d_norm
    info["centered_norm"] = c_norm
    if d_norm <= 0.0 or c_norm <= 1e-6 * d_norm:
        info["fallback"] = True
        info["reason"] = "centered_d_too_small"
        if old_second is None:
            raise ProbeError("new second column fallback requested but old second column is missing")
        return old_second.detach().clone(), info
    hidden = collect_mlp6_inputs(adapter, theta, cond)
    ones = torch.ones(hidden.shape[0], hidden.shape[1], 1, dtype=hidden.dtype)
    h = torch.cat([hidden, ones], dim=-1).reshape(-1, 1025)
    m = h.mean(dim=0).to(device=theta.device, dtype=theta.dtype)
    info["m_norm"] = float(m.norm())
    mm = float((m * m).sum())
    if not math.isfinite(mm) or mm <= 0.0:
        info["fallback"] = True
        info["reason"] = "mean_hidden_unusable"
        if old_second is None:
            raise ProbeError("new second column fallback requested but old second column is missing")
        return old_second.detach().clone(), info
    b_vec = vjp(local_map, theta, centered.to(device=theta.device, dtype=theta.dtype))
    if (not torch.isfinite(b_vec).all()) or float(b_vec.norm()) <= 1e-12:
        info["fallback"] = True
        info["reason"] = "local_vjp_unusable"
        if old_second is None:
            raise ProbeError("new second column fallback requested but old second column is missing")
        return old_second.detach().clone(), info
    w_c = pack_head_matrix(b_vec).double()
    m64 = m.double()
    mm64 = float((m64 * m64).sum())
    proj = torch.outer(w_c @ m64, m64) / mm64
    w_new = w_c - proj
    p_c = unpack_head_matrix(w_new).to(dtype=theta.dtype)
    if (not torch.isfinite(p_c).all()) or float(p_c.norm()) <= 1e-12:
        info["fallback"] = True
        info["reason"] = "p_c_unusable"
        if old_second is None:
            raise ProbeError("new second column fallback requested but old second column is missing")
        return old_second.detach().clone(), info
    info["constraint_residual"] = float((pack_head_matrix(p_c) @ m).norm())
    return p_c.detach(), info


def _obs_decisions_from_m1(adapter, obs_state, obs_image, feat, actions, indices) -> list[Decision]:
    decisions = []
    for j, i in enumerate(indices):
        obs = {STATE_KEY: np.asarray(obs_state[i]), IMAGE_KEY: np.asarray(obs_image[i])}
        decisions.append(
            Decision(
                episode=0,
                decision=j,
                elapsed=0,
                obs=obs,
                next_obs=obs,
                base=np.asarray(actions[i], dtype=np.float32),
                eps=np.zeros((16, 7), np.float32),
                request=np.asarray(actions[i], dtype=np.float32),
                length=16,
                rewards=np.zeros((16,), np.float32),
                success=False,
                timeout=False,
                replay_group=0,
                feat=np.asarray(feat[i], dtype=np.float32),
            )
        )
    return decisions


def diagnosis_original_columns(theta, local_map, full_map, target: torch.Tensor) -> list[torch.Tensor]:
    """Original two columns as described in M3_diagnosis.md section 2.3."""
    p1 = vjp(local_map, theta, target)
    n1 = p1.norm().clamp_min(1e-12)
    r1 = response(full_map, theta, p1 / n1, 0.0) * n1
    d_flat = target.reshape(-1)
    r_flat = r1.reshape(-1)
    denom = torch.dot(d_flat, d_flat).clamp_min(1e-18)
    residual = r1 - target * (torch.dot(r_flat, d_flat) / denom)
    p2 = vjp(local_map, theta, residual)
    return [p1.detach(), p2.detach()]


def _tau_lstsq(full_map, theta, columns, target_fit, full_eval, target_eval) -> float:
    units = [unit_normalize(p) for p in columns]
    r_fit = action_response(full_map, theta, units, 0.0).reshape(-1, len(units)).detach().cpu().double().numpy()
    y_fit = target_fit.detach().cpu().double().reshape(-1).numpy()
    coef, *_ = np.linalg.lstsq(r_fit, y_fit, rcond=None)
    r_eval = action_response(full_eval, theta, units, 0.0).reshape(-1, len(units)).detach().cpu().double().numpy()
    y_eval = target_eval.detach().cpu().double().reshape(-1).numpy()
    fitted = r_eval @ coef
    denom = float(np.dot(y_eval, y_eval))
    return 1.0 - float(np.dot(fitted - y_eval, fitted - y_eval)) / max(denom, 1e-18)


def reproduce_diagnosis_table(adapter, obs_path: Path) -> dict:
    """Reproduce M3_diagnosis.md section 2.3 first three rows on CPU."""
    data = np.load(obs_path)
    state = np.asarray(data[STATE_KEY])
    image = np.asarray(data[IMAGE_KEY])
    n = int(state.shape[0])
    feats = []
    actions = []
    for start in range(0, n, 32):
        obs = {
            STATE_KEY: torch.from_numpy(state[start : start + 32]),
            IMAGE_KEY: torch.from_numpy(image[start : start + 32]),
        }
        cond = adapter.encode(obs)
        xi = adapter.initial_noise(int(cond.shape[0]))
        with torch.no_grad():
            act = adapter.sample(adapter.theta0, cond, xi)
        feats.append(cond.detach().cpu().numpy())
        actions.append(act.detach().cpu().numpy())
    feat = np.concatenate(feats, 0)
    y = np.concatenate(actions, 0)
    theta = adapter.theta0.detach().clone()

    torch.manual_seed(250)
    _ = torch.randn(theta.shape, dtype=theta.dtype)
    gauss = torch.randn(112, 112, dtype=theta.dtype)
    qrot, _ = torch.linalg.qr(gauss)
    rot = qrot.to(dtype=theta.dtype, device=theta.device)

    first = np.array([i for i in range(n) if i % 8 < 4], dtype=np.int64)
    second = np.array([i for i in range(n) if i % 8 >= 4], dtype=np.int64)
    splits = [("first", first, second), ("second", second, first)]
    rows = {}
    y_t = torch.from_numpy(y).to(device=theta.device, dtype=theta.dtype)

    def maps_for(indices):
        decs = _obs_decisions_from_m1(adapter, state, image, feat, y, indices)
        full, local, base, cond = make_local_and_full(adapter, decs, theta)
        return full, local, base, cond

    targets_spec = []
    for split_name, fit_idx, eval_idx in splits:
        y_fit = y_t[fit_idx]
        y_eval = y_t[eval_idx]
        mean_fit = y_fit.mean(dim=0, keepdim=True)
        centered_fit = y_fit - mean_fit
        centered_eval = y_eval - mean_fit
        rotated_fit = torch.matmul(centered_fit.reshape(len(fit_idx), 112), rot).reshape_as(centered_fit)
        rotated_eval = torch.matmul(centered_eval.reshape(len(eval_idx), 112), rot).reshape_as(centered_eval)
        targets_spec.append(
            (
                split_name,
                fit_idx,
                eval_idx,
                {
                    "y": (y_fit, y_eval),
                    "centered": (centered_fit, centered_eval),
                    "rotated": (rotated_fit, rotated_eval),
                },
            )
        )

    for split_name, fit_idx, eval_idx, targets in targets_spec:
        full_fit, local_fit, _, cond_fit = maps_for(fit_idx)
        full_eval, _, _, _ = maps_for(eval_idx)
        for tname, (d_fit, d_eval) in targets.items():
            old_cols = diagnosis_original_columns(theta, local_fit, full_fit, d_fit)
            p_c, info = build_new_second_column(adapter, theta, local_fit, d_fit, cond_fit, old_cols[1])
            new_cols = [old_cols[0], p_c]
            key = f"{tname}_{split_name}"
            rows[key] = {
                "old": _tau_lstsq(full_fit, theta, old_cols, d_fit, full_eval, d_eval),
                "new": _tau_lstsq(full_fit, theta, new_cols, d_fit, full_eval, d_eval),
                "fallback": info["fallback"],
            }
    return rows


def unit_normalize(p: torch.Tensor) -> torch.Tensor:
    n = p.norm().clamp_min(1e-12)
    return p / n


def fit_plane_coefficients(full, theta: torch.Tensor, columns: list[torch.Tensor], target: torch.Tensor, fd: float = 0.0):
    units = [unit_normalize(p) for p in columns]
    responses = action_response(full, theta, units, fd)
    r = responses.reshape(-1, len(units)).detach().cpu().double().numpy()
    y = target.detach().cpu().double().reshape(-1).numpy()
    coef, *_ = np.linalg.lstsq(r, y, rcond=None)
    fitted = r @ coef
    denom = float(np.dot(y, y))
    tau = 1.0 - float(np.dot(fitted - y, fitted - y)) / max(denom, 1e-18)
    direction = sum(u * float(c) for u, c in zip(units, coef))
    return {
        "coef": [float(c) for c in coef],
        "tau_fit": float(tau),
        "direction": direction.detach(),
        "units": units,
        "response": responses.detach(),
    }


def holdout_tau(full, theta, units, coef, target, fd: float = 0.0) -> float:
    responses = action_response(full, theta, units, fd).reshape(-1, len(units)).detach().cpu().double().numpy()
    y = target.detach().cpu().double().reshape(-1).numpy()
    fitted = responses @ np.asarray(coef, dtype=np.float64)
    denom = float(np.dot(y, y))
    return 1.0 - float(np.dot(fitted - y, fitted - y)) / max(denom, 1e-18)


def plane_share_extrema(responses: torch.Tensor) -> dict:
    """responses: [N, 112, 2] full-chain action responses of the two columns."""
    r = responses.detach().cpu().double()
    n = int(r.shape[0])
    flat = r.reshape(n, -1, r.shape[-1])
    mean_r = flat.mean(dim=0)
    g = torch.einsum("ndk,ndl->kl", flat, flat) / max(n, 1)
    m = mean_r.T @ mean_r
    # Solve M c = λ G c on the span of G.
    evals_g, evecs_g = torch.linalg.eigh(g)
    keep = evals_g > (1e-12 * float(evals_g.max().clamp_min(1e-18)))
    if int(keep.sum()) == 0:
        return {"lambda_min": None, "lambda_max": None, "column_cosine": None}
    basis = evecs_g[:, keep]
    g_s = basis.T @ g @ basis
    m_s = basis.T @ m @ basis
    # Whitened generalized eigenproblem.
    evals_gs, evecs_gs = torch.linalg.eigh(g_s)
    inv_sqrt = evecs_gs @ torch.diag(evals_gs.clamp_min(1e-18).rsqrt()) @ evecs_gs.T
    whitened = inv_sqrt @ m_s @ inv_sqrt
    lam = torch.linalg.eigvalsh(whitened)
    col_cos = float(
        torch.nn.functional.cosine_similarity(flat[:, :, 0].reshape(-1), flat[:, :, 1].reshape(-1), dim=0)
    )
    return {
        "lambda_min": float(lam.min()),
        "lambda_max": float(lam.max()),
        "column_cosine": col_cos,
    }


def chi_from_displacements(disp: np.ndarray) -> dict:
    """disp: [N, 16, 7] or [N, 112]. Decision-equal weights."""
    arr = np.asarray(disp, dtype=np.float64)
    if arr.ndim == 3:
        flat = arr.reshape(arr.shape[0], -1)
        first6 = arr[:, :, :6].reshape(arr.shape[0], -1)
    else:
        flat = arr.reshape(arr.shape[0], -1)
        first6 = arr.reshape(arr.shape[0], 16, 7)[:, :, :6].reshape(arr.shape[0], -1)
    n = flat.shape[0]
    if n == 0:
        return {"n": 0, "rms": 0.0, "chi": float("nan"), "chi_first6": float("nan"), "mean": None}
    mean = flat.mean(axis=0)
    energy = float(np.mean(np.sum(flat * flat, axis=1)))
    chi = float(np.dot(mean, mean) / max(energy, 1e-18))
    mean6 = first6.mean(axis=0)
    energy6 = float(np.mean(np.sum(first6 * first6, axis=1)))
    chi6 = float(np.dot(mean6, mean6) / max(energy6, 1e-18))
    return {
        "n": int(n),
        "rms": rms_np(flat),
        "chi": chi,
        "chi_first6": chi6,
        "mean": mean.reshape(16, 7),
    }


def episode_equal_chi(disp: np.ndarray, episode_ids: np.ndarray) -> dict:
    arr = np.asarray(disp, dtype=np.float64).reshape(len(disp), -1)
    ids = np.asarray(episode_ids)
    means = []
    energies = []
    for ep in np.unique(ids):
        sl = arr[ids == ep]
        means.append(sl.mean(axis=0))
        energies.append(float(np.mean(np.sum(sl * sl, axis=1))))
    mean = np.mean(np.stack(means, 0), 0)
    energy = float(np.mean(energies))
    return {
        "n_episodes": int(len(means)),
        "chi": float(np.dot(mean, mean) / max(energy, 1e-18)),
        "rms": float(np.sqrt(energy / arr.shape[1])),
        "mean": mean.reshape(16, 7),
    }


def explained_by_global_mean(disp: np.ndarray, global_mean: np.ndarray) -> float:
    arr = np.asarray(disp, dtype=np.float64).reshape(len(disp), -1)
    mu = np.asarray(global_mean, dtype=np.float64).reshape(-1)
    if arr.shape[0] == 0:
        return float("nan")
    num = float(np.sum((arr - mu) ** 2))
    den = float(np.sum(arr ** 2))
    return 1.0 - num / max(den, 1e-18)


def decisions_to_payload(episodes) -> dict:
    decisions = flatten_decisions(episodes)
    obs_state = np.stack([d.obs[STATE_KEY] for d in decisions], 0)
    obs_image = np.stack([d.obs[IMAGE_KEY] for d in decisions], 0)
    next_state = np.stack([d.next_obs[STATE_KEY] for d in decisions], 0)
    next_image = np.stack([d.next_obs[IMAGE_KEY] for d in decisions], 0)
    payload = {
        "obs_state": obs_state,
        "obs_image": obs_image,
        "next_state": next_state,
        "next_image": next_image,
        "feat": np.stack([np.asarray(d.feat, dtype=np.float32) for d in decisions], 0),
        "base": np.stack([d.base for d in decisions], 0),
        "eps": np.stack([d.eps for d in decisions], 0),
        "request": np.stack([d.request for d in decisions], 0),
        "rewards": np.stack([_pad_rewards(d.rewards) for d in decisions], 0),
        "length": np.asarray([d.length for d in decisions], dtype=np.int32),
        "elapsed": np.asarray([d.elapsed for d in decisions], dtype=np.int32),
        "success": np.asarray([d.success for d in decisions], dtype=np.bool_),
        "timeout": np.asarray([d.timeout for d in decisions], dtype=np.bool_),
        "episode": np.asarray([d.episode for d in decisions], dtype=np.int32),
        "decision": np.asarray([d.decision for d in decisions], dtype=np.int32),
        "replay_group": np.asarray([d.replay_group for d in decisions], dtype=np.int32),
        "scene_seed": np.asarray(
            [ep.scene_seed for ep in episodes for _ in ep.decisions],
            dtype=np.int64,
        ),
        "episode_success": np.asarray([int(ep.success) for ep in episodes], dtype=np.int32),
        "episode_length": np.asarray([int(ep.length) for ep in episodes], dtype=np.int32),
        "episode_scene_seed": np.asarray([int(ep.scene_seed) for ep in episodes], dtype=np.int64),
        "episode_id": np.asarray([int(ep.episode) for ep in episodes], dtype=np.int32),
    }
    if decisions and decisions[0].env_actions is not None:
        payload["env_actions"] = np.stack([_pad_chunk(d.env_actions) for d in decisions], 0)
        payload["clean_env_actions"] = np.stack([_pad_chunk(d.clean_env_actions) for d in decisions], 0)
    return payload


def _pad_rewards(rewards: np.ndarray) -> np.ndarray:
    out = np.zeros((16,), dtype=np.float32)
    n = min(16, int(rewards.shape[0]))
    out[:n] = np.asarray(rewards[:n], dtype=np.float32)
    return out


def _pad_chunk(chunk: np.ndarray) -> np.ndarray:
    out = np.zeros((16, 7), dtype=np.float32)
    arr = np.asarray(chunk, dtype=np.float32)
    n = min(16, int(arr.shape[0]))
    out[:n] = arr[:n]
    return out


def payload_to_decisions(payload: dict) -> list[Decision]:
    n = int(payload["base"].shape[0])
    out = []
    for i in range(n):
        obs = {STATE_KEY: payload["obs_state"][i], IMAGE_KEY: payload["obs_image"][i]}
        nxt = {STATE_KEY: payload["next_state"][i], IMAGE_KEY: payload["next_image"][i]}
        length = int(payload["length"][i])
        env_actions = None
        clean_env = None
        if "env_actions" in payload:
            env_actions = payload["env_actions"][i, :length]
            clean_env = payload["clean_env_actions"][i, :length]
        out.append(
            Decision(
                episode=int(payload["episode"][i]),
                decision=int(payload["decision"][i]),
                elapsed=int(payload["elapsed"][i]),
                obs=obs,
                next_obs=nxt,
                base=payload["base"][i],
                eps=payload["eps"][i],
                request=payload["request"][i],
                length=length,
                rewards=payload["rewards"][i, :length],
                success=bool(payload["success"][i]),
                timeout=bool(payload["timeout"][i]),
                replay_group=int(payload["replay_group"][i]),
                env_actions=env_actions,
                clean_env_actions=clean_env,
                feat=payload["feat"][i],
            )
        )
    return out


def save_npz(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, path)


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as handle:
        return {k: handle[k] for k in handle.files}


def sample_theta_actions(adapter, theta: torch.Tensor, decisions: list[Decision], batch_size: int = 32) -> torch.Tensor:
    mapping = make_full_map(adapter, decisions, "obs")
    # make_full_map already batches by replay_group; still wrap for a single tensor.
    del batch_size
    with torch.no_grad():
        return mapping(theta).detach()


def encode_decision_obs(adapter, decisions: list[Decision], batch_size: int = 32) -> torch.Tensor:
    feats = []
    for start in range(0, len(decisions), batch_size):
        sl = decisions[start : start + batch_size]
        converted = [storage_to_policy_obs(d.obs) if d.obs[IMAGE_KEY].dtype == np.uint8 else d.obs for d in sl]
        obs = {
            STATE_KEY: torch.from_numpy(np.stack([o[STATE_KEY] for o in converted], 0)),
            IMAGE_KEY: torch.from_numpy(np.stack([o[IMAGE_KEY] for o in converted], 0)),
        }
        feats.append(adapter.encode(obs).detach())
    return torch.cat(feats, 0)


def q_mean_gradients(adapter, critics, theta: torch.Tensor, decisions: list[Decision], batch_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    grads = []
    bases = []
    for start in range(0, len(decisions), batch_size):
        sl = decisions[start : start + batch_size]
        cond = encode_decision_obs(adapter, sl, batch_size=len(sl))
        xi = adapter.initial_noise(len(sl))
        with torch.no_grad():
            base = adapter.sample(theta.to(dtype=adapter.dtype), cond.to(dtype=adapter.dtype), xi)
        g = critic_gradients(base, lambda actions, cond=cond: critics.q_scores(cond.to(dtype=actions.dtype), actions))
        grads.append(g.mean(0).detach())
        bases.append(base.detach())
    return torch.cat(grads, 0), torch.cat(bases, 0)


def clip_stats_from_requests(adapter, requests: torch.Tensor, clean_requests: torch.Tensor, lengths: list[int]) -> dict:
    env_req = unnormalize_chunk(adapter, requests)
    env_clean = unnormalize_chunk(adapter, clean_requests)
    dummy = []
    for i, ell in enumerate(lengths):
        dummy.append(
            Decision(
                episode=0,
                decision=i,
                elapsed=0,
                obs={},
                next_obs={},
                base=np.zeros((16, 7), np.float32),
                eps=np.zeros((16, 7), np.float32),
                request=np.zeros((16, 7), np.float32),
                length=int(ell),
                rewards=np.zeros((int(ell),), np.float32),
                success=False,
                timeout=False,
                replay_group=0,
                env_actions=env_req[i, :ell],
                clean_env_actions=env_clean[i, :ell],
            )
        )
    return action_diagnostics(dummy, 0.0)


def match_parameter_step(measure_pair, target: float) -> dict:
    def combined(step: float) -> tuple[float, float, float]:
        rms_pos, rms_neg = measure_pair(step)
        mix = math.sqrt(0.5 * (rms_pos * rms_pos + rms_neg * rms_neg))
        return mix, rms_pos, rms_neg

    hi = 1e-4
    mix, _, _ = combined(hi)
    grow = 0
    while mix < target and grow < 40:
        hi *= 2.0
        mix, _, _ = combined(hi)
        grow += 1
    if mix < target:
        raise ProbeError(f"cannot reach target RMS {target} even at step {hi}")
    lo = 0.0
    best = hi
    best_mix, best_pos, best_neg = mix, 0.0, 0.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        mix, rms_pos, rms_neg = combined(mid)
        best, best_mix, best_pos, best_neg = mid, mix, rms_pos, rms_neg
        if abs(mix - target) / target <= RMS_MATCH_REL:
            break
        if mix < target:
            lo = mid
        else:
            hi = mid
    return {"step": float(best), "rms_mix": float(best_mix), "rms_pos": float(best_pos), "rms_neg": float(best_neg)}


def load_es_theta(adapter, ckpt_path: Path, expected_sha256: str | None) -> tuple[torch.Tensor, dict]:
    if expected_sha256:
        digest = sha256_file(ckpt_path)
        if digest != expected_sha256:
            raise ProbeError(f"ES checkpoint SHA-256 mismatch: got {digest}, expected {expected_sha256}")
    state = load_file(str(ckpt_path))
    snap = adapter.snapshot_state_dict()
    mismatches = []
    for key, tensor in snap.items():
        if key not in state:
            mismatches.append(f"missing {key}")
            continue
        if key in {f"model.{name}" for name in LAST_LAYER_NAMES} or key in LAST_LAYER_NAMES:
            continue
        other = state[key].detach().cpu()
        if other.shape != tensor.shape or (not torch.equal(other, tensor.cpu())):
            mismatches.append(key)
    extra = [k for k in state.keys() if k not in snap]
    if extra:
        mismatches.extend([f"extra {k}" for k in extra])
    if mismatches:
        raise ProbeError("non-mlp.6 tensors differ from adapter snapshot: " + ", ".join(mismatches[:12]))
    weight_key = "model.mlp.6.weight" if "model.mlp.6.weight" in state else "mlp.6.weight"
    bias_key = "model.mlp.6.bias" if "model.mlp.6.bias" in state else "mlp.6.bias"
    theta = torch.cat(
        [
            state[weight_key].detach().reshape(-1).to(dtype=adapter.theta0.dtype),
            state[bias_key].detach().reshape(-1).to(dtype=adapter.theta0.dtype),
        ],
        0,
    ).to(device=adapter.device)
    return theta, {"sha256": sha256_file(ckpt_path), "path": str(ckpt_path)}


def restore_rows_from_metrics(path: Path) -> dict:
    rows = load_jsonl(path)
    warmup = [r for r in rows if r.get("phase") == "warmup"]
    train3 = next(r for r in rows if int(r.get("round", -1)) == 3 and r.get("phase") == "train")
    if not warmup:
        raise ProbeError(f"metrics {path} has no warmup rows")
    return {"warmup": warmup, "round3": train3}


def compare_restore(actual: dict, expected: dict) -> dict:
    report = {"ok": True, "warmup": [], "round3": {}}
    if len(actual["warmup"]) != len(expected["warmup"]):
        report["ok"] = False
        report["warmup_len"] = {"actual": len(actual["warmup"]), "expected": len(expected["warmup"])}
    for i, (got, exp) in enumerate(zip(actual["warmup"], expected["warmup"])):
        item = {
            "round": i,
            "successes_actual": int(got["successes"]),
            "successes_expected": int(exp["successes"]),
            "env_steps_actual": int(got["env_steps"]),
            "env_steps_expected": int(exp["env_steps"]),
        }
        if item["successes_actual"] != item["successes_expected"] or item["env_steps_actual"] != item["env_steps_expected"]:
            report["ok"] = False
        report["warmup"].append(item)
    r3_act = actual["round3"]
    r3_exp = expected["round3"]
    for key in ("q_loss", "v_loss", "trace_ratio"):
        a = float(r3_act[key])
        b = float(r3_exp[key])
        err = rel_error(a, b)
        report["round3"][key] = {"actual": a, "expected": b, "rel_error": err}
        if err > REL_RESTORE:
            report["ok"] = False
    diag_act = r3_act["direction_diag"]
    diag_exp = r3_exp["direction_diag"]
    report["round3"]["direction_diag"] = []
    if len(diag_act) != len(diag_exp):
        report["ok"] = False
        report["round3"]["direction_diag_len"] = {"actual": len(diag_act), "expected": len(diag_exp)}
    else:
        for i, (da, de) in enumerate(zip(diag_act, diag_exp)):
            row = {}
            for field in ("j_last_over_j", "cosine"):
                a = float(da[field])
                b = float(de[field])
                err = rel_error(a, b)
                row[field] = {"actual": a, "expected": b, "rel_error": err}
                if err > REL_RESTORE:
                    report["ok"] = False
            report["round3"]["direction_diag"].append(row)
    return report


def print_restore_mismatch(report: dict) -> None:
    print("还原核对失败，两边数值如下：", flush=True)
    print(json.dumps(report, indent=2, default=json_default, ensure_ascii=False), flush=True)


def scene_set_dir(out: Path, scene_set: str) -> Path:
    if scene_set == "main":
        return out
    if scene_set == "confirm":
        return out / "confirm"
    raise ProbeError(f"unknown scene set {scene_set}")


def group_result_path(root: Path, name: str) -> Path:
    return root / "groups" / f"{name}.json"


def group_lock_path(root: Path, name: str) -> Path:
    return root / "locks" / f"{name}.lock"


def result_is_complete(path: Path, prep_id: str) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return payload.get("prep_id") == prep_id and payload.get("complete") is True


def wait_for_prepare(out: Path) -> dict:
    failed = out / "prepare.failed"
    ready = out / "prepare.json"
    deadline = time.time() + PREPARE_WAIT_MAX_S
    while True:
        if failed.is_file() and not ready.is_file():
            raise ProbeError(f"prepare failed; see {failed}")
        if ready.is_file():
            return json.loads(ready.read_text())
        if time.time() >= deadline:
            raise ProbeError(f"timed out waiting for {ready}")
        time.sleep(PREPARE_WAIT_S)


def load_critics(feat_dim: int, cfg: dict, device: str, path: Path) -> CriticBundle:
    critics = CriticBundle(
        feat_dim,
        action_dim=int(cfg["D"]),
        hidden=int(cfg.get("critic_hidden", 512)),
        device=device,
        seed=int(cfg.get("seed", TRAIN_SEED)),
        lr=float(cfg["critic_lr"]),
        tau=float(cfg["target_tau"]),
    )
    state = load_file(str(path))
    critics.q1.load_state_dict({k[len("q1.") :]: v for k, v in state.items() if k.startswith("q1.")})
    critics.q2.load_state_dict({k[len("q2.") :]: v for k, v in state.items() if k.startswith("q2.")})
    critics.v.load_state_dict({k[len("v.") :]: v for k, v in state.items() if k.startswith("v.")})
    critics.q1.eval()
    critics.q2.eval()
    critics.v.eval()
    return critics


def save_critics(critics: CriticBundle, path: Path) -> None:
    payload = {}
    for prefix, net in (("q1", critics.q1), ("q2", critics.q2), ("v", critics.v)):
        for key, value in net.state_dict().items():
            payload[f"{prefix}.{key}"] = value.detach().cpu().contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    save_file(payload, str(tmp))
    os.replace(tmp, path)


def prepare_run(
    *,
    out: Path,
    config_path: Path = DEFAULT_CONFIG,
    device: str = "cuda",
    n_scenes: int = N_SCENES_DEFAULT,
    restore_metrics_path: Path = DEFAULT_RESTORE_METRICS,
    es_ckpt: Path = DEFAULT_ES_CKPT,
    es_sha256: str | None = DEFAULT_ES_SHA256,
    seed: int = TRAIN_SEED,
    warmup_rounds: int | None = None,
    n_episodes: int | None = None,
    num_envs: int | None = None,
    critic_steps: int | None = None,
    n_old: int | None = None,
    ref_episodes: int = REF_EPISODES,
    check_restore: bool = True,
) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "prepare.json").is_file():
        raise ProbeError(f"{out / 'prepare.json'} already exists; refuse to overwrite")
    failed_path = out / "prepare.failed"
    if failed_path.is_file():
        failed_path.unlink()

    vec = None
    try:
        cfg = load_config(config_path)
        cfg["seed"] = int(seed)
        torch.set_num_threads(int(cfg["cpu_threads"]))
        warmup_rounds = int(cfg["warmup_rounds"] if warmup_rounds is None else warmup_rounds)
        n_episodes = int(cfg["n_episodes"] if n_episodes is None else n_episodes)
        num_envs = int(cfg["num_envs"] if num_envs is None else num_envs)
        n_old = int(cfg["n_old"] if n_old is None else n_old)
        if n_episodes % num_envs != 0 or ref_episodes % num_envs != 0:
            raise ProbeError("n_episodes and ref_episodes must be multiples of num_envs")

        adapter = load_adapter(device=device, n_action_steps=int(cfg["n_action_steps"]), zero_sampling=True, source="ema_safetensors")
        dummy = adapter.encode(
            {
                "observation.state": torch.zeros(1, 9, device=adapter.device),
                "observation.images.agentview": torch.zeros(1, 3, 84, 84, device=adapter.device),
            }
        )
        feat_dim = int(dummy.shape[-1])
        critics = CriticBundle(
            feat_dim,
            action_dim=int(cfg["D"]),
            hidden=int(cfg.get("critic_hidden", 512)),
            device=device,
            seed=int(seed),
            lr=float(cfg["critic_lr"]),
            tau=float(cfg["target_tau"]),
        )
        method = RMPIMethod(cfg, adapter, critics, device)
        vec = make_vector_env(num_envs, int(cfg.get("camera_size", 84)), int(cfg["horizon_steps"]))
        _INTERRUPT["vec"] = vec
        state = {
            "cfg": cfg,
            "adapter": adapter,
            "critics": critics,
            "method": method,
            "vec": vec,
            "replay": ReplayBuffer(gamma=float(cfg["gamma"])),
            "env_steps": 0,
            "round_idx": 0,
            "episode_id": 0,
            "gen_v": torch_generator(seed, 21),
            "gen_q1": torch_generator(seed, 22),
            "gen_q2": torch_generator(seed, 23),
            "device": device,
        }
        iso = isotropic_law(adapter.D, adapter.device, adapter.dtype)
        warmup_episodes = []
        warmup_rows = []
        warmup_seeds = []
        for w in range(warmup_rounds):
            state["round_idx"] = w
            episodes, stats = collect_round(
                vec=state["vec"],
                adapter=adapter,
                theta=method.theta,
                train_seed=int(seed),
                round_idx=w,
                n_episodes=n_episodes,
                law=iso,
                sigma=float(cfg["sigma"]),
                gamma=float(cfg["gamma"]),
                episode_id0=state["episode_id"],
                es_params=None,
                max_steps=int(cfg["horizon_steps"]),
                chunk=int(cfg["n_action_steps"]),
            )
            state["episode_id"] += n_episodes
            state["env_steps"] += int(stats["env_steps"])
            cache_new_episodes(state, episodes)
            warmup_episodes.extend(episodes)
            warmup_seeds.extend(int(ep.scene_seed) for ep in episodes)
            warmup_rows.append(
                {
                    "round": w,
                    "successes": int(stats["successes"]),
                    "env_steps": int(state["env_steps"]),
                    "n_episodes": int(stats["n_episodes"]),
                    "n_decisions": len(flatten_decisions(episodes)),
                }
            )
            print(f"warmup round={w} steps={state['env_steps']} success={stats['successes']}/{n_episodes}", flush=True)

        if critic_steps is not None:
            cfg["critic_warmup_steps"] = int(critic_steps)
            cfg["critic_steps"] = int(critic_steps)
        train_info = train_models(state, first=True)
        print(f"critic first train q_loss={train_info.get('q_loss')} v_loss={train_info.get('v_loss')}", flush=True)

        method.begin_round(state["replay"], OLD_ROUND)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) * 10007 + int(OLD_ROUND) * 17 + 3)
        old_decisions = state["replay"].sample_old_obs(n_old, gen)
        batch, cond_old, full_old, local_old = build_old_batch(adapter, critics, old_decisions, method.theta)
        settings = settings_from_cfg(cfg)
        block = prepare_block(method.theta, batch, settings)
        diag = direction_diagnostics(full_old, local_old, method.theta, block.directions) if block.directions else []
        actual_restore = {
            "warmup": warmup_rows,
            "round3": {
                "q_loss": float(train_info["q_loss"]),
                "v_loss": float(train_info["v_loss"]),
                "trace_ratio": float(block.law.trace_ratio),
                "direction_diag": diag,
            },
        }
        restore_report = {"checked": bool(check_restore), "actual": actual_restore}
        if check_restore:
            expected = restore_rows_from_metrics(Path(restore_metrics_path))
            compared = compare_restore(actual_restore, expected)
            restore_report.update(compared)
            restore_report["metrics_path"] = str(restore_metrics_path)
            if not compared["ok"]:
                print_restore_mismatch(compared)
                raise ProbeError("restoration check failed")
            print("还原核对通过", flush=True)

        # Reference batch: clean theta0, sigma=0, round 1000.
        ref_tapes, ref_stats = collect_round(
            vec=state["vec"],
            adapter=adapter,
            theta=method.theta,
            train_seed=int(seed),
            round_idx=REF_ROUND,
            n_episodes=int(ref_episodes),
            law=iso,
            sigma=0.0,
            gamma=float(cfg["gamma"]),
            episode_id0=10_000,
            es_params=None,
            max_steps=int(cfg["horizon_steps"]),
            chunk=int(cfg["n_action_steps"]),
        )
        ref_decisions = flatten_decisions(ref_tapes)
        ref_seeds = [int(ep.scene_seed) for ep in ref_tapes]
        train_seeds_0_199 = [train_scene_seed(seed, r, e) for r in range(200) for e in range(30)]
        overlap = sorted(set(ref_seeds) & set(train_seeds_0_199))
        if overlap:
            raise ProbeError(f"reference scene seeds overlap training seeds: {overlap[:8]}")
        assert_collect_seeds_safe(warmup_seeds, "warmup")
        assert_collect_seeds_safe(ref_seeds, "reference")

        theta0 = method.theta.detach().clone()
        basis = writer_basis(theta0, batch, fd=float(cfg.get("fd", 0.0)))
        if basis is None or len(basis[0]) < 2:
            raise ProbeError("writer_basis did not return two columns")
        old_cols = [basis[0][0].detach().clone(), basis[0][1].detach().clone()]
        d_old = batch.gradients.mean(0).detach()
        new_second, new_info = build_new_second_column(adapter, theta0, local_old, d_old, cond_old, old_cols[1])
        new_cols = [old_cols[0].detach().clone(), new_second]
        gen_rand = torch.Generator(device="cpu")
        gen_rand.manual_seed(RAND_SEED)
        rand_dir = torch.randn(theta0.shape, generator=gen_rand, dtype=torch.float32).to(device=theta0.device, dtype=theta0.dtype)

        fit_old = fit_plane_coefficients(full_old, theta0, old_cols, d_old, fd=float(cfg.get("fd", 0.0)))
        fit_new = fit_plane_coefficients(full_old, theta0, new_cols, d_old, fd=float(cfg.get("fd", 0.0)))

        d_ref, base_ref = q_mean_gradients(adapter, critics, theta0, ref_decisions)
        full_ref = make_full_map(adapter, ref_decisions, "obs")
        local_ref, _, _, cond_ref = make_local_and_full(adapter, ref_decisions, theta0)
        del local_ref
        tau_old_ref = holdout_tau(full_ref, theta0, fit_old["units"], fit_old["coef"], d_ref, fd=float(cfg.get("fd", 0.0)))
        tau_new_ref = holdout_tau(full_ref, theta0, fit_new["units"], fit_new["coef"], d_ref, fd=float(cfg.get("fd", 0.0)))
        resp_old_ref = action_response(full_ref, theta0, fit_old["units"], float(cfg.get("fd", 0.0)))
        resp_new_ref = action_response(full_ref, theta0, fit_new["units"], float(cfg.get("fd", 0.0)))
        plane_old = plane_share_extrema(resp_old_ref.reshape(len(ref_decisions), -1, 2))
        plane_new = plane_share_extrema(resp_new_ref.reshape(len(ref_decisions), -1, 2))

        lengths_ref = [int(d.length) for d in ref_decisions]
        start_clip = clip_stats_from_requests(adapter, base_ref, base_ref, lengths_ref)
        d_rms = rms_tensor(d_ref)
        kappa = {f"{r:.2f}": (float(r) / max(d_rms, 1e-12)) for r in TARGET_RMS}

        def displacement_rms(theta_a, theta_b=None, actions_a=None, actions_b=None) -> float:
            a = sample_theta_actions(adapter, theta_a, ref_decisions) if actions_a is None else actions_a
            b = base_ref if actions_b is None and theta_b is None else (
                sample_theta_actions(adapter, theta_b, ref_decisions) if actions_b is None else actions_b
            )
            return rms_tensor(a - b)

        amplitude = {"start_clip": start_clip, "dq_ref_rms": d_rms, "kappa": kappa, "groups": {}}
        directions_param = {
            "old": fit_old["direction"],
            "new": fit_new["direction"],
            "rand": rand_dir,
        }
        linear_cache = {}
        for name, direction in directions_param.items():
            unit = direction
            nrm = float(unit.norm().clamp_min(1e-12))
            lin = response(full_ref, theta0, unit / nrm, float(cfg.get("fd", 0.0))) * nrm
            linear_cache[name] = lin.detach()

        for radius in TARGET_RMS:
            tag = f"{radius:.2f}"
            # dq
            req_pos = base_ref + float(kappa[tag]) * d_ref
            req_neg = base_ref - float(kappa[tag]) * d_ref
            amplitude["groups"][f"dq_pos_{tag}"] = {
                "rms": rms_tensor(req_pos - base_ref),
                "linear_ratio": 1.0,
                "clip": clip_stats_from_requests(adapter, req_pos, base_ref, lengths_ref),
                "param_rms": 0.0,
            }
            amplitude["groups"][f"dq_neg_{tag}"] = {
                "rms": rms_tensor(req_neg - base_ref),
                "linear_ratio": 1.0,
                "clip": clip_stats_from_requests(adapter, req_neg, base_ref, lengths_ref),
                "param_rms": 0.0,
            }
            amplitude["groups"][f"dq_{tag}"] = {
                "disp_cosine": cosine_np((req_pos - base_ref).cpu().numpy(), (req_neg - base_ref).cpu().numpy()),
                "kappa": float(kappa[tag]),
            }
            for name, direction in directions_param.items():
                def measure_pair(step, direction=direction):
                    pos = sample_theta_actions(adapter, theta0 + float(step) * direction, ref_decisions)
                    neg = sample_theta_actions(adapter, theta0 - float(step) * direction, ref_decisions)
                    return rms_tensor(pos - base_ref), rms_tensor(neg - base_ref)

                matched = match_parameter_step(measure_pair, float(radius))
                step = float(matched["step"])
                pos_act = sample_theta_actions(adapter, theta0 + step * direction, ref_decisions)
                neg_act = sample_theta_actions(adapter, theta0 - step * direction, ref_decisions)
                lin = linear_cache[name]
                lin_rms = rms_tensor(step * lin)
                amplitude["groups"][f"{name}_pos_{tag}"] = {
                    "step": step,
                    "rms": rms_tensor(pos_act - base_ref),
                    "linear_ratio": rms_tensor(pos_act - base_ref) / max(lin_rms, 1e-12),
                    "clip": clip_stats_from_requests(adapter, pos_act, base_ref, lengths_ref),
                    "param_rms": rms_tensor(step * direction),
                }
                amplitude["groups"][f"{name}_neg_{tag}"] = {
                    "step": step,
                    "rms": rms_tensor(neg_act - base_ref),
                    "linear_ratio": rms_tensor(neg_act - base_ref) / max(lin_rms, 1e-12),
                    "clip": clip_stats_from_requests(adapter, neg_act, base_ref, lengths_ref),
                    "param_rms": rms_tensor(step * direction),
                }
                amplitude["groups"][f"{name}_{tag}"] = {
                    "step": step,
                    "rms_mix": matched["rms_mix"],
                    "disp_cosine": cosine_np((pos_act - base_ref).cpu().numpy(), (neg_act - base_ref).cpu().numpy()),
                    "param_rms": rms_tensor(step * direction),
                }

        theta_es, es_info = load_es_theta(adapter, Path(es_ckpt), es_sha256)
        mu_es = sample_theta_actions(adapter, theta_es, ref_decisions)
        delta_es = (mu_es - base_ref).detach().cpu().numpy()
        chi_dec = chi_from_displacements(delta_es)
        ep_ids = np.asarray([d.episode for d in ref_decisions], dtype=np.int32)
        chi_ep = episode_equal_chi(delta_es, ep_ids)
        d_bar = chi_dec["mean"]
        d_bar_ep = chi_ep["mean"]
        es_offset_stats = {
            "decision_vs_episode_cosine": cosine_np(d_bar, d_bar_ep),
            "decision_vs_episode_rms": rms_np(np.asarray(d_bar) - np.asarray(d_bar_ep)),
            "decision_chi": chi_dec,
            "episode_chi": {k: v for k, v in chi_ep.items() if k != "mean"},
        }

        share_005 = {}
        tag = "0.05"
        share_005["dq"] = chi_from_displacements((float(kappa[tag]) * d_ref).cpu().numpy())
        for name, direction in directions_param.items():
            step = float(amplitude["groups"][f"{name}_{tag}"]["step"])
            pos_act = sample_theta_actions(adapter, theta0 + step * direction, ref_decisions)
            share_005[name] = chi_from_displacements((pos_act - base_ref).cpu().numpy())

        # Q gradient agreement on the reference batch.
        q_grads = []
        for start in range(0, len(ref_decisions), 32):
            sl = ref_decisions[start : start + 32]
            cond = encode_decision_obs(adapter, sl, batch_size=len(sl))
            xi = adapter.initial_noise(len(sl))
            with torch.no_grad():
                base = adapter.sample(theta0.to(dtype=adapter.dtype), cond.to(dtype=adapter.dtype), xi)
            g = critic_gradients(base, lambda actions, cond=cond: critics.q_scores(cond.to(dtype=actions.dtype), actions))
            q_grads.append(g.detach().cpu())
        q_grads_t = torch.cat(q_grads, 1)
        cosines = []
        d_rms_each = []
        for i in range(q_grads_t.shape[1]):
            g1 = q_grads_t[0, i].reshape(-1)
            g2 = q_grads_t[1, i].reshape(-1)
            cosines.append(float(torch.nn.functional.cosine_similarity(g1, g2, dim=0)))
            d_rms_each.append(rms_tensor(0.5 * (q_grads_t[0, i] + q_grads_t[1, i])))
        d_rms_each_np = np.asarray(d_rms_each, dtype=np.float64)

        extras = {
            "holdout": {
                "old_fit": fit_old["tau_fit"],
                "new_fit": fit_new["tau_fit"],
                "old_ref": tau_old_ref,
                "new_ref": tau_new_ref,
            },
            "plane_share": {"old": plane_old, "new": plane_new},
            "share_rms_0.05_pos": {k: {kk: vv for kk, vv in val.items() if kk != "mean"} for k, val in share_005.items()},
            "q_grad_cosine_mean": float(np.mean(cosines)) if cosines else None,
            "d_rms_median": float(np.median(d_rms_each_np)) if len(d_rms_each_np) else None,
            "d_rms_p90": float(np.quantile(d_rms_each_np, 0.90)) if len(d_rms_each_np) else None,
            "d_rms_max": float(np.max(d_rms_each_np)) if len(d_rms_each_np) else None,
            "new_column": new_info,
            "es_offset": es_offset_stats,
        }

        save_npz(out / "warmup_decisions.npz", decisions_to_payload(warmup_episodes))
        save_npz(out / "reference_decisions.npz", decisions_to_payload(ref_tapes))
        save_critics(critics, out / "critics.safetensors")
        dir_payload = {
            "theta0": theta0.detach().cpu().numpy(),
            "theta_es": theta_es.detach().cpu().numpy(),
            "old_col0": old_cols[0].detach().cpu().numpy(),
            "old_col1": old_cols[1].detach().cpu().numpy(),
            "new_col0": new_cols[0].detach().cpu().numpy(),
            "new_col1": new_cols[1].detach().cpu().numpy(),
            "old_unit0": fit_old["units"][0].detach().cpu().numpy(),
            "old_unit1": fit_old["units"][1].detach().cpu().numpy(),
            "new_unit0": fit_new["units"][0].detach().cpu().numpy(),
            "new_unit1": fit_new["units"][1].detach().cpu().numpy(),
            "old_direction": fit_old["direction"].detach().cpu().numpy(),
            "new_direction": fit_new["direction"].detach().cpu().numpy(),
            "rand_direction": rand_dir.detach().cpu().numpy(),
            "old_coef": np.asarray(fit_old["coef"], dtype=np.float64),
            "new_coef": np.asarray(fit_new["coef"], dtype=np.float64),
            "d_bar": np.asarray(d_bar, dtype=np.float32),
            "d_bar_episode": np.asarray(d_bar_ep, dtype=np.float32),
            "d_old": d_old.detach().cpu().numpy(),
        }
        for radius in TARGET_RMS:
            tag = f"{radius:.2f}"
            dir_payload[f"kappa_{tag}"] = np.asarray([kappa[tag]], dtype=np.float64)
            for name in ("old", "new", "rand"):
                dir_payload[f"step_{name}_{tag}"] = np.asarray([amplitude["groups"][f"{name}_{tag}"]["step"]], dtype=np.float64)
        save_npz(out / "directions.npz", dir_payload)

        prep_id = uuid.uuid4().hex
        groups = default_group_names(include_002=False)
        prepare_json = {
            "prep_id": prep_id,
            "git": git_hash(),
            "config": str(config_path),
            "seed": int(seed),
            "n_scenes": int(n_scenes),
            "n_old": int(n_old),
            "warmup_rounds": int(warmup_rounds),
            "n_episodes": int(n_episodes),
            "num_envs": int(num_envs),
            "ref_episodes": int(ref_episodes),
            "ref_stats": ref_stats,
            "warmup_seeds": warmup_seeds,
            "reference_seeds": ref_seeds,
            "groups": groups,
            "groups_002": default_group_names(include_002=True),
            "restore": restore_report,
            "amplitude": amplitude,
            "extras": extras,
            "es": es_info,
            "old_coef": fit_old["coef"],
            "new_coef": fit_new["coef"],
            "kappa": kappa,
            "steps": {
                f"{name}_{radius:.2f}": amplitude["groups"][f"{name}_{radius:.2f}"]["step"]
                for name in ("old", "new", "rand")
                for radius in TARGET_RMS
            },
            "reference_decisions": len(ref_decisions),
            "warmup_decisions": len(flatten_decisions(warmup_episodes)),
        }
        atomic_write_json(out / "prepare.json", prepare_json)
        print(f"prepare complete prep_id={prep_id}", flush=True)
        return prepare_json
    except BaseException as exc:
        atomic_write_json(
            failed_path,
            {"reason": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()},
        )
        raise
    finally:
        _INTERRUPT["vec"] = None
        if vec is not None:
            vec.close()


def _obs_list_from_storage(obs_now: list[dict]) -> list[dict]:
    return [storage_to_policy_obs(o) if o[IMAGE_KEY].dtype == np.uint8 else o for o in obs_now]


def compute_group_requests(
    *,
    adapter,
    critics,
    group: dict,
    obs_active: list[dict],
    theta0: torch.Tensor,
    theta_es: torch.Tensor,
    directions: dict,
    d_bar: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    stacked = {
        STATE_KEY: torch.from_numpy(np.stack([o[STATE_KEY] for o in obs_active], 0)),
        IMAGE_KEY: torch.from_numpy(np.stack([o[IMAGE_KEY] for o in obs_active], 0)),
    }
    cond = adapter.encode(stacked)
    xi = adapter.initial_noise(len(obs_active))
    with torch.no_grad():
        mu0 = adapter.sample(theta0.to(dtype=adapter.dtype), cond.to(dtype=adapter.dtype), xi)
    kind = group["kind"]
    if kind in {"start", "start_repeat"}:
        return mu0, mu0
    if kind == "es_final":
        with torch.no_grad():
            mu = adapter.sample(theta_es.to(dtype=adapter.dtype), cond.to(dtype=adapter.dtype), xi)
        return mu, mu0
    if kind == "es_offset":
        return mu0 + d_bar.to(device=mu0.device, dtype=mu0.dtype), mu0
    if kind == "es_minus_offset":
        with torch.no_grad():
            mu = adapter.sample(theta_es.to(dtype=adapter.dtype), cond.to(dtype=adapter.dtype), xi)
        return mu - d_bar.to(device=mu.device, dtype=mu.dtype), mu0
    direction = group["direction"]
    sign = int(group["sign"])
    radius = float(group["radius"])
    tag = f"{radius:.2f}"
    if direction == "dq":
        g = critic_gradients(mu0, lambda actions: critics.q_scores(cond.to(dtype=actions.dtype), actions))
        d = g.mean(0)
        kappa = float(directions[f"kappa_{tag}"])
        return mu0 + sign * kappa * d, mu0
    theta = theta0 + sign * float(directions[f"step_{direction}_{tag}"]) * directions[f"{direction}_direction"]
    with torch.no_grad():
        mu = adapter.sample(theta.to(dtype=adapter.dtype), cond.to(dtype=adapter.dtype), xi)
    return mu, mu0


def simulate_group(
    *,
    vec,
    adapter,
    critics,
    group_name: str,
    seeds: list[int],
    theta0: torch.Tensor,
    theta_es: torch.Tensor,
    directions: dict,
    d_bar: torch.Tensor,
    max_steps: int,
    chunk: int,
) -> dict:
    group = parse_group_name(group_name)
    n_scenes = len(seeds)
    num_envs = vec.num_envs
    successes = []
    lengths = []
    disp_sq = 0.0
    disp_n = 0
    clip_steps = 0
    grip_flips = 0
    exec_steps = 0
    n_waves = (n_scenes + num_envs - 1) // num_envs
    t0 = time.perf_counter()
    for wave in range(n_waves):
        if _INTERRUPT["flag"]:
            raise ProbeError("interrupted")
        start = wave * num_envs
        real = min(num_envs, n_scenes - start)
        wave_seeds = list(seeds[start : start + real])
        while len(wave_seeds) < num_envs:
            wave_seeds.append(FILL_SEED0_LOCAL + wave * num_envs + len(wave_seeds))
        obs_now = vec.reset_scenes(wave_seeds)
        active = np.zeros(num_envs, dtype=bool)
        active[:real] = True
        elapsed = np.zeros(num_envs, dtype=np.int32)
        success = np.zeros(num_envs, dtype=bool)
        while bool(active.any()):
            active_ids = np.flatnonzero(active)
            obs_active = _obs_list_from_storage([obs_now[i] for i in active_ids])
            requests, mu0 = compute_group_requests(
                adapter=adapter,
                critics=critics,
                group=group,
                obs_active=obs_active,
                theta0=theta0,
                theta_es=theta_es,
                directions=directions,
                d_bar=d_bar,
            )
            delta = (requests - mu0).detach().cpu().numpy()
            env_chunks = unnormalize_chunk(adapter, requests)
            env_clean = unnormalize_chunk(adapter, mu0)
            for local, i in enumerate(active_ids):
                if i < real:
                    disp_sq += float(np.sum(delta[local] * delta[local]))
                    disp_n += int(delta[local].size)
            for k in range(chunk):
                if not bool(active.any()):
                    break
                actions = np.zeros((num_envs, adapter.action_dim), dtype=np.float32)
                for local, i in enumerate(active_ids):
                    if active[i]:
                        actions[i] = env_chunks[local, k]
                        if i < real:
                            exec_steps += 1
                            overflow = np.abs(env_chunks[local, k, :6]) > 1.0
                            if np.any(overflow):
                                clip_steps += 1
                            if np.sign(env_chunks[local, k, 6]) != np.sign(env_clean[local, k, 6]) and env_clean[local, k, 6] != 0:
                                grip_flips += 1
                stepped = vec.step_active(actions, active)
                for i in np.flatnonzero(active):
                    stored, reward, succ, timeout, _ = stepped[i]
                    elapsed[i] += 1
                    obs_now[i] = stored
                    if succ or timeout or elapsed[i] >= max_steps:
                        success[i] = bool(succ)
                        active[i] = False
        for i in range(real):
            successes.append(int(success[i]))
            lengths.append(int(elapsed[i]))
    closed_rms = math.sqrt(disp_sq / max(disp_n, 1))
    return {
        "group": group_name,
        "n": len(successes),
        "successes": int(sum(successes)),
        "success_flags": successes,
        "lengths": lengths,
        "closed_loop_rms": closed_rms,
        "osc_overflow_rate": (clip_steps / exec_steps) if exec_steps else 0.0,
        "gripper_sign_flip_rate": (grip_flips / exec_steps) if exec_steps else 0.0,
        "executed_steps": int(exec_steps),
        "seconds": time.perf_counter() - t0,
        "complete": True,
    }


def load_worker_artifacts(out: Path, device: str) -> dict:
    prep = json.loads((out / "prepare.json").read_text())
    cfg = load_config(prep["config"])
    cfg["seed"] = int(prep["seed"])
    adapter = load_adapter(device=device, n_action_steps=int(cfg["n_action_steps"]), zero_sampling=True, source="ema_safetensors")
    dummy = adapter.encode(
        {
            "observation.state": torch.zeros(1, 9, device=adapter.device),
            "observation.images.agentview": torch.zeros(1, 3, 84, 84, device=adapter.device),
        }
    )
    critics = load_critics(int(dummy.shape[-1]), cfg, device, out / "critics.safetensors")
    arrays = load_npz(out / "directions.npz")
    directions = {k: torch.from_numpy(np.asarray(v)).to(device=adapter.device) for k, v in arrays.items()}
    for key in list(directions):
        if key.startswith("kappa_") or key.startswith("step_"):
            directions[key] = float(np.asarray(arrays[key]).reshape(-1)[0])
        elif key in {"old_coef", "new_coef"}:
            directions[key] = np.asarray(arrays[key])
    theta0 = directions["theta0"].to(dtype=adapter.theta0.dtype)
    theta_es = directions["theta_es"].to(dtype=adapter.theta0.dtype)
    d_bar = torch.from_numpy(np.asarray(arrays["d_bar"], dtype=np.float32)).to(device=adapter.device, dtype=adapter.dtype)
    return {
        "prep": prep,
        "cfg": cfg,
        "adapter": adapter,
        "critics": critics,
        "directions": directions,
        "theta0": theta0,
        "theta_es": theta_es,
        "d_bar": d_bar,
    }


def claim_and_run_groups(
    *,
    out: Path,
    scene_set: str,
    group_names: list[str],
    device: str,
    artifacts: dict,
    vec,
) -> None:
    root = scene_set_dir(out, scene_set)
    root.mkdir(parents=True, exist_ok=True)
    (root / "groups").mkdir(parents=True, exist_ok=True)
    (root / "locks").mkdir(parents=True, exist_ok=True)
    prep = artifacts["prep"]
    prep_id = prep["prep_id"]
    n_scenes = int(prep["n_scenes"])
    seeds_all = diagnosis_scene_seeds(n_scenes, scene_set)
    cfg = artifacts["cfg"]
    while True:
        if _INTERRUPT["flag"]:
            raise ProbeError("interrupted")
        pending = [name for name in group_names if not result_is_complete(group_result_path(root, name), prep_id)]
        if not pending:
            return
        claimed = False
        for name in group_names:
            if _INTERRUPT["flag"]:
                raise ProbeError("interrupted")
            result_path = group_result_path(root, name)
            if result_is_complete(result_path, prep_id):
                continue
            lock_path = group_lock_path(root, name)
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
            locked = False
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                except BlockingIOError:
                    os.close(fd)
                    fd = None
                    continue
                if result_is_complete(result_path, prep_id):
                    continue
                claimed = True
                seeds = seeds_all[: min(START_REPEAT_SCENES, len(seeds_all))] if name == "start_repeat" else seeds_all
                print(f"running group {name} scene_set={scene_set} n={len(seeds)}", flush=True)
                payload = simulate_group(
                    vec=vec,
                    adapter=artifacts["adapter"],
                    critics=artifacts["critics"],
                    group_name=name,
                    seeds=seeds,
                    theta0=artifacts["theta0"],
                    theta_es=artifacts["theta_es"],
                    directions=artifacts["directions"],
                    d_bar=artifacts["d_bar"],
                    max_steps=int(cfg["horizon_steps"]),
                    chunk=int(cfg["n_action_steps"]),
                )
                payload["prep_id"] = prep_id
                payload["scene_set"] = scene_set
                payload["seeds"] = seeds
                atomic_write_json(result_path, payload)
            finally:
                if fd is not None:
                    if locked:
                        try:
                            fcntl.flock(fd, fcntl.LOCK_UN)
                        except OSError:
                            pass
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        if not claimed:
            time.sleep(GROUP_IDLE_WAIT_S)


def maybe_write_report(out: Path, scene_set: str = "main") -> None:
    root = scene_set_dir(out, scene_set)
    prep_path = out / "prepare.json"
    if not prep_path.is_file():
        return
    prep = json.loads(prep_path.read_text())
    needed = list(prep["groups"])
    if scene_set == "confirm":
        # confirm always has its own start; report whatever groups exist, but require start if any result exists.
        needed = ["start"] + [g for g in needed if g != "start"]
    missing = [g for g in prep["groups"] if not result_is_complete(group_result_path(root, g), prep["prep_id"])]
    if scene_set == "main" and missing:
        return
    lock_path = root / "report.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        write_report(out, scene_set=scene_set)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def worker_run(
    *,
    out: Path,
    device: str = "cuda",
    groups: list[str] | None = None,
    scene_set: str = "main",
    wait: bool = True,
) -> None:
    out = Path(out)
    if scene_set == "confirm" and not groups:
        raise ProbeError("confirm scene set requires --groups")
    if wait:
        prep = wait_for_prepare(out)
    else:
        prep = json.loads((out / "prepare.json").read_text())
    artifacts = load_worker_artifacts(out, device)
    cfg = artifacts["cfg"]
    names = list(groups) if groups else list(prep["groups"])
    if scene_set == "confirm" and "start" not in names:
        names = ["start"] + names
    vec = make_vector_env(int(prep["num_envs"]), int(cfg.get("camera_size", 84)), int(cfg["horizon_steps"]))
    _INTERRUPT["vec"] = vec
    try:
        claim_and_run_groups(
            out=out,
            scene_set=scene_set,
            group_names=names,
            device=device,
            artifacts=artifacts,
            vec=vec,
        )
        maybe_write_report(out, scene_set=scene_set)
    finally:
        _INTERRUPT["vec"] = None
        vec.close()


def last_checkpoint(job_dir: Path) -> Path | None:
    best = None
    best_step = -1
    for path in job_dir.glob("theta_step_*.safetensors"):
        stem = path.stem  # theta_step_123
        try:
            step = int(stem.split("_")[-1])
        except ValueError:
            continue
        if step > best_step:
            best_step = step
            best = path
    return best


def theta_from_snapshot_file(path: Path, adapter) -> torch.Tensor:
    state = load_file(str(path))
    weight_key = "model.mlp.6.weight" if "model.mlp.6.weight" in state else "mlp.6.weight"
    bias_key = "model.mlp.6.bias" if "model.mlp.6.bias" in state else "mlp.6.bias"
    return torch.cat(
        [
            state[weight_key].detach().reshape(-1).to(dtype=adapter.theta0.dtype),
            state[bias_key].detach().reshape(-1).to(dtype=adapter.theta0.dtype),
        ]
    ).to(device=adapter.device)


def chi_run(*, out: Path, device: str = "cpu", phase1_root: Path = PHASE1_ROOT) -> dict:
    out = Path(out)
    prep = json.loads((out / "prepare.json").read_text())
    cfg = load_config(prep["config"])
    adapter = load_adapter(device=device, n_action_steps=int(cfg["n_action_steps"]), zero_sampling=True, source="ema_safetensors")
    ref = load_npz(out / "reference_decisions.npz")
    decisions = payload_to_decisions(ref)
    theta0 = adapter.theta0.detach().clone()
    mu0 = sample_theta_actions(adapter, theta0, decisions)
    start_chi = chi_from_displacements(mu0.cpu().numpy())
    skipped = []
    jobs = []
    elapsed = np.asarray(ref["elapsed"], dtype=np.int32)
    episode_ids = np.asarray(ref["episode"], dtype=np.int32)
    # Map episode id to success.
    ep_success = {}
    for ep_id, succ in zip(ref["episode_id"].tolist(), ref["episode_success"].tolist()):
        ep_success[int(ep_id)] = int(succ)
    success_for_dec = np.asarray([ep_success[int(e)] for e in episode_ids], dtype=np.int32)

    for sigma_dir in sorted(Path(phase1_root).glob("*")):
        if not sigma_dir.is_dir():
            continue
        for job_dir in sorted(sigma_dir.glob("*")):
            if not job_dir.is_dir():
                continue
            name = f"{sigma_dir.name}/{job_dir.name}"
            if not (job_dir / "summary.json").is_file():
                skipped.append(name)
                continue
            ckpt = last_checkpoint(job_dir)
            if ckpt is None:
                skipped.append(name)
                continue
            theta = theta_from_snapshot_file(ckpt, adapter)
            mu = sample_theta_actions(adapter, theta, decisions)
            disp = (mu - mu0).detach().cpu().numpy()
            dec = chi_from_displacements(disp)
            ep = episode_equal_chi(disp, episode_ids)
            global_mean = np.asarray(dec["mean"])
            segments = {}
            for lo, hi in CHI_BOUNDS:
                mask = (elapsed >= lo) & (elapsed <= hi)
                sl = disp[mask]
                own = chi_from_displacements(sl) if sl.shape[0] else {"n": 0, "rms": 0.0, "chi": float("nan")}
                segments[f"{lo}-{hi}"] = {
                    "n": int(sl.shape[0]),
                    "rms": own["rms"],
                    "chi_own_mean": own["chi"],
                    "explained_by_global_mean": explained_by_global_mean(sl, global_mean) if sl.shape[0] else float("nan"),
                }
            for label, flag in (("success", 1), ("failure", 0)):
                mask = success_for_dec == flag
                sl = disp[mask]
                own = chi_from_displacements(sl) if sl.shape[0] else {"n": 0, "rms": 0.0, "chi": float("nan")}
                segments[label] = {
                    "n": int(sl.shape[0]),
                    "rms": own["rms"],
                    "chi_own_mean": own["chi"],
                    "explained_by_global_mean": explained_by_global_mean(sl, global_mean) if sl.shape[0] else float("nan"),
                }
            jobs.append(
                {
                    "job": name,
                    "checkpoint": str(ckpt),
                    "step": int(ckpt.stem.split("_")[-1]),
                    "decision_equal": {k: v for k, v in dec.items() if k != "mean"},
                    "episode_equal": {k: v for k, v in ep.items() if k != "mean"},
                    "segments": segments,
                }
            )
    payload = {
        "prep_id": prep["prep_id"],
        "start_action_chi": {k: v for k, v in start_chi.items() if k != "mean"},
        "skipped_no_summary": skipped,
        "jobs": jobs,
    }
    atomic_write_json(out / "chi.json", payload)
    return payload


def metric_arrays(success_flags, lengths) -> dict[str, np.ndarray]:
    y = np.asarray(success_flags, dtype=np.float64)
    t = np.asarray(lengths, dtype=np.float64)
    j = y * np.power(GAMMA_J, t - 1.0)
    return {
        "success_400": y,
        "J": j,
        "success_200": ((y > 0.5) & (t <= 200)).astype(np.float64),
        "success_300": ((y > 0.5) & (t <= 300)).astype(np.float64),
        "lengths": t,
    }


def paired_stats(diff: np.ndarray, boot_idx: np.ndarray) -> dict:
    d = np.asarray(diff, dtype=np.float64)
    n = int(d.shape[0])
    mean = float(d.mean()) if n else float("nan")
    if n <= 1:
        half = float("nan")
        lo = hi = mean
    else:
        se = float(d.std(ddof=1) / math.sqrt(n))
        half = 1.96 * se
        boots = d[boot_idx].mean(axis=1)
        lo = float(np.quantile(boots, 0.025))
        hi = float(np.quantile(boots, 0.975))
    if math.isnan(lo) or math.isnan(hi):
        label = "包含 0"
    elif lo > 0:
        label = "全为正"
    elif hi < 0:
        label = "全为负"
    else:
        label = "包含 0"
    return {
        "mean": mean,
        "bootstrap_low": lo,
        "bootstrap_high": hi,
        "normal_halfwidth": half,
        "interval": label,
        "n": n,
    }


def compare_to_start(group_m: dict, start_m: dict, boot_idx: np.ndarray) -> dict:
    out = {}
    for key in ("success_400", "J", "success_200", "success_300"):
        out[key] = paired_stats(group_m[key] - start_m[key], boot_idx)
    y_g = group_m["success_400"]
    y_s = start_m["success_400"]
    both = (y_g > 0.5) & (y_s > 0.5)
    out["gained_success"] = int(np.sum((y_g > 0.5) & (y_s < 0.5)))
    out["lost_success"] = int(np.sum((y_g < 0.5) & (y_s > 0.5)))
    if np.any(both):
        out["both_success_time_diff"] = float(np.mean(group_m["lengths"][both] - start_m["lengths"][both]))
        out["both_success_n"] = int(np.sum(both))
    else:
        out["both_success_time_diff"] = None
        out["both_success_n"] = 0
    return out


def interval_text(stats: dict) -> str:
    return (
        f"{stats['mean']:.6g} [{stats['bootstrap_low']:.6g}, {stats['bootstrap_high']:.6g}] "
        f"正态半宽 {stats['normal_halfwidth']:.6g} {stats['interval']}"
    )


def write_report(out: Path, scene_set: str = "main") -> dict:
    out = Path(out)
    root = scene_set_dir(out, scene_set)
    prep = json.loads((out / "prepare.json").read_text())
    prep_id = prep["prep_id"]
    default_groups = list(prep["groups"])
    loaded = {}
    missing = []
    exploratory = []
    for name in default_groups:
        path = group_result_path(root, name)
        if result_is_complete(path, prep_id):
            loaded[name] = json.loads(path.read_text())
        else:
            missing.append(name)
    # Optional 0.02 and any extra groups.
    groups_dir = root / "groups"
    if groups_dir.is_dir():
        for path in sorted(groups_dir.glob("*.json")):
            name = path.stem
            if name in loaded or name in missing:
                continue
            if result_is_complete(path, prep_id):
                loaded[name] = json.loads(path.read_text())
                exploratory.append(name)
            else:
                missing.append(name)

    start_repeat_mismatch = None
    if "start" in loaded and "start_repeat" in loaded:
        a = loaded["start"]
        b = loaded["start_repeat"]
        n = min(len(b["success_flags"]), len(a["success_flags"]))
        diff = 0
        for i in range(n):
            if int(a["success_flags"][i]) != int(b["success_flags"][i]) or int(a["lengths"][i]) != int(b["lengths"][i]):
                diff += 1
        start_repeat_mismatch = diff

    n_scenes = int(prep["n_scenes"])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot_idx = rng.integers(0, n_scenes, size=(BOOTSTRAP_N, n_scenes))

    metrics = {}
    for name, payload in loaded.items():
        metrics[name] = metric_arrays(payload["success_flags"], payload["lengths"])

    def group_summary(name: str) -> dict:
        payload = loaded[name]
        m = metrics[name]
        succ_n = int(payload["successes"])
        succ_lengths = [ln for flag, ln in zip(payload["success_flags"], payload["lengths"]) if flag]
        return {
            "n": int(payload["n"]),
            "successes": succ_n,
            "success_rate_400": succ_n / max(int(payload["n"]), 1),
            "J": float(m["J"].mean()),
            "success_200": float(m["success_200"].mean()),
            "success_300": float(m["success_300"].mean()),
            "mean_success_length": float(np.mean(succ_lengths)) if succ_lengths else None,
            "closed_loop_rms": payload.get("closed_loop_rms"),
            "osc_overflow_rate": payload.get("osc_overflow_rate"),
            "gripper_sign_flip_rate": payload.get("gripper_sign_flip_rate"),
        }

    report = {
        "prep_id": prep_id,
        "scene_set": scene_set,
        "missing_groups": missing,
        "exploratory_groups": exploratory,
        "start_repeat_mismatch_scenes": start_repeat_mismatch,
        "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED},
        "note": "区间只反映固定检查点和固定方向下的场景不确定性，不含训练种子的差异。",
        "groups": {name: group_summary(name) for name in loaded},
        "restore": prep.get("restore"),
        "amplitude": prep.get("amplitude"),
        "extras": prep.get("extras"),
        "primary": {},
        "vs_start": {},
        "direction_effects": {},
        "paired_directions": {},
    }
    chi_path = out / "chi.json"
    if chi_path.is_file():
        report["chi"] = json.loads(chi_path.read_text())
    else:
        report["chi"] = None

    if "start" in metrics:
        start_m = metrics["start"]
        n_start = start_m["success_400"].shape[0]
        boot_start = boot_idx[:, :n_start] if n_start == n_scenes else rng.integers(0, n_start, size=(BOOTSTRAP_N, n_start))
        # Shared resampling is defined on the main n_scenes. start_repeat is shorter and excluded from paired tests.
        for name, m in metrics.items():
            if name in {"start", "start_repeat"}:
                continue
            if m["success_400"].shape[0] != n_start:
                continue
            report["vs_start"][name] = compare_to_start(m, start_m, boot_idx)

        def aligned(name):
            return metrics[name] if name in metrics and metrics[name]["success_400"].shape[0] == n_start else None

        # Primary comparisons.
        primary = {}
        if aligned("es_final") is not None:
            primary["es_final_minus_start"] = {
                key: paired_stats(metrics["es_final"][key] - start_m[key], boot_idx) for key in ("success_400", "J", "success_200", "success_300")
            }
        if aligned("es_offset") is not None:
            primary["es_offset_minus_start"] = {
                key: paired_stats(metrics["es_offset"][key] - start_m[key], boot_idx) for key in ("success_400", "J", "success_200", "success_300")
            }
        if aligned("es_final") is not None and aligned("es_minus_offset") is not None:
            primary["es_final_minus_es_minus_offset"] = {
                key: paired_stats(metrics["es_final"][key] - metrics["es_minus_offset"][key], boot_idx)
                for key in ("success_400", "J", "success_200", "success_300")
            }
        for direction in DIRECTIONS:
            pos = aligned(f"{direction}_pos_0.05")
            if pos is not None:
                primary[f"{direction}_delta_plus_0.05"] = {
                    key: paired_stats(pos[key] - start_m[key], boot_idx) for key in ("success_400", "J", "success_200", "success_300")
                }
        if aligned("dq_pos_0.05") is not None and aligned("old_pos_0.05") is not None:
            primary["dq_minus_old_pos_0.05"] = {
                key: paired_stats(metrics["dq_pos_0.05"][key] - metrics["old_pos_0.05"][key], boot_idx)
                for key in ("success_400", "J", "success_200", "success_300")
            }
        if aligned("new_pos_0.05") is not None and aligned("old_pos_0.05") is not None:
            primary["new_minus_old_pos_0.05"] = {
                key: paired_stats(metrics["new_pos_0.05"][key] - metrics["old_pos_0.05"][key], boot_idx)
                for key in ("success_400", "J", "success_200", "success_300")
            }
        report["primary"] = primary

        radii = ["0.05", "0.10"]
        if any(name.endswith("_0.02") for name in loaded):
            radii.append("0.02")
        for radius in radii:
            for direction in DIRECTIONS:
                pos_n = f"{direction}_pos_{radius}"
                neg_n = f"{direction}_neg_{radius}"
                if aligned(pos_n) is None or aligned(neg_n) is None:
                    continue
                block = {}
                for key in ("success_400", "J", "success_200", "success_300"):
                    yp = metrics[pos_n][key]
                    yn = metrics[neg_n][key]
                    y0 = start_m[key]
                    block[key] = {
                        "delta_plus": paired_stats(yp - y0, boot_idx),
                        "delta_minus": paired_stats(yn - y0, boot_idx),
                        "plus_minus_neg": paired_stats(yp - yn, boot_idx),
                        "D_odd": paired_stats((yp - yn) / 2.0, boot_idx),
                        "D_even": paired_stats((yp + yn) / 2.0 - y0, boot_idx),
                    }
                    # identities
                    dp = block[key]["delta_plus"]["mean"]
                    dm = block[key]["delta_minus"]["mean"]
                    block[key]["identity_odd"] = abs(block[key]["D_odd"]["mean"] - 0.5 * (dp - dm))
                    block[key]["identity_even"] = abs(block[key]["D_even"]["mean"] - 0.5 * (dp + dm))
                report["direction_effects"][f"{direction}_{radius}"] = block

        def pair_diff(a_name, b_name, label):
            if aligned(a_name) is None or aligned(b_name) is None:
                report["paired_directions"][label] = {"missing": [n for n in (a_name, b_name) if aligned(n) is None]}
                return
            report["paired_directions"][label] = {
                key: paired_stats(metrics[a_name][key] - metrics[b_name][key], boot_idx)
                for key in ("success_400", "J", "success_200", "success_300")
            }

        for radius in radii:
            pair_diff(f"dq_pos_{radius}", f"old_pos_{radius}", f"dq_minus_old_pos_{radius}")
            pair_diff(f"new_pos_{radius}", f"old_pos_{radius}", f"new_minus_old_pos_{radius}")
            pair_diff(f"dq_pos_{radius}", f"rand_pos_{radius}", f"dq_minus_rand_pos_{radius}")
            # D_odd differences
            for left, right, label in (
                ("dq", "old", f"dq_minus_old_Dodd_{radius}"),
                ("new", "old", f"new_minus_old_Dodd_{radius}"),
                ("dq", "rand", f"dq_minus_rand_Dodd_{radius}"),
            ):
                lp, ln = aligned(f"{left}_pos_{radius}"), aligned(f"{left}_neg_{radius}")
                rp, rn = aligned(f"{right}_pos_{radius}"), aligned(f"{right}_neg_{radius}")
                if None in (lp, ln, rp, rn):
                    report["paired_directions"][label] = {"missing": True}
                    continue
                report["paired_directions"][label] = {
                    key: paired_stats(
                        (metrics[f"{left}_pos_{radius}"][key] - metrics[f"{left}_neg_{radius}"][key]) / 2.0
                        - (metrics[f"{right}_pos_{radius}"][key] - metrics[f"{right}_neg_{radius}"][key]) / 2.0,
                        boot_idx,
                    )
                    for key in ("success_400", "J", "success_200", "success_300")
                }

    atomic_write_json(root / "report.json", report)
    atomic_write_text(root / "report.md", render_report_md(report))
    return report


def render_report_md(report: dict) -> str:
    lines = []
    lines.append("# M3 方向诊断报告")
    lines.append("")
    mismatch = report.get("start_repeat_mismatch_scenes")
    if mismatch:
        lines.append(f"**起点重现核对：有 {mismatch} 个场景的成功或步数与 start 不一致。**")
        lines.append("")
    elif mismatch == 0:
        lines.append("起点重现核对：start_repeat 与 start 的成功和步数逐场景相同。")
        lines.append("")
    lines.append(report.get("note", ""))
    lines.append("")
    if report.get("missing_groups"):
        lines.append("未完成的组：" + "、".join(report["missing_groups"]) + "。缺失组不按 0 计入。")
        lines.append("")
    if report.get("exploratory_groups"):
        lines.append("探索性组：" + "、".join(report["exploratory_groups"]) + "。")
        lines.append("")
    lines.append("## 主比较")
    lines.append("")
    lines.append("主指标为 400 步内成功率，第二指标为折扣回报 J。200 步与 300 步内成功率为描述性。")
    lines.append("")
    primary_order = [
        ("es_final_minus_start", "1. es_final − start"),
        ("es_offset_minus_start", "2a. es_offset − start"),
        ("es_final_minus_es_minus_offset", "2b. es_final − es_minus_offset"),
        ("dq_delta_plus_0.05", "3a. 幅度 0.05 时 dq 的 Δ+"),
        ("old_delta_plus_0.05", "3b. 幅度 0.05 时 old 的 Δ+"),
        ("new_delta_plus_0.05", "3c. 幅度 0.05 时 new 的 Δ+"),
        ("rand_delta_plus_0.05", "3d. 幅度 0.05 时 rand 的 Δ+"),
        ("dq_minus_old_pos_0.05", "4. 幅度 0.05 正向 dq − old"),
        ("new_minus_old_pos_0.05", "5. 幅度 0.05 正向 new − old"),
    ]
    primary = report.get("primary") or {}
    for key, title in primary_order:
        lines.append(f"### {title}")
        block = primary.get(key)
        if not block:
            lines.append("缺失，未完成。")
            lines.append("")
            continue
        lines.append(f"- 主指标 400 步内成功率：{interval_text(block['success_400'])}")
        lines.append(f"- 第二指标 J：{interval_text(block['J'])}")
        lines.append(f"- 描述性 200 步内成功率：{interval_text(block['success_200'])}")
        lines.append(f"- 描述性 300 步内成功率：{interval_text(block['success_300'])}")
        lines.append("")
    lines.append("## 各组原始数值")
    lines.append("")
    for name, row in (report.get("groups") or {}).items():
        tag = "（探索性）" if name in (report.get("exploratory_groups") or []) or name.endswith("_0.02") else ""
        lines.append(
            f"- {name}{tag}：成功 {row['successes']}/{row['n']}，"
            f"400 步成功率 {row['success_rate_400']:.6g}，J {row['J']:.6g}，"
            f"200 步 {row['success_200']:.6g}，300 步 {row['success_300']:.6g}，"
            f"平均成功用时 {row['mean_success_length']}，"
            f"闭环 RMS {row['closed_loop_rms']}，限幅比例 {row['osc_overflow_rate']}，"
            f"夹爪翻转 {row['gripper_sign_flip_rate']}"
        )
    lines.append("")
    lines.append("## 相对 start 的配对比较")
    lines.append("")
    for name, block in (report.get("vs_start") or {}).items():
        tag = "（探索性）" if name in (report.get("exploratory_groups") or []) or "_0.02" in name else ""
        lines.append(f"### {name} − start{tag}")
        lines.append(f"- 400 步内成功率：{interval_text(block['success_400'])}")
        lines.append(f"- J：{interval_text(block['J'])}")
        lines.append(f"- 描述性 200 步：{interval_text(block['success_200'])}")
        lines.append(f"- 描述性 300 步：{interval_text(block['success_300'])}")
        lines.append(f"- 新增成功 {block['gained_success']}，丢失成功 {block['lost_success']}，共同成功用时差 {block['both_success_time_diff']}")
        lines.append("")
    lines.append("## 方向正负效应")
    lines.append("")
    for name, block in (report.get("direction_effects") or {}).items():
        tag = "（探索性）" if name.endswith("_0.02") else ""
        lines.append(f"### {name}{tag}")
        for metric, label in (("success_400", "主指标"), ("J", "第二指标"), ("success_200", "描述性"), ("success_300", "描述性")):
            item = block[metric]
            lines.append(
                f"- {label} {metric}：Δ+ {interval_text(item['delta_plus'])}；"
                f"Δ− {interval_text(item['delta_minus'])}；"
                f"E[Y+−Y−] {interval_text(item['plus_minus_neg'])}；"
                f"D_odd {interval_text(item['D_odd'])}；"
                f"D_even {interval_text(item['D_even'])}"
            )
        lines.append("")
    lines.append("## 方向之间的配对差")
    lines.append("")
    for name, block in (report.get("paired_directions") or {}).items():
        tag = "（探索性）" if name.endswith("_0.02") or "_0.02" in name else ""
        lines.append(f"### {name}{tag}")
        if block.get("missing"):
            lines.append("缺失，未完成。")
        else:
            lines.append(f"- 主指标：{interval_text(block['success_400'])}")
            lines.append(f"- 第二指标 J：{interval_text(block['J'])}")
            lines.append(f"- 描述性 200 步：{interval_text(block['success_200'])}")
            lines.append(f"- 描述性 300 步：{interval_text(block['success_300'])}")
        lines.append("")
    lines.append("## 还原核对")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(report.get("restore"), indent=2, ensure_ascii=False, default=json_default))
    lines.append("```")
    lines.append("")
    lines.append("## 幅度匹配与附带统计")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps({"amplitude": report.get("amplitude"), "extras": report.get("extras")}, indent=2, ensure_ascii=False, default=json_default))
    lines.append("```")
    lines.append("")
    lines.append("## 全程共享占比")
    lines.append("")
    if report.get("chi") is None:
        lines.append("chi 结果缺失。")
    else:
        lines.append("```json")
        lines.append(json.dumps(report.get("chi"), indent=2, ensure_ascii=False, default=json_default))
        lines.append("```")
    lines.append("")
    return "\n".join(lines) + "\n"


def apply_env_exports(gpu: int) -> str:
    parts = [
        f"CUDA_VISIBLE_DEVICES={int(gpu)}",
        "MUJOCO_GL=egl",
        f"MUJOCO_EGL_DEVICE_ID={int(gpu)}",
        "__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json",
        "WANDB_MODE=disabled",
        "PYTHONDONTWRITEBYTECODE=1",
        "OMP_NUM_THREADS=4",
        "MKL_NUM_THREADS=4",
        "OPENBLAS_NUM_THREADS=4",
        f"PYTHONPATH={REPO_ROOT}:{FPO_ROOT}:{DOCS_ROOT}",
    ]
    return " ".join(parts)


def print_tmux(out: Path) -> None:
    py = str(PYTHON)
    script = str(REPO_ROOT / "scripts" / "m3_direction_probe.py")
    out = Path(out).resolve()
    log_dir = LOG_DIR
    jobs = [
        (1, "prep", True),
        (1, "w1", False),
        (0, "w0", False),
        (0, "w2", False),
    ]
    print("# M3 direction diagnosis. Printed only; nothing is launched.")
    print(f"mkdir -p {log_dir} {out}")
    print(f"rm -f {out}/prepare.failed")
    prepare_cmd = f"{py} -B {script} prepare --out {out}"
    chi_cmd = f"{py} -B {script} chi --out {out}"
    worker_cmd = f"{py} -B {script} worker --out {out}"
    for gpu, tag, do_prepare in jobs:
        session = f"m3diag_gpu{gpu}_{tag}"
        log = log_dir / f"m3_direction_probe_gpu{gpu}_{tag}.log"
        env = apply_env_exports(gpu)
        if do_prepare:
            inner = (
                f"{{ test -f {out}/prepare.json || {prepare_cmd}; }} && "
                f"{{ {chi_cmd}; {worker_cmd}; }}"
            )
        else:
            inner = worker_cmd
        body = f"{{ {inner}; }}"
        cmd = (
            f"tmux new-session -d -s {session} "
            f"\"cd {REPO_ROOT} && export {env} && {body} >> {log} 2>&1\""
        )
        print(cmd)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="M3 direction diagnosis probe")
    parser.add_argument("--print-tmux", action="store_true")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    sub = parser.add_subparsers(dest="cmd")

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--out", default=str(DEFAULT_OUT))
    p_prep.add_argument("--config", default=str(DEFAULT_CONFIG))
    p_prep.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p_prep.add_argument("--n-scenes", type=int, default=N_SCENES_DEFAULT)
    p_prep.add_argument("--allow-busy", action="store_true")
    p_prep.add_argument("--es-ckpt", default=str(DEFAULT_ES_CKPT))

    p_worker = sub.add_parser("worker")
    p_worker.add_argument("--out", default=str(DEFAULT_OUT))
    p_worker.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p_worker.add_argument("--groups", default=None)
    p_worker.add_argument("--scene-set", default="main", choices=("main", "confirm"))
    p_worker.add_argument("--allow-busy", action="store_true")

    p_chi = sub.add_parser("chi")
    p_chi.add_argument("--out", default=str(DEFAULT_OUT))
    p_chi.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p_chi.add_argument("--phase1-root", default=str(PHASE1_ROOT))

    p_rep = sub.add_parser("report")
    p_rep.add_argument("--out", default=str(DEFAULT_OUT))
    p_rep.add_argument("--scene-set", default="main", choices=("main", "confirm"))
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.print_tmux:
        print_tmux(Path(args.out))
        return
    if not args.cmd:
        parser.error("need a subcommand or --print-tmux")
    install_interrupt_handlers()
    out = Path(args.out)
    if args.cmd == "prepare":
        check_launch_guards(args.device, args.allow_busy)
        device = resolve_device(args.device)
        try:
            prepare_run(
                out=out,
                config_path=Path(args.config),
                device=device,
                n_scenes=int(args.n_scenes),
                es_ckpt=Path(args.es_ckpt),
            )
        except ProbeError as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(1) from exc
        return
    if args.cmd == "worker":
        check_launch_guards(args.device, args.allow_busy)
        device = resolve_device(args.device)
        groups = None if not args.groups else [g.strip() for g in args.groups.split(",") if g.strip()]
        try:
            worker_run(out=out, device=device, groups=groups, scene_set=args.scene_set)
        except ProbeError as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(1) from exc
        return
    if args.cmd == "chi":
        device = resolve_device(args.device)
        chi_run(out=out, device=device, phase1_root=Path(args.phase1_root))
        return
    if args.cmd == "report":
        write_report(out, scene_set=args.scene_set)
        return
    parser.error(f"unknown command {args.cmd}")


if __name__ == "__main__":
    main()
