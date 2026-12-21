#!/usr/bin/env python
"""M2 shared online training entry."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from rmpi_square.config import REPO_ROOT, load_config
from rmpi_square.crn import torch_generator
from rmpi_square.critics import CriticBundle
from rmpi_square.data import ReplayBuffer, flatten_decisions
from rmpi_square.envs import SyncVectorSquare, render_device_id
from rmpi_square.eval import evaluate_policy, trapezoid_auc
from rmpi_square.fpo_policy import load_adapter, snapshot_with_theta
from rmpi_square.methods.common import action_diagnostics, isotropic_law, next_clean_actions_for_replay
from rmpi_square.methods.registry import make_method
from rmpi_square.rollout import collect_round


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
    return str(obj)


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(row, default=json_default) + "\n")


def cleanup_run_outputs(out: Path) -> None:
    """Remove previous run files in this output directory. Do not recurse."""
    for name in ("metrics.jsonl", "eval.jsonl", "summary.json", "failure.json"):
        path = out / name
        if path.is_file():
            path.unlink()
    for path in out.glob("theta_step_*.safetensors"):
        if path.is_file() and path.parent == out:
            path.unlink()


def write_failure(out: Path, payload: dict) -> None:
    (out / "failure.json").write_text(json.dumps(payload, indent=2, default=json_default))


def encode_batch(adapter, batch):
    return adapter.encode({k: v.to(adapter.device) for k, v in batch.items()})


def maybe_eval(state, force: bool = False, allow_duplicate: bool = False) -> None:
    if state.get("no_eval"):
        return
    cfg = state["cfg"]
    steps = state["env_steps"]
    every = int(cfg.get("eval_every_steps") or 0)
    due = force
    if every > 0:
        crossed = steps // every
        if crossed > state["last_eval_bucket"] and steps > 0:
            due = True
            state["last_eval_bucket"] = crossed
    if not due:
        return
    if (not allow_duplicate) and state.get("last_eval_steps") == int(steps):
        return
    t0 = time.perf_counter()
    result = evaluate_policy(
        state["vec"],
        state["adapter"],
        state["method"].theta,
        n_scenes=int(cfg["eval_scenes"]),
        max_steps=int(cfg["horizon_steps"]),
        chunk=int(cfg["n_action_steps"]),
        eval_set=str(cfg.get("eval_set", "formal")),
    )
    result["seconds"] = time.perf_counter() - t0
    result["env_steps"] = int(steps)
    result["round"] = int(state["round_idx"])
    append_jsonl(state["eval_path"], result)
    state["eval_curve"].append((float(steps), float(result["success_rate"])))
    ckpt = snapshot_with_theta(state["adapter"], state["method"].theta)
    save_file({k: v.contiguous() for k, v in ckpt.items()}, str(state["out"] / f"theta_step_{steps}.safetensors"))
    state["eval_s"] += result["seconds"]
    state["last_eval_steps"] = int(steps)
    print(
        f"eval steps={steps} success={result['successes']}/{result['n']} "
        f"rate={result['success_rate']:.3f} time={result['seconds']:.1f}s",
        flush=True,
    )


def cache_new_episodes(state, episodes) -> float:
    t0 = time.perf_counter()
    state["replay"].add_episodes(episodes)
    state["replay"].cache_features(lambda batch: encode_batch(state["adapter"], batch))
    return time.perf_counter() - t0


def train_models(state, first: bool) -> dict:
    cfg = state["cfg"]
    method = state["method"]
    replay = state["replay"]
    info = {"q_steps": 0, "v_steps": 0, "q_loss": 0.0, "v_loss": 0.0}
    if len(replay) == 0:
        return info
    replay.cache_features(lambda batch: encode_batch(state["adapter"], batch))
    steps = int(cfg["critic_warmup_steps"] if first else cfg["critic_steps"])
    batch = int(cfg["batch_size"])
    t0 = time.perf_counter()
    if method.trains_v:
        info.update(
            state["critics"].train_value(
                replay,
                steps,
                batch,
                float(cfg["gamma"]),
                state["gen_v"],
                horizon_steps=int(cfg["horizon_steps"]),
            )
        )
    if method.trains_q:
        nxt = next_clean_actions_for_replay(state["adapter"], method.theta, replay)
        info.update(
            state["critics"].train_critics(
                replay, nxt, steps, batch, float(cfg["gamma"]), state["gen_q1"], state["gen_q2"]
            )
        )
    info["train_s"] = time.perf_counter() - t0
    return info


def run_collect(state, n_episodes: int, law, es_params=None) -> tuple[list, dict]:
    episodes, stats = collect_round(
        vec=state["vec"],
        adapter=state["adapter"],
        theta=state["method"].theta,
        train_seed=int(state["cfg"]["seed"]),
        round_idx=int(state["round_idx"]),
        n_episodes=n_episodes,
        law=law,
        sigma=float(state["cfg"]["sigma"]),
        gamma=float(state["cfg"]["gamma"]),
        episode_id0=state["episode_id"],
        es_params=es_params,
        max_steps=int(state["cfg"]["horizon_steps"]),
        chunk=int(state["cfg"]["n_action_steps"]),
    )
    state["episode_id"] += n_episodes
    state["env_steps"] += int(stats["env_steps"])
    state["online_success"] += int(stats["successes"])
    state["online_episodes"] += int(stats["n_episodes"])
    return episodes, stats


def resolve_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    if requested != "cuda":
        raise ValueError(f"unknown device {requested}")
    if not torch.cuda.is_available():
        print("CUDA is required for training; pass --device cpu only for debugging.", file=sys.stderr)
        raise SystemExit(1)
    return "cuda"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--eval-end-only", action="store_true")
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["seed"] = int(args.seed)
    cfg["method"] = args.method
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    cleanup_run_outputs(out)
    (out / "config.json").write_text(json.dumps({k: v for k, v in cfg.items() if not str(k).startswith("_")}, indent=2, default=json_default))
    (out / "git_hash.txt").write_text(git_hash() + "\n")

    torch.set_num_threads(int(cfg["cpu_threads"]))
    print(
        f"cpu_threads={int(cfg['cpu_threads'])} torch_num_threads={torch.get_num_threads()}",
        flush=True,
    )
    vec = None
    state = {"env_steps": 0, "round_idx": 0}
    try:
        device = resolve_device(args.device)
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
            seed=int(args.seed),
            lr=float(cfg["critic_lr"]),
            tau=float(cfg["target_tau"]),
        )
        method = make_method(args.method, cfg, adapter, critics, device)
        vec = SyncVectorSquare(
            int(cfg["num_envs"]),
            camera_size=int(cfg.get("camera_size", 84)),
            render_gpu_device_id=render_device_id(),
        )
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        state = {
            "cfg": cfg,
            "adapter": adapter,
            "critics": critics,
            "method": method,
            "vec": vec,
            "replay": ReplayBuffer(gamma=float(cfg["gamma"])),
            "out": out,
            "eval_path": out / "eval.jsonl",
            "metrics_path": out / "metrics.jsonl",
            "env_steps": 0,
            "round_idx": 0,
            "episode_id": 0,
            "eval_curve": [],
            "last_eval_bucket": 0,
            "last_eval_steps": None,
            "eval_s": 0.0,
            "online_success": 0,
            "online_episodes": 0,
            "gen_v": torch_generator(args.seed, 21),
            "gen_q1": torch_generator(args.seed, 22),
            "gen_q2": torch_generator(args.seed, 23),
            "first_train": True,
            "no_eval": bool(args.no_eval),
            "device": device,
        }
        metrics_path = state["metrics_path"]

        def peak_mb() -> float:
            if device == "cuda" and torch.cuda.is_available():
                return torch.cuda.max_memory_allocated() / (1024**2)
            return 0.0

        maybe_eval(state, force=True)
        if args.method == "frozen":
            maybe_eval(state, force=True, allow_duplicate=True)
            append_jsonl(
                metrics_path,
                {
                    "round": 0,
                    "phase": "frozen",
                    "env_steps": 0,
                    "n_episodes": 0,
                    "successes": 0,
                    "mean_length": 0.0,
                    "reason": "frozen",
                    "scale": 0.0,
                    "kl": 0.0,
                    "action_rms": 0.0,
                    "first_derivative": 0.0,
                    "snr_proxy": 0.0,
                    "calls": 0,
                    "param_rms": 0.0,
                    "trace_ratio": 1.0,
                    "sim_s": 0.0,
                    "infer_s": 0.0,
                    "train_s": 0.0,
                    "direction_s": 0.0,
                    "update_s": 0.0,
                    "cache_s": 0.0,
                    "eval_s": state["eval_s"],
                    "gpu_mem_peak_mb": peak_mb(),
                    "osc_overflow_rate": 0.0,
                    "osc_overflow_rate_per_channel": [0.0] * 6,
                    "gripper_sign_flip_rate": 0.0,
                    "whitened_response_energy_share": None,
                    "replay_max_abs": 0.0,
                    "n_directions": 0,
                    "direction_diag": [],
                },
            )
            summary = {
                "method": args.method,
                "seed": args.seed,
                "env_steps": 0,
                "end_steps": 0,
                "auc": trapezoid_auc(state["eval_curve"], float(cfg["budget_steps"])),
                "final_success": state["eval_curve"][-1][1] if state["eval_curve"] else None,
            }
            (out / "summary.json").write_text(json.dumps(summary, indent=2))
            return

        n = int(cfg["n_episodes"])
        iso = isotropic_law(adapter.D, adapter.device, adapter.dtype)
        warmup_rounds = int(cfg["warmup_rounds"])
        max_rounds = args.max_rounds if args.max_rounds is not None else cfg.get("max_train_rounds")
        trained_rounds = 0
        budget = int(cfg["budget_steps"])

        for w in range(warmup_rounds):
            if state["env_steps"] >= budget:
                break
            state["round_idx"] = w
            episodes, stats = run_collect(state, n, iso, es_params=None)
            flat = flatten_decisions(episodes)
            cache_s = cache_new_episodes(state, episodes)
            row = {
                "round": w,
                "phase": "warmup",
                "env_steps": state["env_steps"],
                "n_episodes": stats["n_episodes"],
                "successes": stats["successes"],
                "mean_length": stats["mean_length"],
                "reason": "warmup",
                "scale": 0.0,
                "kl": 0.0,
                "action_rms": 0.0,
                "first_derivative": 0.0,
                "snr_proxy": 0.0,
                "calls": 0,
                "param_rms": 0.0,
                "trace_ratio": 1.0,
                "sim_s": stats["sim_s"],
                "infer_s": stats["infer_s"],
                "train_s": 0.0,
                "direction_s": 0.0,
                "update_s": 0.0,
                "cache_s": cache_s,
                "eval_s": 0.0,
                "gpu_mem_peak_mb": peak_mb(),
                "n_decisions": len(flat),
                **action_diagnostics(flat, float(cfg["sigma"])),
                "n_directions": 0,
                "direction_diag": [],
                "replay_max_abs": None,
                "whitened_response_energy_share": None,
            }
            append_jsonl(metrics_path, row)
            print(f"warmup round={w} steps={state['env_steps']} success={stats['successes']}/{n}", flush=True)
            if not args.eval_end_only:
                maybe_eval(state, force=False)

        if hasattr(method, "after_warmup"):
            method.bind_replay(state["replay"])
            t_warm_q = time.perf_counter()
            warm_q = method.after_warmup(state["replay"], int(state["env_steps"]))
            warm_q_s = time.perf_counter() - t_warm_q
            append_jsonl(
                metrics_path,
                {
                    "round": warmup_rounds,
                    "phase": "sfg_warmup_critic",
                    "env_steps": state["env_steps"],
                    "n_episodes": 0,
                    "successes": 0,
                    "mean_length": 0.0,
                    "reason": "sfg_warmup_critic",
                    "q_steps": warm_q.get("q_steps", 0),
                    "q_loss": warm_q.get("q_loss", 0.0),
                    "critic_s": warm_q.get("critic_s", warm_q_s),
                    "probe_size": warm_q.get("probe_size", 0),
                    "train_s": warm_q_s,
                    "gpu_mem_peak_mb": peak_mb(),
                },
            )
            print(
                f"sfg warmup critic steps={warm_q.get('q_steps')} "
                f"probe={warm_q.get('probe_size')} time={warm_q_s:.1f}s",
                flush=True,
            )

        round_idx = warmup_rounds
        while state["env_steps"] < budget:
            if max_rounds is not None and trained_rounds >= max_rounds:
                break
            state["round_idx"] = round_idx
            t_train = time.perf_counter()
            train_info = train_models(state, first=state["first_train"])
            state["first_train"] = False
            train_s = time.perf_counter() - t_train
            t_dir = time.perf_counter()
            method.begin_round(state["replay"], round_idx)
            direction_s = time.perf_counter() - t_dir
            law = method.law if method.law is not None else iso
            es_params = getattr(method, "es_params", None)
            episodes, stats = run_collect(state, n, law, es_params=es_params)
            cache_s = cache_new_episodes(state, episodes)
            if hasattr(method, "bind_replay"):
                method.bind_replay(state["replay"])
            t_upd = time.perf_counter()
            _theta, update_info = method.end_round(episodes)
            update_s = time.perf_counter() - t_upd
            eval_before = state["eval_s"]
            if not args.eval_end_only:
                maybe_eval(state, force=False)
            row = {
                "round": round_idx,
                "phase": "train",
                "env_steps": state["env_steps"],
                "n_episodes": stats["n_episodes"],
                "successes": stats["successes"],
                "mean_length": stats["mean_length"],
                "sim_s": stats["sim_s"],
                "infer_s": stats["infer_s"],
                "train_s": train_s,
                "direction_s": direction_s,
                "update_s": update_s,
                "cache_s": cache_s,
                "eval_s": state["eval_s"] - eval_before,
                "gpu_mem_peak_mb": peak_mb(),
                **{k: update_info.get(k) for k in (
                    "reason", "scale", "kl", "action_rms", "first_derivative", "snr_proxy", "calls",
                    "param_rms", "trace_ratio", "osc_overflow_rate", "osc_overflow_rate_per_channel",
                    "gripper_sign_flip_rate", "whitened_response_energy_share", "replay_max_abs",
                    "n_directions", "direction_diag", "sigma_es", "replay_fail_count",
                )},
                **train_info,
            }
            for key in (
                "q_steps", "q_loss",
                "actor_loss", "abs_q_mean", "actor_steps", "commit_count",
                "commit_d", "commit_d_committed", "commit_alpha", "commit_d_mean",
                "commit_d_committed_mean", "commit_alpha_mean",
                "projection_rate", "commit_paths", "critic_s", "actor_s", "proj_s",
                "critic_updates_total", "actor_updates_total", "commits_total",
                "probe_action_rms",
            ):
                if key in update_info:
                    row[key] = update_info[key]
            append_jsonl(metrics_path, row)
            print(
                f"train round={round_idx} steps={state['env_steps']} success={stats['successes']}/{n} "
                f"reason={update_info.get('reason')} scale={update_info.get('scale')}",
                flush=True,
            )
            trained_rounds += 1
            round_idx += 1

        maybe_eval(state, force=True)
        mem = state["replay"].memory_bytes()
        summary = {
            "method": args.method,
            "seed": args.seed,
            "env_steps": state["env_steps"],
            "end_steps": state["env_steps"],
            "auc": trapezoid_auc(state["eval_curve"], float(cfg["budget_steps"])),
            "final_success": state["eval_curve"][-1][1] if state["eval_curve"] else None,
            "online_success_rate": state["online_success"] / max(state["online_episodes"], 1),
            "replay_memory": mem,
            "eval_curve": state["eval_curve"],
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=json_default))
        print(json.dumps({k: summary[k] for k in ("method", "env_steps", "auc", "final_success")}), flush=True)
    except FloatingPointError as exc:
        write_failure(
            out,
            {
                "reason": "non_finite",
                "quantity": getattr(exc, "quantity", str(exc)),
                "message": str(exc),
                "env_steps": int(state["env_steps"]),
                "round": int(state["round_idx"]),
            },
        )
        raise SystemExit(1) from exc
    except Exception as exc:
        write_failure(
            out,
            {
                "reason": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
                "env_steps": int(state["env_steps"]),
                "round": int(state["round_idx"]),
            },
        )
        raise
    finally:
        if vec is not None:
            vec.close()


if __name__ == "__main__":
    main()
