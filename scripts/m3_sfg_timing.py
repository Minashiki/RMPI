#!/usr/bin/env python
"""SFG timing after speedups: short warmup critic, one train round, one 60k round."""
from __future__ import annotations

import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(REPO),
    str(REPO / "third_party" / "fpo-control" / "manipulation_experiments"),
    str(REPO / "Docs" / "response_matched_policy_improvement"),
]

from rmpi_square.config import load_config
from rmpi_square.critics import CriticBundle
from rmpi_square.data import ReplayBuffer, flatten_decisions
from rmpi_square.envs import SyncVectorSquare, render_device_id
from rmpi_square.eval import evaluate_policy
from rmpi_square.fpo_policy import load_adapter
from rmpi_square.methods.common import isotropic_law
from rmpi_square.methods.sfg import SFGMethod
from rmpi_square.rollout import collect_round
from rmpi_square.train import encode_batch


def rss_mb() -> float:
    with open("/proc/self/status") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def dump(path: Path, records: list) -> None:
    path.write_text(json.dumps(records, indent=2, default=str))


def prefill_replay(replay: ReplayBuffer, adapter, target: int) -> None:
    src = list(replay.decisions)
    if not src:
        raise RuntimeError("cannot prefill an empty replay")
    shift = 1_000_000
    while len(replay) < target:
        clones = []
        for dec in src:
            cloned = deepcopy(dec)
            cloned.episode = int(dec.episode) + shift
            cloned.feat = None
            cloned.critic_feat = None
            cloned.next_feat = None
            clones.append(cloned)
        replay.add_decisions_for_test(clones)
        replay.cache_features(lambda batch: encode_batch(adapter, batch))
        shift += 1_000_000


def main() -> None:
    out = REPO / "runs" / "M3" / "timing" / "sfg"
    out.mkdir(parents=True, exist_ok=True)
    record_path = out / "timing.json"
    cfg = load_config(REPO / "configs" / "m3_square.yaml")
    cfg["seed"] = 100
    torch.set_num_threads(int(cfg.get("cpu_threads", 4)))
    device = "cuda"
    adapter = load_adapter(device=device, n_action_steps=16, zero_sampling=True, source="ema_safetensors")
    dummy = adapter.encode(
        {
            "observation.state": torch.zeros(1, 9, device=adapter.device),
            "observation.images.agentview": torch.zeros(1, 3, 84, 84, device=adapter.device),
        }
    )
    critics = CriticBundle(int(dummy.shape[-1]), action_dim=112, device=device, seed=100)
    method = SFGMethod(cfg, adapter, critics, device)
    vec = SyncVectorSquare(int(cfg["num_envs"]), camera_size=84, render_gpu_device_id=render_device_id())
    replay = ReplayBuffer(gamma=float(cfg["gamma"]))
    iso = isotropic_law(adapter.D, adapter.device, adapter.dtype)
    torch.cuda.reset_peak_memory_stats()
    records = []
    env_steps = 0
    episode_id = 0
    n = int(cfg["n_episodes"])
    try:
        t_eval = time.perf_counter()
        ev = evaluate_policy(vec, adapter, method.theta, n_scenes=200, eval_set="formal")
        eval_s = time.perf_counter() - t_eval
        records.append({"phase": "eval0", "seconds": eval_s, "successes": ev["successes"], "rss_mb": rss_mb()})
        dump(record_path, records)
        print(f"eval0 {ev['successes']}/200 {eval_s:.1f}s", flush=True)

        for w in range(int(cfg["warmup_rounds"])):
            t0 = time.perf_counter()
            episodes, stats = collect_round(
                vec=vec, adapter=adapter, theta=method.theta, train_seed=100, round_idx=w,
                n_episodes=n, law=iso, sigma=float(cfg["sigma"]), gamma=float(cfg["gamma"]),
                episode_id0=episode_id,
            )
            collect_s = time.perf_counter() - t0
            episode_id += n
            env_steps += int(stats["env_steps"])
            t1 = time.perf_counter()
            replay.add_episodes(episodes)
            replay.cache_features(lambda batch: encode_batch(adapter, batch))
            cache_s = time.perf_counter() - t1
            rec = {
                "phase": "warmup",
                "round": w,
                "env_steps_cum": env_steps,
                "round_env_steps": int(stats["env_steps"]),
                "collect_s": collect_s,
                "cache_s": cache_s,
                "n_decisions": len(flatten_decisions(episodes)),
                "rss_mb": rss_mb(),
                "successes": stats["successes"],
                "mean_length": stats["mean_length"],
            }
            records.append(rec)
            dump(record_path, records)
            print(json.dumps(rec), flush=True)

        method.bind_replay(replay)
        method._build_probe_set(replay)
        warm_steps = 2000
        t0 = time.perf_counter()
        losses = []
        for _ in range(warm_steps):
            losses.append(method._critic_update(replay)["q_loss"])
        warm_s = time.perf_counter() - t0
        rec = {
            "phase": "warmup_critic",
            "q_steps": warm_steps,
            "full_W": env_steps,
            "critic_s": warm_s,
            "per_update_s": warm_s / warm_steps,
            "extrapolated_full_W_s": (warm_s / warm_steps) * env_steps,
            "q_loss": float(sum(losses) / len(losses)),
            "probe_size": int(method.probe_cond.shape[0]),
            "gpu_mem_allocated_mb": torch.cuda.memory_allocated() / (1024 ** 2),
            "gpu_mem_peak_mb": torch.cuda.max_memory_allocated() / (1024 ** 2),
            "rss_mb": rss_mb(),
        }
        records.append(rec)
        dump(record_path, records)
        print(json.dumps(rec), flush=True)

        def train_round(round_idx: int, phase: str) -> dict:
            nonlocal env_steps, episode_id
            t0 = time.perf_counter()
            episodes, stats = collect_round(
                vec=vec, adapter=adapter, theta=method.theta, train_seed=100, round_idx=round_idx,
                n_episodes=n, law=iso, sigma=float(cfg["sigma"]), gamma=float(cfg["gamma"]),
                episode_id0=episode_id,
            )
            collect_s = time.perf_counter() - t0
            episode_id += n
            env_steps += int(stats["env_steps"])
            replay.add_episodes(episodes)
            replay.cache_features(lambda batch: encode_batch(adapter, batch))
            method.bind_replay(replay)
            t1 = time.perf_counter()
            _, info = method.end_round(episodes)
            update_s = time.perf_counter() - t1
            rec = {
                "phase": phase,
                "round": round_idx,
                "env_steps_cum": env_steps,
                "round_env_steps": int(stats["env_steps"]),
                "replay_n": len(replay),
                "collect_s": collect_s,
                "update_s": update_s,
                "critic_s": info["critic_s"],
                "actor_s": info["actor_s"],
                "proj_s": info["proj_s"],
                "q_steps": info["q_steps"],
                "actor_steps": info["actor_steps"],
                "critic_per_update_s": info["critic_s"] / max(info["q_steps"], 1),
                "actor_per_update_s": info["actor_s"] / max(info["actor_steps"], 1),
                "commit_count": info["commit_count"],
                "projection_rate": info["projection_rate"],
                "commit_d_mean": info["commit_d_mean"],
                "commit_d_committed_mean": info["commit_d_committed_mean"],
                "commit_alpha_mean": info["commit_alpha_mean"],
                "gpu_mem_allocated_mb": torch.cuda.memory_allocated() / (1024 ** 2),
                "gpu_mem_peak_mb": torch.cuda.max_memory_allocated() / (1024 ** 2),
                "rss_mb": rss_mb(),
                "replay_memory": replay.memory_bytes(),
            }
            return rec

        rec = train_round(int(cfg["warmup_rounds"]), "train")
        records.append(rec)
        dump(record_path, records)
        print(json.dumps(rec), flush=True)

        def vram_probe(label: str) -> dict:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            for _ in range(8):
                method._critic_update(replay)
                method._actor_update(replay)
            torch.cuda.synchronize()
            return {
                "phase": "vram",
                "label": label,
                "replay_n": len(replay),
                "gpu_mem_allocated_mb": torch.cuda.memory_allocated() / (1024 ** 2),
                "gpu_mem_peak_mb": torch.cuda.max_memory_allocated() / (1024 ** 2),
                "rss_mb": rss_mb(),
            }

        if len(replay) < 3000:
            prefill_replay(replay, adapter, 3000)
            method.bind_replay(replay)
        rec = vram_probe("replay_3k")
        records.append(rec)
        dump(record_path, records)
        print(json.dumps(rec), flush=True)

        t_pref = time.perf_counter()
        prefill_replay(replay, adapter, 64000)
        method.bind_replay(replay)
        prefill_s = time.perf_counter() - t_pref
        rec = {
            "phase": "prefill",
            "replay_n": len(replay),
            "prefill_s": prefill_s,
            "gpu_mem_allocated_mb": torch.cuda.memory_allocated() / (1024 ** 2),
            "gpu_mem_peak_mb": torch.cuda.max_memory_allocated() / (1024 ** 2),
            "rss_mb": rss_mb(),
            "replay_memory": replay.memory_bytes(),
        }
        records.append(rec)
        dump(record_path, records)
        print(json.dumps(rec), flush=True)

        rec = vram_probe("after_prefill_64k")
        records.append(rec)
        dump(record_path, records)
        print(json.dumps(rec), flush=True)

        rec = train_round(int(cfg["warmup_rounds"]) + 1, "train_60k")
        rec["prefill_s"] = prefill_s
        records.append(rec)
        dump(record_path, records)
        print(json.dumps(rec), flush=True)
    finally:
        vec.close()


if __name__ == "__main__":
    main()
