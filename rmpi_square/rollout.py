"""Synchronous-round data collection."""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
from torch import Tensor

from matched import Law

from rmpi_square.crn import MAX_DECISIONS, eps_bank, train_scene_seed, z_bank
from rmpi_square.data import Decision, EpisodeTape
from rmpi_square.envs import IMAGE_KEY, STATE_KEY, SyncVectorSquare, stack_policy_obs, storage_to_policy_obs
from rmpi_square.fpo_policy import FPOSquareAdapter


def _to_device_obs(obs_list: list[dict[str, np.ndarray]], device) -> dict[str, Tensor]:
    stacked = stack_policy_obs(obs_list)
    return {k: torch.from_numpy(v).to(device) for k, v in stacked.items()}


@torch.no_grad()
def clean_actions(
    adapter: FPOSquareAdapter,
    theta: Tensor,
    obs_list: list[dict[str, np.ndarray]],
    batch_size: int | None = None,
) -> Tensor:
    if not obs_list:
        return torch.zeros(0, adapter.n_action_steps, adapter.action_dim, device=adapter.device, dtype=adapter.dtype)
    batch_size = batch_size or len(obs_list)
    chunks = []
    for start in range(0, len(obs_list), batch_size):
        sl = obs_list[start : start + batch_size]
        obs = _to_device_obs(sl, adapter.device)
        cond = adapter.encode(obs)
        xi = adapter.initial_noise(len(sl))
        chunks.append(adapter.sample(theta.to(dtype=adapter.dtype), cond, xi))
    return torch.cat(chunks, 0)


def unnormalize_chunk(adapter: FPOSquareAdapter, actions: Tensor) -> np.ndarray:
    env = adapter.to_env(actions)
    return env.detach().cpu().numpy()


def collect_round(
    *,
    vec: SyncVectorSquare,
    adapter: FPOSquareAdapter,
    theta: Tensor,
    train_seed: int,
    round_idx: int,
    n_episodes: int,
    law: Law | None,
    sigma: float,
    gamma: float,
    episode_id0: int,
    es_params: list[Tensor] | None = None,
    max_steps: int = 400,
    chunk: int = 16,
) -> tuple[list[EpisodeTape], dict]:
    """Collect n complete episodes in synchronous waves of size num_envs."""
    num_envs = vec.num_envs
    if n_episodes % num_envs != 0:
        raise ValueError("n_episodes must be a multiple of the parallel env count")
    waves = n_episodes // num_envs
    episodes: list[EpisodeTape] = []
    sim_s = 0.0
    infer_s = 0.0
    replay_group = 0
    env_steps = 0
    eye = None
    if law is None and es_params is None:
        dim = chunk * adapter.action_dim
        eye_t = torch.eye(dim, device=adapter.device, dtype=adapter.dtype)
        law = Law(eye_t, eye_t, 1.0)

    for wave in range(waves):
        env_indices = [wave * num_envs + i for i in range(num_envs)]
        scene_seeds = [train_scene_seed(train_seed, round_idx, e) for e in env_indices]
        t0 = time.perf_counter()
        obs_now = vec.reset_scenes(scene_seeds)
        sim_s += time.perf_counter() - t0
        tapes = [
            EpisodeTape(episode=episode_id0 + env_indices[i], scene_seed=scene_seeds[i]) for i in range(num_envs)
        ]
        banks = [eps_bank(train_seed, round_idx, e) for e in env_indices]
        z_list = [z_bank(train_seed, round_idx, e) for e in env_indices]
        active = np.ones(num_envs, dtype=bool)
        elapsed = np.zeros(num_envs, dtype=np.int32)
        decision_idx = np.zeros(num_envs, dtype=np.int32)
        theta_env = []
        for i in range(num_envs):
            if es_params is None:
                theta_env.append(theta)
            else:
                theta_env.append(es_params[env_indices[i]])

        while bool(active.any()):
            active_ids = np.flatnonzero(active)
            t_inf = time.perf_counter()
            bases = [None] * num_envs
            feats = [None] * num_envs
            if es_params is None:
                obs_active = [obs_now[i] for i in active_ids]
                obs_t = _to_device_obs(obs_active, adapter.device)
                with torch.no_grad():
                    cond = adapter.encode(obs_t)
                    xi = adapter.initial_noise(len(obs_active))
                    sampled = adapter.sample(theta.to(dtype=adapter.dtype), cond, xi)
                for local, i in enumerate(active_ids):
                    bases[i] = sampled[local]
                    feats[i] = cond[local].detach().cpu().numpy().astype(np.float32)
            else:
                for i in active_ids:
                    obs_t = _to_device_obs([obs_now[i]], adapter.device)
                    with torch.no_grad():
                        cond = adapter.encode(obs_t)
                        xi = adapter.initial_noise(1)
                        sampled = adapter.sample(theta_env[i].to(dtype=adapter.dtype), cond, xi)
                    bases[i] = sampled[0]
                    feats[i] = cond[0].detach().cpu().numpy().astype(np.float32)
            infer_s += time.perf_counter() - t_inf
            pending: dict[int, dict] = {}
            for i in active_ids:
                d = int(decision_idx[i])
                if d >= MAX_DECISIONS:
                    raise RuntimeError("episode exceeded eps_bank length")
                base = bases[i]
                if es_params is None:
                    eps = torch.from_numpy(banks[i][d]).to(device=adapter.device, dtype=base.dtype)
                    injected = law.inject(eps.unsqueeze(0))[0]
                    request = base + float(sigma) * injected
                    z_rec = None
                else:
                    eps = torch.zeros_like(base)
                    request = base
                    z_rec = z_list[i].copy()
                env_chunk = unnormalize_chunk(adapter, request.unsqueeze(0))[0]
                clean_chunk = unnormalize_chunk(adapter, base.unsqueeze(0))[0]
                pending[i] = {
                    "obs": obs_now[i],
                    "base": base.detach().cpu().numpy().astype(np.float32),
                    "eps": eps.detach().cpu().numpy().astype(np.float32),
                    "request": request.detach().cpu().numpy().astype(np.float32),
                    "env_chunk": env_chunk.astype(np.float32),
                    "clean_chunk": clean_chunk.astype(np.float32),
                    "z": z_rec,
                    "rewards": [],
                    "executed_env": [],
                    "success": False,
                    "timeout": False,
                    "next_obs": None,
                    "elapsed": int(elapsed[i]),
                    "decision": d,
                    "feat": feats[i],
                }

            for k in range(chunk):
                if not bool(active.any()):
                    break
                actions = np.zeros((num_envs, adapter.action_dim), dtype=np.float32)
                for i in np.flatnonzero(active):
                    actions[i] = pending[i]["env_chunk"][k]
                t_sim = time.perf_counter()
                stepped = vec.step_active(actions, active)
                sim_s += time.perf_counter() - t_sim
                for i in np.flatnonzero(active):
                    stored, reward, success, timeout, _info = stepped[i]
                    pending[i]["rewards"].append(float(reward))
                    pending[i]["executed_env"].append(actions[i].copy())
                    elapsed[i] += 1
                    env_steps += 1
                    obs_now[i] = stored
                    done = bool(success or timeout or elapsed[i] >= max_steps)
                    if done:
                        pending[i]["success"] = bool(success)
                        pending[i]["timeout"] = bool(timeout or (elapsed[i] >= max_steps and not success))
                        pending[i]["next_obs"] = stored
                        active[i] = False
                    elif k == chunk - 1:
                        pending[i]["next_obs"] = stored

            for i, item in pending.items():
                ell = len(item["rewards"])
                if ell < 1:
                    raise RuntimeError("empty executed chunk")
                dec = Decision(
                    episode=tapes[i].episode,
                    decision=item["decision"],
                    elapsed=item["elapsed"],
                    obs=item["obs"],
                    next_obs=item["next_obs"],
                    base=item["base"],
                    eps=item["eps"],
                    request=item["request"],
                    length=ell,
                    rewards=np.asarray(item["rewards"], dtype=np.float32),
                    success=bool(item["success"]),
                    timeout=bool(item["timeout"]),
                    replay_group=replay_group,
                    z=item["z"],
                    env_actions=np.stack(item["executed_env"], 0),
                    clean_env_actions=item["clean_chunk"][:ell],
                    feat=item["feat"],
                )
                tapes[i].decisions.append(dec)
                tapes[i].length = int(elapsed[i])
                if item["success"] or item["timeout"]:
                    tapes[i].success = bool(item["success"])
                decision_idx[i] += 1
            replay_group += 1

        for tape in tapes:
            tape.ret = float(sum(float(np.sum(d.rewards)) for d in tape.decisions))
            if tape.decisions:
                last = tape.decisions[-1]
                tape.success = bool(last.success)
            episodes.append(tape)

    stats = {
        "env_steps": int(env_steps),
        "sim_s": float(sim_s),
        "infer_s": float(infer_s),
        "n_episodes": len(episodes),
        "successes": int(sum(int(ep.success) for ep in episodes)),
        "mean_length": float(np.mean([ep.length for ep in episodes])) if episodes else 0.0,
    }
    return episodes, stats


def encode_obs_list(adapter: FPOSquareAdapter, obs_list: list[dict[str, np.ndarray]]) -> Tensor:
    obs = _to_device_obs(obs_list, adapter.device)
    return adapter.encode(obs)
