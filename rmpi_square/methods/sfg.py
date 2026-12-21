"""SFG: sampled flow-matching actor with a 10-head critic and trust-region commit."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import Tensor, nn

from rmpi import rms

from rmpi_square.crn import torch_generator
from rmpi_square.methods.base import Method
from rmpi_square.methods.common import action_diagnostics, isotropic_law, make_full_map
from rmpi_square.sfg import (
    PinnedRowGather,
    actor_loss,
    assert_matmul_fp32,
    clean_sample,
    probe_indices,
    project_proposal,
    require_finite_float,
    require_finite_tensor,
    truncated_sample,
)
from rmpi_square.sfg_critics import SFGCriticEnsemble, _to_device


class SFGMethod(Method):
    name = "sfg"
    needs_warmup = True
    trains_q = False
    trains_v = False

    def __init__(self, cfg, adapter, critics, device):
        super().__init__(cfg, adapter, critics, device)
        assert_matmul_fp32()
        dummy = adapter.encode(
            {
                "observation.state": torch.zeros(1, 9, device=adapter.device),
                "observation.images.agentview": torch.zeros(1, 3, 84, 84, device=adapter.device),
            }
        )
        feat_dim = int(dummy.shape[-1])
        self.sfg_critics = SFGCriticEnsemble(
            feat_dim,
            action_dim=int(cfg["D"]),
            hidden=int(cfg.get("sfg_critic_hidden", 512)),
            layers=int(cfg.get("sfg_critic_layers", 4)),
            n_heads=int(cfg.get("sfg_critic_heads", 10)),
            device=device,
            seed=int(cfg["seed"]),
            lr=float(cfg.get("sfg_critic_lr", 3e-4)),
            weight_decay=float(cfg.get("sfg_critic_wd", 1e-5)),
            tau=float(cfg.get("sfg_critic_tau", 0.05)),
            grad_clip=float(cfg.get("sfg_critic_clip", 1000.0)),
            subset=int(cfg.get("sfg_target_subset", 2)),
        )
        self.theta_tilde = self.theta.detach().clone().requires_grad_(True)
        actor_fused = str(device).startswith("cuda") or getattr(adapter.device, "type", "") == "cuda"
        self.actor_opt = torch.optim.Adam(
            [self.theta_tilde], lr=float(cfg.get("sfg_actor_lr", 3e-6)), fused=actor_fused
        )
        self.critic_gather = PinnedRowGather(self.sfg_critics.device)
        self.actor_gather = PinnedRowGather(self.sfg_critics.device)
        self.law = isotropic_law(adapter.D, adapter.device, adapter.dtype)
        self.delta = float(cfg.get("sfg_delta", 0.01))
        self.updates_per_step = float(cfg.get("sfg_updates_per_step", 1.0))
        self.critic_batch = int(cfg.get("sfg_critic_batch", 256))
        self.actor_batch = int(cfg.get("sfg_actor_batch", 128))
        self.probe_size = int(cfg.get("sfg_probe_size", 256))
        self.probe_cond: Tensor | None = None
        self.probe_actions: Tensor | None = None
        self._upd_credit = 0.0
        seed = int(cfg["seed"])
        self.gen_critic = torch_generator(seed, 31)
        self.gen_actor = torch_generator(seed, 32)
        self.gen_q_subset = torch_generator(seed, 33)
        self.gen_actor_subset = torch_generator(seed, 34)
        self.probe_seed = int(seed) * 1_000_003 + 404
        self.critic_updates = 0
        self.actor_updates = 0
        self.commits = 0
        self.warmup_critic_updates = 0

    def begin_round(self, replay, round_idx: int) -> None:
        self.law = isotropic_law(self.adapter.D, self.theta.device, self.theta.dtype)
        self.last_info = {"trace_ratio": 1.0, "n_directions": 0, "direction_diag": []}

    def after_warmup(self, replay, warmup_env_steps: int) -> dict:
        self._build_probe_set(replay)
        t0 = time.perf_counter()
        losses = []
        steps = int(warmup_env_steps)
        for _ in range(steps):
            info = self._critic_update(replay)
            losses.append(require_finite_float(info["q_loss"], "critic_loss"))
        self.warmup_critic_updates = steps
        return {
            "q_steps": steps,
            "q_loss": float(np.mean(losses)) if losses else 0.0,
            "critic_s": time.perf_counter() - t0,
            "probe_size": 0 if self.probe_cond is None else int(self.probe_cond.shape[0]),
        }

    def end_round(self, episodes) -> tuple:
        from rmpi_square.data import flatten_decisions

        decisions = flatten_decisions(episodes)
        info = dict(self.last_info)
        info.update(action_diagnostics(decisions, float(self.cfg["sigma"])))
        info["whitened_response_energy_share"] = None
        info["replay_max_abs"] = None
        replay = self._replay
        critic_s = 0.0
        actor_s = 0.0
        proj_s = 0.0
        q_losses = []
        actor_losses = []
        abs_q = []
        commit_d = []
        commit_d_committed = []
        commit_alpha = []
        commit_paths = []
        n_critic = 0
        n_actor = 0
        n_proj = 0
        theta_before = self.theta.detach().clone()
        probe_before = None if self.probe_actions is None else self.probe_actions.detach().clone()
        for episode in episodes:
            n_upd = self._updates_for_episode(int(episode.length))
            for _ in range(n_upd):
                t0 = time.perf_counter()
                cinfo = self._critic_update(replay)
                critic_s += time.perf_counter() - t0
                q_losses.append(require_finite_float(cinfo["q_loss"], "critic_loss"))
                n_critic += 1
                t1 = time.perf_counter()
                ainfo = self._actor_update(replay)
                actor_s += time.perf_counter() - t1
                actor_losses.append(require_finite_float(ainfo["actor_loss"], "actor_loss"))
                abs_q.append(ainfo["abs_q"])
                n_actor += 1
            t2 = time.perf_counter()
            commit = self._commit()
            proj_s += time.perf_counter() - t2
            commit_d.append(commit["d"])
            commit_d_committed.append(commit["d_committed"])
            commit_alpha.append(commit["alpha"])
            commit_paths.append(commit["path"])
            if commit["projected"]:
                n_proj += 1
        param_rms = float((self.theta - theta_before).pow(2).mean().sqrt())
        proj_rate = (n_proj / len(episodes)) if episodes else 0.0
        action_rms = self.round_action_rms(decisions)
        probe_action_rms = self.round_probe_action_rms(probe_before)
        info.update(
            reason="sfg",
            scale=float(np.mean(commit_alpha)) if commit_alpha else 1.0,
            kl=None,
            action_rms=action_rms,
            probe_action_rms=probe_action_rms,
            first_derivative=None,
            snr_proxy=None,
            calls=int(sum(1 for a in commit_alpha)),
            param_rms=param_rms,
            q_loss=float(np.mean(q_losses)) if q_losses else 0.0,
            actor_loss=float(np.mean(actor_losses)) if actor_losses else 0.0,
            abs_q_mean=float(np.mean(abs_q)) if abs_q else 0.0,
            q_steps=n_critic,
            actor_steps=n_actor,
            commit_count=len(commit_alpha),
            commit_d=commit_d,
            commit_d_committed=commit_d_committed,
            commit_alpha=commit_alpha,
            commit_d_mean=float(np.mean(commit_d)) if commit_d else 0.0,
            commit_d_committed_mean=float(np.mean(commit_d_committed)) if commit_d_committed else 0.0,
            commit_alpha_mean=float(np.mean(commit_alpha)) if commit_alpha else 1.0,
            projection_rate=float(proj_rate),
            commit_paths=commit_paths,
            critic_s=critic_s,
            actor_s=actor_s,
            proj_s=proj_s,
            critic_updates_total=self.critic_updates,
            actor_updates_total=self.actor_updates,
            commits_total=self.commits,
        )
        return self.theta, info

    def bind_replay(self, replay) -> None:
        self._replay = replay

    def _updates_for_episode(self, ell: int) -> int:
        self._upd_credit += self.updates_per_step * float(ell)
        n = int(self._upd_credit + 1e-12)
        self._upd_credit -= n
        return n

    def _build_probe_set(self, replay) -> None:
        idx = probe_indices(len(replay), self.probe_size, self.probe_seed)
        feats = replay.features()[idx]
        cond = torch.from_numpy(np.ascontiguousarray(feats)).to(
            device=self.adapter.device, dtype=self.adapter.dtype
        )
        self.probe_cond = cond
        with torch.no_grad():
            self.probe_actions = clean_sample(self.adapter, self.theta, cond).detach()

    def _sample_indices(self, replay, n: int, generator: torch.Generator) -> np.ndarray:
        return replay.sample_indices(n, generator)

    def _gather_features(self, replay, idx: np.ndarray, which: str, gatherer=None) -> Tensor:
        gatherer = self.critic_gather if gatherer is None else gatherer
        if which == "feat":
            rows = replay.feature_rows()[idx]
            return gatherer.gather(replay.feature_table(), rows, cache_key="feat")
        return gatherer.gather(replay.next_features(), idx, cache_key="next")

    def _next_actions(self, next_feat: Tensor) -> Tensor:
        with torch.no_grad():
            return clean_sample(self.adapter, self.theta_tilde.detach(), next_feat)

    def _critic_update(self, replay) -> dict:
        idx = self._sample_indices(replay, self.critic_batch, self.gen_critic)
        feat = self._gather_features(replay, idx, "feat")
        action = _to_device(replay.requests()[idx], self.sfg_critics.device)
        next_feat = self._gather_features(replay, idx, "next")
        next_action = self._next_actions(next_feat).reshape(len(idx), -1)
        block = _to_device(replay.block_rewards()[idx].astype(np.float32), self.sfg_critics.device)
        length = torch.from_numpy(replay.lengths()[idx].astype(np.int64)).to(self.sfg_critics.device)
        success = torch.from_numpy(replay.successes()[idx]).to(self.sfg_critics.device)
        info = self.sfg_critics.update(
            feat,
            action,
            next_feat.to(self.sfg_critics.device),
            next_action.to(self.sfg_critics.device),
            block,
            length,
            success,
            float(self.cfg["gamma"]),
            self.gen_q_subset,
        )
        self.critic_updates += 1
        require_finite_float(info["q_loss"], "critic_loss")
        return info

    def _actor_update(self, replay) -> dict:
        idx = self._sample_indices(replay, self.actor_batch, self.gen_actor)
        cond = self._gather_features(replay, idx, "feat", gatherer=self.actor_gather)
        actions = truncated_sample(self.adapter, self.theta_tilde, cond)
        subset = self.sfg_critics.sample_subset(self.gen_actor_subset)
        critic_params = list(self.sfg_critics.heads.parameters())
        requires = [p.requires_grad for p in critic_params]
        for p in critic_params:
            p.requires_grad_(False)
        try:
            q = self.sfg_critics.q_min_subset(
                cond.to(self.sfg_critics.device),
                actions.reshape(actions.shape[0], -1).to(self.sfg_critics.device),
                subset,
                target=False,
            )
            loss, abs_mean = actor_loss(q)
            require_finite_float(float(loss.detach()), "actor_loss")
            self.actor_opt.zero_grad(set_to_none=True)
            loss.backward()
        finally:
            for p, flag in zip(critic_params, requires):
                p.requires_grad_(flag)
        nn.utils.clip_grad_norm_([self.theta_tilde], float(self.cfg.get("sfg_actor_clip", 1.0)))
        self.actor_opt.step()
        self.actor_updates += 1
        actor_loss_value = require_finite_float(float(loss.detach()), "actor_loss")
        return {"actor_loss": actor_loss_value, "abs_q": float(abs_mean)}

    def round_action_rms(self, decisions) -> float:
        """Per-element RMS of committed-policy actions on this round's decisions."""
        if not decisions:
            return 0.0
        full = make_full_map(self.adapter, decisions, "obs")
        with torch.no_grad():
            after = full(self.theta)
            before = torch.from_numpy(np.stack([d.base for d in decisions], 0)).to(
                device=after.device, dtype=after.dtype
            )
            return float(rms(after - before))

    def round_probe_action_rms(self, probe_before: Tensor | None) -> float:
        if probe_before is None or self.probe_actions is None:
            return 0.0
        with torch.no_grad():
            return float(rms(self.probe_actions - probe_before))

    def _commit(self) -> dict:
        if self.probe_cond is None:
            raise RuntimeError("probe set has not been built")
        require_finite_tensor(self.theta_tilde.detach(), "proposal_params")
        result = project_proposal(
            self.adapter,
            self.theta,
            self.theta_tilde.detach(),
            self.probe_cond,
            delta=self.delta,
            actions_theta=self.probe_actions,
        )
        require_finite_float(result["d"], "projection_distance")
        require_finite_float(result["d_committed"], "projection_distance")
        committed = result["theta"].detach()
        require_finite_tensor(committed, "committed_params")
        with torch.no_grad():
            self.theta = committed.clone()
            self.theta_tilde.copy_(committed)
            self.probe_actions = clean_sample(self.adapter, self.theta, self.probe_cond).detach()
        self.commits += 1
        result.pop("actions_theta", None)
        result.pop("theta", None)
        return result
