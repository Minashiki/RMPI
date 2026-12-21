"""Low-dimensional parameter-space evolution strategy on the RMPI subspace."""
from __future__ import annotations

import math

import numpy as np
import torch

from rmpi import response, rms

from rmpi_square.crn import z_bank
from rmpi_square.data import compute_returns_weights, flatten_decisions
from rmpi_square.methods.common import (
    action_diagnostics,
    make_full_map,
    values_for_decisions,
    whitened_response_energy_share,
)
from rmpi_square.methods.rmpi_family import RMPIFamily
from rmpi_square.rollout import unnormalize_chunk


class ESLowDim(RMPIFamily):
    name = "es_lowdim"
    law_mode = "matched"
    trains_q = True
    trains_v = True

    def __init__(self, cfg, adapter, critics, device):
        super().__init__(cfg, adapter, critics, device)
        self.U = None
        self.sigma_es = 0.0
        self.H0 = None
        self.P = None

    def begin_round(self, replay, round_idx: int) -> None:
        super().begin_round(replay, round_idx)
        self.es_params = None
        self.last_info["trace_ratio"] = 1.0
        if self.skip_update or self.R is None or not self.directions:
            self.U = None
            return
        H0 = self.metric
        chol = torch.linalg.cholesky(H0)
        P = torch.stack(list(self.directions), 0)
        self.P = P
        self.H0 = H0
        self.U = torch.linalg.solve_triangular(chol, P, upper=False).T
        whitened = torch.linalg.solve_triangular(chol, self.R.T, upper=False).T
        scale = float((whitened.square().sum(1).mean()).sqrt())
        self.sigma_es = float(self.cfg["sigma"]) / max(scale, 1e-12)
        n = int(self.cfg["n_episodes"])
        params = []
        r = self.U.shape[1]
        for e in range(n):
            z = torch.from_numpy(z_bank(int(self.cfg["seed"]), int(round_idx), e)[:r]).to(
                device=self.theta.device, dtype=self.theta.dtype
            )
            params.append(self.theta + self.sigma_es * (self.U @ z))
        self.es_params = params
        from rmpi_square.methods.common import isotropic_law

        self.law = isotropic_law(self.adapter.D, self.theta.device, self.theta.dtype)
        self.last_info["sigma_es"] = self.sigma_es
        self.last_info["rank"] = r
        self.last_info["trace_ratio"] = 1.0

    def end_round(self, episodes) -> tuple:
        decisions = flatten_decisions(episodes)
        info = dict(self.last_info)
        theta_before = self.theta.detach().clone()
        full = make_full_map(self.adapter, decisions, "obs")
        with torch.no_grad():
            base = full(self.theta)
        clean_chunks = unnormalize_chunk(self.adapter, base)
        clean_env = []
        offset = 0
        for dec in decisions:
            ell = int(dec.length)
            clean_env.append(clean_chunks[offset, :ell])
            offset += 1
        info.update(action_diagnostics(decisions, float(self.cfg["sigma"]), clean_env_actions=clean_env))
        info["replay_max_abs"] = self._collection_replay_max_abs(episodes, base)
        if self.directions:
            info["whitened_response_energy_share"] = whitened_response_energy_share(
                full,
                self.theta,
                self.directions,
                float(self.cfg["sigma"]),
                None,
                float(self.cfg.get("fd", 0.0)),
                self.adapter.n_action_steps,
                self.adapter.action_dim,
            )
        else:
            info["whitened_response_energy_share"] = None
        info["trace_ratio"] = 1.0
        if self.skip_update or self.U is None:
            info.update(reason="no direction", scale=0.0, kl=0.0, action_rms=0.0,
                        first_derivative=0.0, snr_proxy=0.0, calls=0, param_rms=0.0)
            return self.theta, info
        n = len(episodes)
        g_ep = []
        r = self.U.shape[1]
        for ep in episodes:
            first = ep.decisions[0]
            g0 = compute_returns_weights(ep.decisions, float(self.cfg["gamma"]))[0][0]
            v0 = float(values_for_decisions(self.critics, [first], int(self.cfg["horizon_steps"]))[0])
            z = torch.from_numpy(np.asarray(first.z[:r], dtype=np.float32)).to(self.theta.device, self.theta.dtype)
            g_ep.append(((g0 - v0) * z) / self.sigma_es)
        stacked = torch.stack(g_ep, 0)
        g = stacked.mean(0)
        returns0 = [float(compute_returns_weights(ep.decisions, float(self.cfg["gamma"]))[0][0]) for ep in episodes]
        if float(g.norm()) <= 1e-12 or (max(returns0) - min(returns0) <= 1e-12):
            info.update(reason="no signal", scale=0.0, kl=0.0, action_rms=0.0,
                        first_derivative=0.0, snr_proxy=0.0, calls=0, param_rms=0.0)
            return self.theta, info
        centered = stacked - g
        vprime = float(centered.square().sum() / (n * max(n - 1, 1)))
        dx = self.sigma_es * g * math.sqrt(2.0 * float(self.cfg["kl"]) / (float(g.square().sum()) + vprime + 1e-18))
        delta = self.U @ dx
        unit = delta / delta.norm().clamp_min(1e-12)
        fd = float(self.cfg.get("fd", 0.0))
        lin = response(full, self.theta, unit, fd) * delta.norm()
        linear_rms = float(rms(lin))
        initial = min(1.0, float(self.cfg["parameter_rms"]) / max(float(rms(delta)), 1e-20))
        initial = min(
            initial,
            float(self.cfg.get("action_rms_aim", 1.0))
            * float(self.cfg["action_rms_cap"])
            / max(linear_rms, 1e-20),
        )
        accepted = False
        scale = 0.0
        action_rms = 0.0
        calls = 0
        with torch.no_grad():
            for j in range(int(self.cfg.get("halvings", 3)) + 1):
                s = initial * (0.5 ** j)
                candidate = self.theta + s * delta
                shift = full(candidate) - base
                calls += 1
                mag = float(rms(shift))
                if mag <= float(self.cfg["action_rms_cap"]) * (1.0 + 1e-6):
                    accepted = True
                    scale = s
                    action_rms = mag
                    self.theta = candidate.detach()
                    break
        kl = float((scale * dx).square().sum() / (2.0 * self.sigma_es ** 2))
        info.update(
            reason="accepted" if accepted else "screen rejected",
            scale=scale,
            kl=kl,
            action_rms=action_rms,
            first_derivative=float(g[0]) if g.numel() else 0.0,
            snr_proxy=float(g.square().sum() / (vprime + 1e-12)),
            calls=calls,
            param_rms=float(rms(self.theta - theta_before)),
            vprime=vprime,
            sigma_es=self.sigma_es,
            trace_ratio=1.0,
        )
        return self.theta, info

    def _collection_replay_max_abs(self, episodes, unperturbed_base: torch.Tensor) -> float:
        """Replay collected clean actions with the same batching and parameters as collection."""
        decisions = flatten_decisions(episodes)
        tape_base = torch.from_numpy(np.stack([d.base for d in decisions], 0)).to(
            device=self.theta.device, dtype=self.theta.dtype
        )
        if self.es_params is None:
            return float((unperturbed_base - tape_base).abs().max())
        # ES collection encodes and samples one environment at a time.
        outs = []
        with torch.no_grad():
            for ep_i, ep in enumerate(episodes):
                theta_e = self.es_params[ep_i]
                for dec in ep.decisions:
                    if dec.feat is None:
                        raise RuntimeError("ES replay needs collection features")
                    cond = torch.from_numpy(np.asarray(dec.feat, dtype=np.float32)[None]).to(
                        device=self.adapter.device, dtype=self.adapter.dtype
                    )
                    xi = self.adapter.initial_noise(1)
                    outs.append(self.adapter.sample(theta_e.to(dtype=self.adapter.dtype), cond, xi)[0])
        replayed = torch.stack(outs, 0)
        return float((replayed - tape_base).abs().max())
