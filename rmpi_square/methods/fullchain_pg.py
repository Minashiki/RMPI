"""Full-chain Gaussian score baseline with the same step-size screen."""
from __future__ import annotations

import torch

from calibrated import calibrate
from rmpi import rms, vjp

from rmpi_square.data import flatten_decisions
from rmpi_square.methods.base import Method
from rmpi_square.methods.common import (
    action_diagnostics,
    isotropic_law,
    make_tape,
    replay_max_abs,
    settings_from_cfg,
    values_for_decisions,
    whitened_response_energy_share,
)
from rmpi_square.methods.rmpi_family import episode_returns_weights


def fullchain_gradient(tape, theta, sigma: float, n_episodes: int):
    y = (tape.weight * tape.advantage)[:, None, None] * tape.eps / (float(sigma) * float(n_episodes))
    return vjp(tape.full, theta, y)


class FullChainPG(Method):
    name = "fullchain_pg"
    needs_warmup = True
    trains_q = False
    trains_v = True

    def __init__(self, cfg, adapter, critics, device):
        super().__init__(cfg, adapter, critics, device)
        self.settings = settings_from_cfg(cfg)
        self.law = isotropic_law(adapter.D, adapter.device, adapter.dtype)

    def begin_round(self, replay, round_idx: int) -> None:
        self.law = isotropic_law(self.adapter.D, self.theta.device, self.theta.dtype)
        self.last_info = {"trace_ratio": 1.0, "n_directions": 1, "direction_diag": []}

    def end_round(self, episodes) -> tuple:
        decisions = flatten_decisions(episodes)
        g, w = episode_returns_weights(episodes, float(self.cfg["gamma"]))
        v = values_for_decisions(self.critics, decisions, int(self.cfg["horizon_steps"]))
        tape = make_tape(self.adapter, decisions, g - v, w, self.theta.device, self.theta.dtype)
        n_episodes = len({d.episode for d in decisions})
        grad = fullchain_gradient(tape, self.theta, float(self.cfg["sigma"]), n_episodes)
        info = dict(self.last_info)
        info.update(action_diagnostics(decisions, float(self.cfg["sigma"])))
        info["replay_max_abs"] = replay_max_abs(tape, self.theta)
        theta_before = self.theta.detach().clone()
        if float(grad.norm()) <= 1e-12:
            info.update(reason="no signal", scale=0.0, kl=0.0, action_rms=0.0,
                        first_derivative=0.0, snr_proxy=0.0, calls=0, param_rms=0.0)
            info["whitened_response_energy_share"] = None
            return self.theta, info
        direction = grad / grad.norm()
        info["whitened_response_energy_share"] = whitened_response_energy_share(
            tape.full,
            self.theta,
            [direction],
            float(self.cfg["sigma"]),
            None,
            float(self.cfg.get("fd", 0.0)),
            self.adapter.n_action_steps,
            self.adapter.action_dim,
        )
        new_theta, report = calibrate(
            self.theta,
            [direction],
            tape,
            float(self.cfg["sigma"]),
            kl=float(self.cfg["kl"]),
            ridge=float(self.cfg["ridge"]),
            fd=float(self.cfg.get("fd", 0.0)),
            param_rms_cap=float(self.cfg["parameter_rms"]),
            halvings=int(self.cfg.get("halvings", 3)),
            inverse_root=None,
            replay_gram=None,
            action_rms_cap=float(self.cfg["action_rms_cap"]),
            action_rms_aim=float(self.cfg.get("action_rms_aim", 1.0)),
        )
        self.theta = new_theta.detach()
        info.update(report)
        info["param_rms"] = float(rms(self.theta - theta_before))
        info["grad_norm"] = float(grad.norm())
        info["replay_max_abs"] = replay_max_abs(tape, theta_before)
        return self.theta, info
