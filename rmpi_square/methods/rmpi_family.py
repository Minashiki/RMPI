"""RMPI, isotropic RMPI, and shared-time-noise RMPI."""
from __future__ import annotations

import torch

from calibrated import action_response
from policy_update import Block, prepare_block
from rmpi import rms

from rmpi_square.data import flatten_decisions
from rmpi_square.methods.base import Method
from rmpi_square.methods.common import (
    REPLAY_MISMATCH_MARK,
    action_diagnostics,
    build_old_batch,
    direction_diagnostics,
    finish_block,
    isotropic_law,
    make_tape,
    replace_law_trace,
    replay_max_abs,
    settings_from_cfg,
    shared_time_law,
    values_for_decisions,
    whitened_response_energy_share,
)


class ReplayMismatchLimit(RuntimeError):
    """Raised when replay mismatches exceed the allowed count in one run."""


class RMPIFamily(Method):
    needs_warmup = True
    trains_q = True
    trains_v = True
    law_mode = "matched"

    def __init__(self, cfg, adapter, critics, device):
        super().__init__(cfg, adapter, critics, device)
        self.settings = settings_from_cfg(cfg)
        self.block = None
        self.directions = ()
        self.metric = None
        self.old_full = None
        self.old_local = None
        self.R = None
        self.skip_update = False
        self.replay_fail_count = 0

    def begin_round(self, replay, round_idx: int) -> None:
        n_old = int(self.cfg["n_old"])
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(self.cfg["seed"]) * 10007 + int(round_idx) * 17 + 3)
        old = replay.sample_old_obs(n_old, gen)
        batch, _cond, full, local = build_old_batch(self.adapter, self.critics, old, self.theta)
        self.old_full = full
        self.old_local = local
        block = prepare_block(self.theta, batch, self.settings)
        self.skip_update = len(block.directions) == 0
        self.directions = block.directions
        self.metric = block.metric
        law = block.law
        if not self.skip_update:
            self.R = action_response(
                batch.full, self.theta, list(block.directions), self.settings.fd
            ).reshape(-1, len(block.directions))
        else:
            self.R = None
        if self.law_mode == "iso":
            law = isotropic_law(self.adapter.D, self.theta.device, self.theta.dtype)
        elif self.law_mode == "shared":
            law = shared_time_law(
                self.adapter.n_action_steps,
                self.adapter.action_dim,
                float(self.cfg["floor"]),
                self.theta.device,
                self.theta.dtype,
            )
            law = replace_law_trace(law, self.R, n_old, float(self.cfg["ridge"]))
        self.law = law
        self.block = Block(block.theta, block.directions, block.metric, law, block.settings, block.action_shape)
        diag = []
        if self.directions:
            diag = direction_diagnostics(full, local, self.theta, self.directions)
        self.last_info = {
            "n_directions": len(self.directions),
            "trace_ratio": float(self.law.trace_ratio),
            "direction_diag": diag,
            "skip_prepare": self.skip_update,
        }

    def end_round(self, episodes) -> tuple:
        decisions = flatten_decisions(episodes)
        g, w = episode_returns_weights(episodes, float(self.cfg["gamma"]))
        v = values_for_decisions(self.critics, decisions, int(self.cfg["horizon_steps"]))
        adv = g - v
        tape = make_tape(self.adapter, decisions, adv, w, self.theta.device, self.theta.dtype)
        info = dict(self.last_info)
        info.update(action_diagnostics(decisions, float(self.cfg["sigma"])))
        info["replay_max_abs"] = replay_max_abs(tape, self.theta)
        if self.directions:
            info["whitened_response_energy_share"] = whitened_response_energy_share(
                tape.full,
                self.theta,
                self.directions,
                float(self.cfg["sigma"]),
                None if self.law is None else self.law.inverse,
                float(self.cfg.get("fd", 0.0)),
                self.adapter.n_action_steps,
                self.adapter.action_dim,
            )
        else:
            info["whitened_response_energy_share"] = None
        theta_before = self.theta.detach().clone()
        if self.skip_update or self.block is None:
            info.update(reason="no direction", scale=0.0, kl=0.0, action_rms=0.0,
                        first_derivative=0.0, snr_proxy=0.0, calls=0, param_rms=0.0)
            return self.theta, info
        try:
            new_theta, report = finish_block(self.block, tape, self.cfg)
        except ValueError as exc:
            if REPLAY_MISMATCH_MARK not in str(exc):
                raise
            err = replay_max_abs(tape, self.theta)
            self.replay_fail_count += 1
            info.update(
                reason=f"replay failed: {exc}",
                replay_max_abs=err,
                replay_fail_count=self.replay_fail_count,
                scale=0.0,
                kl=0.0,
                action_rms=0.0,
                first_derivative=0.0,
                snr_proxy=0.0,
                calls=0,
                param_rms=0.0,
            )
            if self.replay_fail_count > 3:
                raise ReplayMismatchLimit(
                    f"replay mismatch exceeded 3 times in this run; last max abs {err}"
                ) from exc
            return self.theta, info
        self.theta = new_theta.detach()
        info.update(report)
        info["param_rms"] = float(rms(self.theta - theta_before))
        info["trace_ratio"] = float(self.law.trace_ratio)
        info["replay_max_abs"] = replay_max_abs(tape, theta_before)
        return self.theta, info


def episode_returns_weights(episodes, gamma: float):
    import numpy as np
    from rmpi_square.data import compute_returns_weights

    gs = []
    ws = []
    for ep in episodes:
        if not ep.decisions:
            continue
        g, w, _ = compute_returns_weights(ep.decisions, gamma)
        gs.append(g)
        ws.append(w)
    if not gs:
        raise ValueError("no decisions")
    return np.concatenate(gs, 0), np.concatenate(ws, 0)


class RMPIMethod(RMPIFamily):
    name = "rmpi"
    law_mode = "matched"


class RMPIIsoMethod(RMPIFamily):
    name = "rmpi_iso"
    law_mode = "iso"


class RMPISharedMethod(RMPIFamily):
    name = "rmpi_shared"
    law_mode = "shared"
