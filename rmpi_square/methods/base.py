"""Unified method interface."""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


class Method:
    name = "base"
    needs_warmup = True
    trains_q = False
    trains_v = False

    def __init__(self, cfg: dict, adapter, critics, device):
        self.cfg = cfg
        self.adapter = adapter
        self.critics = critics
        self.device = device
        self.theta = adapter.theta0.detach().clone()
        self.law = None
        self.es_params = None
        self.last_info: dict[str, Any] = {}

    def begin_round(self, replay, round_idx: int) -> None:
        self.last_info = {}

    def act_theta(self) -> Tensor:
        return self.theta

    def end_round(self, episodes) -> tuple[Tensor, dict]:
        return self.theta, {"reason": "frozen", "scale": 0.0, "kl": 0.0, "action_rms": 0.0,
                            "first_derivative": 0.0, "snr_proxy": 0.0, "calls": 0}
