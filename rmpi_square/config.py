"""YAML config loading for M2 training."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with path.open() as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError("config must be a mapping")
    cfg["_config_path"] = str(path)
    d = int(cfg["n_action_steps"]) * int(cfg["action_dim"])
    cfg["D"] = d
    if cfg.get("action_rms_cap") in (None, "auto"):
        cfg["action_rms_cap"] = float(cfg["sigma"]) * math.sqrt(2.0 * float(cfg["kl"]) / d)
    # writer_basis in the reference implementation always uses two probes.
    if "max_directions" in cfg and int(cfg["max_directions"]) != 2:
        raise ValueError("max_directions is fixed at 2 by the reference writer_basis")
    cfg["max_directions"] = 2
    return cfg
