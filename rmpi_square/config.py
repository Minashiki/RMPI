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
    if "action_rms_aim" not in cfg:
        cfg["action_rms_aim"] = 1.0
    if "eval_set" not in cfg:
        cfg["eval_set"] = "formal"
    if cfg["eval_set"] not in {"dev", "formal"}:
        raise ValueError("eval_set must be 'dev' or 'formal'")
    if "cpu_threads" not in cfg:
        cfg["cpu_threads"] = 4
    cfg["cpu_threads"] = int(cfg["cpu_threads"])
    if cfg["cpu_threads"] <= 0:
        raise ValueError("cpu_threads must be a positive integer")
    # writer_basis in the reference implementation always uses two probes.
    if "max_directions" in cfg and int(cfg["max_directions"]) != 2:
        raise ValueError("max_directions is fixed at 2 by the reference writer_basis")
    cfg["max_directions"] = 2
    return cfg
