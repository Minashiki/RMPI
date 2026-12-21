#!/usr/bin/env python
"""Write per-run development configs. Does not start training."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "configs" / "m3_dev.yaml"
OUT_DIR = REPO / "configs" / "m3_dev"
SIGMAS = (0.035, 0.07, 0.14)
PHASE1_METHODS = ("fullchain_pg", "rmpi_iso", "rmpi_shared", "es_lowdim", "rmpi")
LRS = (3e-7, 3e-6, 3e-5)


def sigma_tag(sigma: float) -> str:
    return f"{float(sigma):.3f}"


def lr_tag(lr: float) -> str:
    return f"{float(lr):.0e}".replace("e-0", "e-").replace("e+0", "e+")


def _load_base() -> dict:
    with BASE.open() as handle:
        return yaml.safe_load(handle)


def write_phase1() -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    base = _load_base()
    for sigma in SIGMAS:
        cfg = dict(base)
        cfg["sigma"] = float(sigma)
        cfg["action_rms_cap"] = "auto"
        path = OUT_DIR / f"sigma_{sigma_tag(sigma)}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        written.append(path)
    return written


def write_phase2(sigma: float) -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    base = _load_base()
    for lr in LRS:
        cfg = dict(base)
        cfg["sigma"] = float(sigma)
        cfg["action_rms_cap"] = "auto"
        cfg["sfg_actor_lr"] = float(lr)
        path = OUT_DIR / f"sfg_sigma_{sigma_tag(sigma)}_lr_{lr_tag(lr)}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, choices=(1, 2), default=1)
    parser.add_argument("--sigma", type=float, default=None)
    args = parser.parse_args()
    if args.phase == 1:
        paths = write_phase1()
    else:
        if args.sigma is None:
            raise SystemExit("--sigma is required for phase 2")
        paths = write_phase2(args.sigma)
    for path in paths:
        print(path.relative_to(REPO))


if __name__ == "__main__":
    main()
