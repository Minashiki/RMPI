#!/usr/bin/env python
"""Bitwise start-state check across method run directories."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WARMUP_FIELDS = (
    "env_steps",
    "successes",
    "mean_length",
    "osc_overflow_rate",
    "gripper_sign_flip_rate",
)
EVAL_FIELDS = ("lengths", "success_flags")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _method_name(run_dir: Path) -> str:
    cfg_path = run_dir / "config.json"
    if cfg_path.is_file():
        payload = json.loads(cfg_path.read_text())
        if payload.get("method"):
            return str(payload["method"])
    return run_dir.name


def _eval_step0(run_dir: Path) -> dict:
    rows = _read_jsonl(run_dir / "eval.jsonl")
    for row in rows:
        if int(row.get("env_steps", -1)) == 0:
            return row
    raise ValueError(f"{run_dir}: eval.jsonl has no step-0 row")


def _first_warmup(run_dir: Path) -> dict | None:
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.is_file():
        if _method_name(run_dir) == "frozen":
            return None
        raise FileNotFoundError(metrics_path)
    rows = _read_jsonl(metrics_path)
    for row in rows:
        if row.get("phase") == "warmup":
            return row
    if _method_name(run_dir) == "frozen":
        return None
    raise ValueError(f"{run_dir}: metrics.jsonl has no warmup row")


def load_start_record(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    eval0 = _eval_step0(run_dir)
    warmup = _first_warmup(run_dir)
    record = {
        "dir": str(run_dir),
        "method": _method_name(run_dir),
        "lengths": list(eval0["lengths"]),
        "success_flags": list(eval0["success_flags"]),
        "warmup": None,
    }
    if warmup is not None:
        record["warmup"] = {key: warmup[key] for key in WARMUP_FIELDS}
    return record


def compare_start_records(records: list[dict]) -> list[str]:
    if len(records) < 2:
        return []
    diffs: list[str] = []
    ref = records[0]
    for rec in records[1:]:
        for field in EVAL_FIELDS:
            if rec[field] != ref[field]:
                diffs.append(
                    f"{rec['dir']} {field} differs from {ref['dir']}: "
                    f"{rec[field]!r} vs {ref[field]!r}"
                )
    warm_records = [rec for rec in records if rec["warmup"] is not None]
    if len(warm_records) >= 2:
        warm_ref = warm_records[0]
        for rec in warm_records[1:]:
            for field in WARMUP_FIELDS:
                if rec["warmup"][field] != warm_ref["warmup"][field]:
                    diffs.append(
                        f"{rec['dir']} warmup.{field} differs from {warm_ref['dir']}: "
                        f"{rec['warmup'][field]!r} vs {warm_ref['warmup'][field]!r}"
                    )
    return diffs


def check_run_dirs(run_dirs: list[Path]) -> list[str]:
    records = [load_start_record(Path(path)) for path in run_dirs]
    return compare_start_records(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+")
    args = parser.parse_args()
    dirs = [Path(p) for p in args.run_dirs]
    try:
        diffs = check_run_dirs(dirs)
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"start check failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    if diffs:
        print("start check failed:")
        for line in diffs:
            print(line)
        raise SystemExit(1)
    print(f"start check passed for {len(dirs)} run directories")


if __name__ == "__main__":
    main()
