#!/usr/bin/env python
"""Select shared sigma and SFG actor lr from development-seed summaries."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SIGMAS = (0.035, 0.07, 0.14)
PHASE1_METHODS = ("fullchain_pg", "rmpi_iso", "rmpi_shared", "es_lowdim", "rmpi")
LRS = (3e-7, 3e-6, 3e-5)
MARGIN = 0.01  # 1 percentage point on the success-rate AUC
MARGIN_TOL = 1e-12
DEFAULT_SIGMA = 0.07
DEFAULT_LR = 3e-6
BUDGET = 1_000_000


def _load_check_start():
    path = REPO / "scripts" / "m3_check_start.py"
    spec = importlib.util.spec_from_file_location("m3_check_start", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _sigma_tag(sigma: float) -> str:
    return f"{sigma:.3f}"


def _lr_tag(lr: float) -> str:
    return f"{float(lr):.0e}".replace("e-0", "e-").replace("e+0", "e+")


def _close(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) <= 1e-12
    except (TypeError, ValueError):
        return False


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def reaches_margin(best: float, default: float) -> bool:
    """True when best is at least 1 percentage point above default."""
    return (float(best) - float(default)) >= (MARGIN - MARGIN_TOL)


def select_sigma_from_means(means: dict) -> dict:
    best = max(SIGMAS, key=lambda s: (means[s], -abs(s - DEFAULT_SIGMA)))
    chosen = best
    if best != DEFAULT_SIGMA and not reaches_margin(means[best], means[DEFAULT_SIGMA]):
        chosen = DEFAULT_SIGMA
    return {"best": best, "chosen": chosen, "margin": MARGIN}


def select_lr_from_scores(scores: dict, eliminated: list[float] | None = None) -> dict:
    eliminated = [float(x) for x in (eliminated or [])]
    remaining = [lr for lr in LRS if not any(_close(lr, e) for e in eliminated)]
    if not remaining:
        raise RuntimeError("all SFG learning-rate candidates diverged; user must decide")
    best = max(remaining, key=lambda x: (scores[x], -abs(x - DEFAULT_LR)))
    chosen = best
    default_alive = any(_close(lr, DEFAULT_LR) for lr in remaining)
    if default_alive and (not _close(best, DEFAULT_LR)) and not reaches_margin(scores[best], scores[DEFAULT_LR]):
        chosen = DEFAULT_LR
    return {
        "best": best,
        "chosen": chosen,
        "margin": MARGIN,
        "eliminated": [_lr_tag(x) for x in eliminated],
        "remaining": [_lr_tag(x) for x in remaining],
    }


def _expect_phase1(method: str, sigma: float) -> dict:
    return {
        "method": method,
        "seed": 100,
        "sigma": float(sigma),
        "eval_set": "dev",
        "eval_scenes": 200,
        "eval_every_steps": 50000,
        "budget_steps": BUDGET,
        "action_rms_aim": 0.99,
    }


def _expect_phase2(sigma: float, lr: float) -> dict:
    payload = _expect_phase1("sfg", sigma)
    payload.update(
        {
            "sfg_actor_lr": float(lr),
            "sfg_updates_per_step": 1.0,
            "sfg_delta": 0.01,
        }
    )
    return payload


def _check_fields(payload: dict, expect: dict, label: str, problems: list[str]) -> None:
    for key, value in expect.items():
        if key not in payload:
            problems.append(f"{label}: missing {key}")
            continue
        got = payload[key]
        if isinstance(value, float) or isinstance(got, float):
            if not _close(got, value):
                problems.append(f"{label}: {key}={got!r} expected {value!r}")
        elif got != value:
            problems.append(f"{label}: {key}={got!r} expected {value!r}")


def _score_ok(auc, label: str, problems: list[str]) -> float | None:
    try:
        value = float(auc)
    except (TypeError, ValueError):
        problems.append(f"{label}: score is not a number ({auc!r})")
        return None
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        problems.append(f"{label}: score {value!r} is not finite in [0, 1]")
        return None
    return value


def _sigma_from_run_dir(run_dir: Path) -> float | None:
    for part in Path(run_dir).parts:
        if part.startswith("sigma_"):
            try:
                return float(part.split("_", 1)[1])
            except ValueError:
                break
    config_path = Path(run_dir) / "config.json"
    if config_path.is_file():
        try:
            return float(_read_json(config_path).get("sigma"))
        except (TypeError, ValueError, json.JSONDecodeError, OSError):
            return None
    return None


def validate_run(run_dir: Path, expect: dict, problems: list[str], *, allow_nonfinite: bool) -> dict | None:
    label = str(run_dir)
    failure_path = run_dir / "failure.json"
    config_path = run_dir / "config.json"
    if failure_path.is_file():
        failure = _read_json(failure_path)
        if allow_nonfinite and failure.get("reason") == "non_finite":
            if not config_path.is_file():
                problems.append(f"{label}: missing config.json")
                return None
            config = _read_json(config_path)
            _check_fields(config, expect, f"{label} config.json", problems)
            return {"eliminated": True, "failure": failure, "dir": label, "config": config}
        problems.append(f"{label}: failure.json reason={failure.get('reason')!r}")
        return None
    summary_path = run_dir / "summary.json"
    if not config_path.is_file():
        problems.append(f"{label}: missing config.json")
        return None
    if not summary_path.is_file():
        problems.append(f"{label}: missing summary.json")
        return None
    config = _read_json(config_path)
    summary = _read_json(summary_path)
    _check_fields(config, expect, f"{label} config.json", problems)
    if "method" in expect and summary.get("method") != expect["method"]:
        problems.append(f"{label} summary.json: method={summary.get('method')!r} expected {expect['method']!r}")
    if "seed" in expect and int(summary.get("seed", -1)) != int(expect["seed"]):
        problems.append(f"{label} summary.json: seed={summary.get('seed')!r} expected {expect['seed']}")
    end_steps = summary.get("end_steps", summary.get("env_steps"))
    try:
        end_ok = float(end_steps) >= float(BUDGET)
    except (TypeError, ValueError):
        end_ok = False
    if not end_ok:
        problems.append(f"{label}: end_steps={end_steps!r} < {BUDGET}")
    auc = _score_ok(summary.get("auc"), f"{label} summary.json", problems)
    return {"eliminated": False, "auc": auc, "dir": label, "summary": summary, "config": config}


def _check_starts(run_dirs: list[Path], problems: list[str]) -> None:
    """Compare step-0 eval across all runs; compare warmup only within the same sigma."""
    checker = _load_check_start()
    records = []
    try:
        for path in run_dirs:
            records.append(checker.load_start_record(Path(path)))
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as exc:
        problems.append(f"start check failed: {exc}")
        return
    if len(records) >= 2:
        ref = records[0]
        for rec in records[1:]:
            for field in checker.EVAL_FIELDS:
                if rec[field] != ref[field]:
                    problems.append(
                        f"{rec['dir']} {field} differs from {ref['dir']}: "
                        f"{rec[field]!r} vs {ref[field]!r}"
                    )
    groups: dict[float | None, list[dict]] = {}
    for rec, path in zip(records, run_dirs):
        groups.setdefault(_sigma_from_run_dir(Path(path)), []).append(rec)
    for group in groups.values():
        warm_records = [rec for rec in group if rec["warmup"] is not None]
        if len(warm_records) < 2:
            continue
        warm_ref = warm_records[0]
        for rec in warm_records[1:]:
            for field in checker.WARMUP_FIELDS:
                if rec["warmup"][field] != warm_ref["warmup"][field]:
                    problems.append(
                        f"{rec['dir']} warmup.{field} differs from {warm_ref['dir']}: "
                        f"{rec['warmup'][field]!r} vs {warm_ref['warmup'][field]!r}"
                    )


def collect_phase1(root: Path, *, check: bool) -> tuple[dict, list[str]]:
    problems: list[str] = []
    means = {}
    detail = {}
    run_dirs = []
    for sigma in SIGMAS:
        scores = []
        per = {}
        for method in PHASE1_METHODS:
            run_dir = root / "phase1" / f"sigma_{_sigma_tag(sigma)}" / method
            run_dirs.append(run_dir)
            if check:
                info = validate_run(run_dir, _expect_phase1(method, sigma), problems, allow_nonfinite=False)
                auc = None if info is None else info.get("auc")
            else:
                summary_path = run_dir / "summary.json"
                if not summary_path.is_file():
                    problems.append(f"{run_dir}: missing summary.json")
                    auc = None
                else:
                    auc = _score_ok(_read_json(summary_path).get("auc"), str(summary_path), problems)
            if auc is None:
                continue
            scores.append(auc)
            per[method] = auc
        if len(scores) == len(PHASE1_METHODS):
            means[sigma] = sum(scores) / len(scores)
            detail[_sigma_tag(sigma)] = per
    if check:
        _check_starts(run_dirs, problems)
    if problems:
        return {}, problems
    choice = select_sigma_from_means(means)
    result = {
        "means": {_sigma_tag(k): v for k, v in means.items()},
        "detail": detail,
        "best": choice["best"],
        "chosen": choice["chosen"],
        "margin": MARGIN,
    }
    return result, []


def collect_phase2(root: Path, sigma: float, *, check: bool) -> tuple[dict, list[str]]:
    problems: list[str] = []
    scores = {}
    eliminated = []
    run_dirs = []
    tag = _sigma_tag(sigma)
    for lr in LRS:
        run_dir = root / "phase2" / f"sigma_{tag}" / f"sfg_lr_{_lr_tag(lr)}"
        run_dirs.append(run_dir)
        if check:
            info = validate_run(run_dir, _expect_phase2(sigma, lr), problems, allow_nonfinite=True)
            if info is not None and info.get("eliminated"):
                eliminated.append(lr)
                continue
            auc = None if info is None else info.get("auc")
        else:
            failure_path = run_dir / "failure.json"
            if failure_path.is_file() and _read_json(failure_path).get("reason") == "non_finite":
                eliminated.append(lr)
                continue
            summary_path = run_dir / "summary.json"
            if not summary_path.is_file():
                problems.append(f"{run_dir}: missing summary.json")
                auc = None
            else:
                auc = _score_ok(_read_json(summary_path).get("auc"), str(summary_path), problems)
        if auc is None:
            continue
        scores[lr] = auc
    live_dirs = []
    for lr, run_dir in zip(LRS, run_dirs):
        if not any(_close(lr, e) for e in eliminated):
            live_dirs.append(run_dir)
    if check:
        phase1_rmpi = root / "phase1" / f"sigma_{tag}" / "rmpi"
        if not phase1_rmpi.is_dir():
            problems.append(f"{phase1_rmpi}: missing phase-1 rmpi run for start check")
        elif live_dirs:
            _check_starts([*live_dirs, phase1_rmpi], problems)
    if problems:
        return {}, problems
    if len(eliminated) == len(LRS):
        return {}, ["all SFG learning-rate candidates diverged; user must decide"]
    try:
        choice = select_lr_from_scores(scores, eliminated)
    except RuntimeError as exc:
        return {}, [str(exc)]
    result = {
        "scores": {_lr_tag(k): v for k, v in scores.items()},
        "best": choice["best"],
        "chosen": choice["chosen"],
        "margin": MARGIN,
        "sigma": sigma,
        "eliminated": choice["eliminated"],
        "remaining": choice["remaining"],
    }
    return result, []


def write_m4_config(sigma: float, lr: float, path: Path) -> None:
    base = yaml.safe_load((REPO / "configs" / "m3_square.yaml").read_text())
    base["sigma"] = float(sigma)
    base["action_rms_cap"] = "auto"
    base["eval_set"] = "formal"
    base["sfg_actor_lr"] = float(lr)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(base, sort_keys=False))


def write_selection_record(root: Path, phase: str, payload: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    phase_path = root / f"selection_phase{phase}.json"
    phase_path.write_text(json.dumps(payload, indent=2))
    merged_path = root / "selection.json"
    merged = {}
    if merged_path.is_file():
        merged = json.loads(merged_path.read_text())
        if not isinstance(merged, dict):
            merged = {}
    merged[f"phase{phase}"] = payload
    merged_path.write_text(json.dumps(merged, indent=2))


def _is_under_configs(path: Path) -> bool:
    try:
        path.resolve().relative_to((REPO / "configs").resolve())
        return True
    except ValueError:
        return False


def build_demo_from_smoke(smoke_root: Path, demo_root: Path) -> None:
    """Fill the 15+3 layout from smoke summaries so the selection rule can run."""
    mapping = {
        "fullchain_pg": smoke_root / "fullchain_pg" / "summary.json",
        "rmpi_iso": smoke_root / "rmpi_iso" / "summary.json",
        "rmpi_shared": smoke_root / "rmpi_shared" / "summary.json",
        "es_lowdim": smoke_root / "es_lowdim" / "summary.json",
        "rmpi": smoke_root / "rmpi" / "summary.json",
        "sfg": smoke_root / "sfg" / "summary.json",
    }
    for method, src in mapping.items():
        if not src.exists():
            raise FileNotFoundError(src)
    for sigma in SIGMAS:
        for method in PHASE1_METHODS:
            dest = demo_root / "phase1" / f"sigma_{_sigma_tag(sigma)}" / method / "summary.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(mapping[method].read_text())
    for lr in LRS:
        dest = demo_root / "phase2" / "sigma_0.070" / f"sfg_lr_{_lr_tag(lr)}" / "summary.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(mapping["sfg"].read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(REPO / "runs" / "M3" / "dev"))
    parser.add_argument("--out", default=str(REPO / "configs" / "m4_square.yaml"))
    parser.add_argument("--demo-smoke", default=None, help="Build a demo tree from smoke summaries")
    parser.add_argument("--phase", choices=("1", "2", "both"), default="both")
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--skip-checks", action="store_true", help="Demo mode: skip input validation")
    args = parser.parse_args()
    root = Path(args.root)
    out = Path(args.out)
    check = not bool(args.skip_checks)
    if args.skip_checks and _is_under_configs(out):
        print("demo/skip-checks mode refuses to write under configs/", file=sys.stderr)
        raise SystemExit(1)
    if args.demo_smoke:
        if not args.skip_checks:
            print("demo mode requires --skip-checks", file=sys.stderr)
            raise SystemExit(1)
        demo_root = Path(args.root)
        build_demo_from_smoke(Path(args.demo_smoke), demo_root)
        root = demo_root
    result = {}
    sigma = args.sigma
    if args.phase in {"1", "both"}:
        phase1, problems = collect_phase1(root, check=check)
        if problems:
            print("phase 1 input check failed; user must decide", file=sys.stderr)
            for line in problems:
                print(line, file=sys.stderr)
            raise SystemExit(1)
        result["phase1"] = phase1
        sigma = float(phase1["chosen"])
        print(json.dumps({"phase1": phase1}, indent=2))
        write_selection_record(root, "1", phase1)
    if args.phase in {"2", "both"}:
        if sigma is None:
            raise SystemExit("phase 2 needs --sigma or a completed phase 1")
        phase2, problems = collect_phase2(root, sigma, check=check)
        if problems:
            print("phase 2 selection failed; user must decide", file=sys.stderr)
            for line in problems:
                print(line, file=sys.stderr)
            raise SystemExit(1)
        result["phase2"] = phase2
        print(json.dumps({"phase2": phase2}, indent=2))
        write_selection_record(root, "2", phase2)
        write_m4_config(sigma, float(phase2["chosen"]), out)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
