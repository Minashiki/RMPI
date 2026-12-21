#!/usr/bin/env python
"""Selection-script input checks, margins, elimination, and record writes."""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable


def _load_select():
    path = REPO / "scripts" / "m3_select.py"
    spec = importlib.util.spec_from_file_location("m3_select", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


SEL = _load_select()


def _eval_row():
    return {
        "n": 2,
        "successes": 1,
        "success_rate": 0.5,
        "lengths": [10, 20],
        "success_flags": [1, 0],
        "env_steps": 0,
        "round": 0,
    }


def _warmup_row(sigma: float = 0.07):
    # Warmup uses sigma noise, so different sigma values produce different stats.
    scale = int(round(float(sigma) * 1000))
    return {
        "phase": "warmup",
        "round": 0,
        "env_steps": 100 + scale,
        "successes": 1,
        "mean_length": 12.0 + float(sigma),
        "osc_overflow_rate": 0.0,
        "gripper_sign_flip_rate": 0.1,
    }


def _write_run(run_dir: Path, *, method: str, sigma: float, auc: float, lr: float | None = None, **overrides):
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "method": method,
        "seed": 100,
        "sigma": float(sigma),
        "eval_set": "dev",
        "eval_scenes": 200,
        "eval_every_steps": 50000,
        "budget_steps": 1_000_000,
        "action_rms_aim": 0.99,
    }
    if lr is not None:
        config.update({"sfg_actor_lr": float(lr), "sfg_updates_per_step": 1.0, "sfg_delta": 0.01})
    config.update(overrides)
    summary = {
        "method": method,
        "seed": 100,
        "env_steps": 1_000_000,
        "end_steps": 1_000_000,
        "auc": auc,
    }
    (run_dir / "config.json").write_text(json.dumps(config))
    (run_dir / "summary.json").write_text(json.dumps(summary))
    (run_dir / "eval.jsonl").write_text(json.dumps(_eval_row()) + "\n")
    (run_dir / "metrics.jsonl").write_text(json.dumps(_warmup_row(sigma)) + "\n")


def _fill_phase1(root: Path, scores: dict[tuple[float, str], float] | None = None) -> None:
    for sigma in SEL.SIGMAS:
        for method in SEL.PHASE1_METHODS:
            auc = 0.50 if scores is None else scores.get((sigma, method), 0.50)
            if sigma == 0.07 and scores is None:
                auc = 0.50
            _write_run(root / "phase1" / f"sigma_{SEL._sigma_tag(sigma)}" / method, method=method, sigma=sigma, auc=auc)


def _fill_phase2(root: Path, sigma: float, scores: dict[float, float]) -> None:
    for lr in SEL.LRS:
        _write_run(
            root / "phase2" / f"sigma_{SEL._sigma_tag(sigma)}" / f"sfg_lr_{SEL._lr_tag(lr)}",
            method="sfg",
            sigma=sigma,
            auc=scores[lr],
            lr=lr,
        )


def _fill_phase1_rmpi(root: Path, sigma: float) -> None:
    _write_run(
        root / "phase1" / f"sigma_{SEL._sigma_tag(sigma)}" / "rmpi",
        method="rmpi",
        sigma=sigma,
        auc=0.50,
    )


class TestSelectRules(unittest.TestCase):
    def test_exactly_one_percentage_point_counts(self):
        means = {0.035: 0.50, 0.07: 0.56, 0.14: 0.57}
        choice = SEL.select_sigma_from_means(means)
        self.assertEqual(choice["best"], 0.14)
        self.assertEqual(choice["chosen"], 0.14)
        scores = {3e-7: 0.50, 3e-6: 0.56, 3e-5: 0.57}
        lr_choice = SEL.select_lr_from_scores(scores)
        self.assertEqual(lr_choice["chosen"], 3e-5)

    def test_nan_score_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fill_phase1(root)
            bad = root / "phase1" / "sigma_0.035" / "rmpi" / "summary.json"
            payload = json.loads(bad.read_text())
            payload["auc"] = float("nan")
            bad.write_text(json.dumps(payload))
            result, problems = SEL.collect_phase1(root, check=True)
            self.assertTrue(problems)
            self.assertEqual(result, {})
            self.assertTrue(any("not finite" in p or "score" in p for p in problems))

    def test_each_mismatch_fails(self):
        cases = [
            ("method", "frozen"),
            ("seed", 0),
            ("sigma", 0.14),
            ("eval_set", "formal"),
            ("eval_scenes", 8),
            ("eval_every_steps", 0),
            ("budget_steps", 100),
            ("action_rms_aim", 1.0),
        ]
        for key, value in cases:
            with self.subTest(key=key):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    _fill_phase1(root)
                    cfg_path = root / "phase1" / "sigma_0.070" / "rmpi" / "config.json"
                    cfg = json.loads(cfg_path.read_text())
                    cfg[key] = value
                    cfg_path.write_text(json.dumps(cfg))
                    result, problems = SEL.collect_phase1(root, check=True)
                    self.assertTrue(problems, msg=key)
                    self.assertEqual(result, {})

    def test_end_steps_and_start_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fill_phase1(root)
            summary_path = root / "phase1" / "sigma_0.070" / "rmpi" / "summary.json"
            summary = json.loads(summary_path.read_text())
            summary["end_steps"] = 10
            summary_path.write_text(json.dumps(summary))
            _, problems = SEL.collect_phase1(root, check=True)
            self.assertTrue(any("end_steps" in p for p in problems))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fill_phase1(root)
            eval_path = root / "phase1" / "sigma_0.035" / "fullchain_pg" / "eval.jsonl"
            row = _eval_row()
            row["success_flags"] = [0, 0]
            eval_path.write_text(json.dumps(row) + "\n")
            _, problems = SEL.collect_phase1(root, check=True)
            self.assertTrue(any("success_flags" in p for p in problems))

    def test_phase1_warmup_may_differ_across_sigma(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fill_phase1(root)
            result, problems = SEL.collect_phase1(root, check=True)
            self.assertEqual(problems, [])
            self.assertTrue(result)
            warm_035 = json.loads(
                (root / "phase1" / "sigma_0.035" / "rmpi" / "metrics.jsonl").read_text().splitlines()[0]
            )
            warm_014 = json.loads(
                (root / "phase1" / "sigma_0.140" / "rmpi" / "metrics.jsonl").read_text().splitlines()[0]
            )
            self.assertNotEqual(warm_035["env_steps"], warm_014["env_steps"])

    def test_phase1_same_sigma_warmup_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fill_phase1(root)
            metrics_path = root / "phase1" / "sigma_0.070" / "rmpi" / "metrics.jsonl"
            row = _warmup_row(0.07)
            row["env_steps"] = 999
            metrics_path.write_text(json.dumps(row) + "\n")
            result, problems = SEL.collect_phase1(root, check=True)
            self.assertTrue(problems)
            self.assertEqual(result, {})
            self.assertTrue(any("warmup.env_steps" in p for p in problems))

    def test_phase1_any_step0_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fill_phase1(root)
            eval_path = root / "phase1" / "sigma_0.140" / "es_lowdim" / "eval.jsonl"
            row = _eval_row()
            row["lengths"] = [10, 21]
            eval_path.write_text(json.dumps(row) + "\n")
            result, problems = SEL.collect_phase1(root, check=True)
            self.assertTrue(problems)
            self.assertEqual(result, {})
            self.assertTrue(any("lengths" in p for p in problems))

    def test_phase2_fields_and_elimination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fill_phase1_rmpi(root, 0.07)
            _fill_phase2(root, 0.07, {3e-7: 0.40, 3e-6: 0.50, 3e-5: 0.60})
            cfg_path = root / "phase2" / "sigma_0.070" / "sfg_lr_3e-5" / "config.json"
            cfg = json.loads(cfg_path.read_text())
            cfg["sfg_delta"] = 0.02
            cfg_path.write_text(json.dumps(cfg))
            _, problems = SEL.collect_phase2(root, 0.07, check=True)
            self.assertTrue(any("sfg_delta" in p for p in problems))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fill_phase1_rmpi(root, 0.07)
            _fill_phase2(root, 0.07, {3e-7: 0.40, 3e-6: 0.50, 3e-5: 0.90})
            fail_dir = root / "phase2" / "sigma_0.070" / "sfg_lr_3e-5"
            (fail_dir / "failure.json").write_text(json.dumps({"reason": "non_finite", "quantity": "critic_loss"}))
            (fail_dir / "summary.json").unlink()
            result, problems = SEL.collect_phase2(root, 0.07, check=True)
            self.assertEqual(problems, [])
            self.assertEqual(result["chosen"], 3e-6)
            self.assertIn("3e-5", result["eliminated"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fill_phase1_rmpi(root, 0.07)
            _fill_phase2(root, 0.07, {3e-7: 0.55, 3e-6: 0.10, 3e-5: 0.40})
            fail_dir = root / "phase2" / "sigma_0.070" / "sfg_lr_3e-6"
            (fail_dir / "failure.json").write_text(json.dumps({"reason": "non_finite"}))
            (fail_dir / "summary.json").unlink()
            result, problems = SEL.collect_phase2(root, 0.07, check=True)
            self.assertEqual(problems, [])
            self.assertEqual(result["chosen"], 3e-7)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fill_phase1_rmpi(root, 0.07)
            _fill_phase2(root, 0.07, {3e-7: 0.1, 3e-6: 0.1, 3e-5: 0.1})
            for lr in SEL.LRS:
                run_dir = root / "phase2" / "sigma_0.070" / f"sfg_lr_{SEL._lr_tag(lr)}"
                (run_dir / "failure.json").write_text(json.dumps({"reason": "non_finite"}))
                (run_dir / "summary.json").unlink()
            result, problems = SEL.collect_phase2(root, 0.07, check=True)
            self.assertTrue(problems)
            self.assertEqual(result, {})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fill_phase1_rmpi(root, 0.07)
            _fill_phase2(root, 0.07, {3e-7: 0.40, 3e-6: 0.50, 3e-5: 0.90})
            fail_dir = root / "phase2" / "sigma_0.070" / "sfg_lr_3e-5"
            (fail_dir / "failure.json").write_text(json.dumps({"reason": "non_finite", "quantity": "critic_loss"}))
            (fail_dir / "summary.json").unlink()
            cfg_path = fail_dir / "config.json"
            cfg = json.loads(cfg_path.read_text())
            cfg["sfg_actor_lr"] = 1e-4
            cfg_path.write_text(json.dumps(cfg))
            result, problems = SEL.collect_phase2(root, 0.07, check=True)
            self.assertTrue(problems)
            self.assertEqual(result, {})
            self.assertTrue(any("sfg_actor_lr" in p for p in problems))

    def test_records_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            SEL.write_selection_record(root, "1", {"chosen": 0.07})
            SEL.write_selection_record(root, "2", {"chosen": 3e-6})
            merged = json.loads((root / "selection.json").read_text())
            self.assertEqual(merged["phase1"]["chosen"], 0.07)
            self.assertEqual(merged["phase2"]["chosen"], 3e-6)
            self.assertTrue((root / "selection_phase1.json").is_file())
            self.assertTrue((root / "selection_phase2.json").is_file())

    def test_phase2_start_must_match_phase1_rmpi(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fill_phase1_rmpi(root, 0.07)
            _fill_phase2(root, 0.07, {3e-7: 0.40, 3e-6: 0.50, 3e-5: 0.60})
            eval_path = root / "phase2" / "sigma_0.070" / "sfg_lr_3e-6" / "eval.jsonl"
            row = _eval_row()
            row["success_flags"] = [0, 0]
            eval_path.write_text(json.dumps(row) + "\n")
            result, problems = SEL.collect_phase2(root, 0.07, check=True)
            self.assertTrue(problems)
            self.assertEqual(result, {})
            self.assertTrue(any("success_flags" in p for p in problems))

    def test_phase2_single_remaining_lr_still_checks_phase1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fill_phase1_rmpi(root, 0.07)
            _fill_phase2(root, 0.07, {3e-7: 0.40, 3e-6: 0.50, 3e-5: 0.90})
            for lr in (3e-7, 3e-5):
                fail_dir = root / "phase2" / "sigma_0.070" / f"sfg_lr_{SEL._lr_tag(lr)}"
                (fail_dir / "failure.json").write_text(json.dumps({"reason": "non_finite"}))
                (fail_dir / "summary.json").unlink()
            metrics_path = root / "phase2" / "sigma_0.070" / "sfg_lr_3e-6" / "metrics.jsonl"
            row = _warmup_row(0.07)
            row["env_steps"] = 999
            metrics_path.write_text(json.dumps(row) + "\n")
            result, problems = SEL.collect_phase2(root, 0.07, check=True)
            self.assertTrue(problems)
            self.assertEqual(result, {})
            self.assertTrue(any("warmup.env_steps" in p for p in problems))

    def test_phase2_missing_phase1_rmpi_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fill_phase2(root, 0.07, {3e-7: 0.40, 3e-6: 0.50, 3e-5: 0.60})
            result, problems = SEL.collect_phase2(root, 0.07, check=True)
            self.assertTrue(problems)
            self.assertEqual(result, {})
            self.assertTrue(any("missing phase-1 rmpi" in p for p in problems))

    def test_cli_mismatch_writes_nothing_and_demo_refuses_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fill_phase1(root)
            cfg_path = root / "phase1" / "sigma_0.070" / "rmpi" / "config.json"
            cfg = json.loads(cfg_path.read_text())
            cfg["eval_set"] = "formal"
            cfg_path.write_text(json.dumps(cfg))
            proc = subprocess.run(
                [PY, "-B", str(REPO / "scripts" / "m3_select.py"), "--root", str(root), "--phase", "1", "--out", str(root / "out.yaml")],
                cwd=str(REPO),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse((root / "selection.json").exists())
            self.assertFalse((root / "selection_phase1.json").exists())
        proc = subprocess.run(
            [
                PY,
                "-B",
                str(REPO / "scripts" / "m3_select.py"),
                "--skip-checks",
                "--phase",
                "2",
                "--sigma",
                "0.07",
                "--root",
                str(REPO / "runs" / "M3" / "select_demo"),
                "--out",
                str(REPO / "configs" / "m4_square.yaml"),
            ],
            cwd=str(REPO),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("configs", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
