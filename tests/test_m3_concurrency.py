#!/usr/bin/env python
"""Unit checks for F4 overlap timing, PSS, and stopping only this script's jobs."""
from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "m3_concurrency.py"


def _load():
    spec = importlib.util.spec_from_file_location("m3_concurrency", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


CONC = _load()


class TestConcurrencyHelpers(unittest.TestCase):
    def test_fully_covered_requires_entire_round(self):
        busy = [(10.0, 20.0), (20.0, 30.0)]
        self.assertTrue(CONC.fully_covered(12.0, 18.0, busy))
        self.assertTrue(CONC.fully_covered(18.0, 25.0, busy))
        self.assertFalse(CONC.fully_covered(8.0, 12.0, busy))
        self.assertFalse(CONC.fully_covered(28.0, 32.0, busy))

    def test_reconstruct_and_select_overlap_rounds(self):
        events = [
            {"t": 2.0, "row": {"phase": "warmup", "round": 0}},
            {"t": 8.0, "row": {"phase": "sfg_warmup_critic", "round": 1, "critic_s": 6.0, "q_steps": 3}},
            {"t": 12.0, "row": {"phase": "train", "round": 1, "sim_s": 1, "infer_s": 0, "train_s": 1, "direction_s": 0, "update_s": 1, "cache_s": 0}},
            {"t": 16.0, "row": {"phase": "train", "round": 2, "sim_s": 1, "infer_s": 0, "train_s": 1, "direction_s": 0, "update_s": 1, "cache_s": 0}},
        ]
        timing = CONC.reconstruct_intervals(events, job_start=0.0)
        self.assertEqual(len(timing["train"]), 2)
        self.assertEqual(timing["train"][0]["start_t"], 8.0)
        self.assertEqual(timing["warmup_critic"]["start_t"], 2.0)
        other = {
            "busy": [
                {"start_t": 7.0, "end_t": 13.0},
            ]
        }
        used, excluded = CONC.select_overlap_rounds(timing, other)
        self.assertEqual([row["round"] for row in used], [1])
        self.assertEqual([row["round"] for row in excluded], [2])

    def test_first_train_round_excluded_from_rmpi_baseline(self):
        events = [
            {"t": 2.0, "row": {"phase": "warmup", "round": 0}},
            {"t": 12.0, "row": {"phase": "train", "round": 1, "sim_s": 1, "infer_s": 0, "train_s": 8, "direction_s": 0, "update_s": 1, "cache_s": 0}},
            {"t": 16.0, "row": {"phase": "train", "round": 2, "sim_s": 1, "infer_s": 0, "train_s": 1, "direction_s": 0, "update_s": 1, "cache_s": 0}},
            {"t": 20.0, "row": {"phase": "train", "round": 3, "sim_s": 1, "infer_s": 0, "train_s": 1, "direction_s": 0, "update_s": 1, "cache_s": 0}},
        ]
        timing = CONC.reconstruct_intervals(events, job_start=0.0)
        used, excluded = CONC.select_overlap_rounds(timing, None, exclude_first_train=True)
        self.assertEqual([row["round"] for row in used], [2, 3])
        self.assertEqual([row["round"] for row in excluded], [1])
        self.assertIn("critic warmup", excluded[0]["reason"])

    def test_metrics_watcher_ignores_leftover_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            metrics = run_dir / "metrics.jsonl"
            metrics.write_text(json.dumps({"phase": "train", "round": 1}) + "\n")
            times = Path(tmp) / "times.jsonl"
            watcher = CONC.MetricsWatcher(run_dir, times, job_start=time.time())
            watcher.poll_once()
            self.assertEqual(watcher.events, [])
            metrics.unlink()
            watcher.poll_once()
            metrics.write_text(json.dumps({"phase": "warmup", "round": 0}) + "\n")
            watcher.poll_once()
            self.assertEqual(len(watcher.events), 1)
            self.assertEqual(watcher.events[0]["row"]["phase"], "warmup")

    def test_tree_pss_positive_for_self(self):
        pss = CONC.tree_pss_kb(os.getpid())
        self.assertGreater(pss, 0)

    def test_signal_stops_started_jobs_and_does_not_mark_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            helper = root / "run_one_stage.py"
            helper.write_text(
                "\n".join(
                    [
                        "import importlib.util, os, sys",
                        "from pathlib import Path",
                        f"SCRIPT = Path({str(SCRIPT)!r})",
                        "spec = importlib.util.spec_from_file_location('m3_concurrency', SCRIPT)",
                        "mod = importlib.util.module_from_spec(spec)",
                        "spec.loader.exec_module(mod)",
                        "mod.train_cmd = lambda *a, **k: ['sleep', '40']",
                        "mod.host_avail_gb = lambda: 999.0",
                        "mod.gpu_free_mib = lambda: 99999.0",
                        "out = Path(sys.argv[1])",
                        "stage = {'name': 'solo_rmpi', 'jobs': [{'tag': 'rmpi', 'method': 'rmpi', 'config': out / 'cfg.yaml', 'max_rounds': 1}]}",
                        "mod.InterruptState.requested = False",
                        "mod.InterruptState.cleaning = False",
                        "mod.install_interrupt_handlers()",
                        "result = mod.run_stage(stage, out, os.environ.copy(), 0, True)",
                        "print(result['status'], flush=True)",
                        "raise SystemExit(0 if result['status'] == 'ok' else 1)",
                    ]
                )
                + "\n"
            )
            proc = subprocess.Popen(
                [sys.executable, "-B", str(helper), str(root / "out")],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            deadline = time.time() + 10
            child_pids = []
            while time.time() < deadline:
                child_pids = CONC.process_tree(proc.pid)
                child_pids = [pid for pid in child_pids if pid != proc.pid]
                if child_pids:
                    break
                time.sleep(0.1)
            self.assertTrue(child_pids, "stage job did not start")
            os.kill(proc.pid, signal.SIGTERM)
            stdout, stderr = proc.communicate(timeout=35)
            self.assertNotEqual(proc.returncode, 0, stdout + stderr)
            self.assertIn("interrupted", stdout)
            for pid in child_pids:
                self.assertFalse(Path(f"/proc/{pid}").exists(), f"job pid {pid} still alive")
            status = json.loads((root / "out" / "solo_rmpi" / "status.json").read_text())
            self.assertEqual(status["status"], "interrupted")
            self.assertFalse(CONC.stage_done(root / "out" / "solo_rmpi", "solo_rmpi"))

    def test_stop_process_tree_leaves_unrelated_child(self):
        own = subprocess.Popen(["sleep", "30"], start_new_session=True)
        other = subprocess.Popen(["sleep", "30"], start_new_session=True)
        try:
            time.sleep(0.2)
            CONC.stop_process_tree(own.pid, timeout_s=5)
            own.wait(timeout=5)
            self.assertIsNotNone(own.returncode)
            self.assertIsNone(other.poll())
        finally:
            for proc in (own, other):
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
