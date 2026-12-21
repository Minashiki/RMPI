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
import threading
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


TMP_ROOT = Path("/tmp/rmpi_m3_r6")
QUICK_SRC = REPO / "runs" / "M3" / "timing" / "concurrency_quick"


def _copy_quick_stage(stage: str, dest: Path) -> Path:
    src = QUICK_SRC / stage
    dest.mkdir(parents=True, exist_ok=True)
    for path in src.iterdir():
        if path.is_file() and (path.name.endswith("_metrics_times.jsonl") or path.name == "status.json"):
            (dest / path.name).write_bytes(path.read_bytes())
        elif path.is_dir() and (path / "metrics.jsonl").is_file():
            target = dest / path.name
            target.mkdir(exist_ok=True)
            (target / "metrics.jsonl").write_bytes((path / "metrics.jsonl").read_bytes())
            if (path / "summary.json").is_file():
                (target / "summary.json").write_bytes((path / "summary.json").read_bytes())
            if (path / "failure.json").is_file():
                (target / "failure.json").write_bytes((path / "failure.json").read_bytes())
    return dest


class TestR5Timing(unittest.TestCase):
    def setUp(self):
        TMP_ROOT.mkdir(parents=True, exist_ok=True)

    def test_stage2_sfg_round2_counted_after_stop_extension(self):
        dest = TMP_ROOT / "quick_sfg_rmpi"
        if dest.exists():
            for child in dest.rglob("*"):
                if child.is_file():
                    child.unlink()
        _copy_quick_stage("sfg_rmpi", dest)
        status = json.loads((dest / "status.json").read_text())
        jobs = {job["tag"]: job for job in status["jobs"]}
        rmpi = dict(jobs["rmpi"])
        sfg = dict(jobs["sfg_3e-6"])
        rmpi["metrics_times"] = str(dest / "rmpi_metrics_times.jsonl")
        sfg["metrics_times"] = str(dest / "sfg_3e-6_metrics_times.jsonl")
        rmpi["out"] = str(dest / "rmpi")
        sfg["out"] = str(dest / "sfg_3e-6")
        rmpi["stop_t"] = float(sfg["end_t"])
        rmpi_timing = CONC.job_timing(dest, rmpi)
        sfg_timing = CONC.job_timing(dest, sfg)
        self.assertIsNotNone(rmpi_timing.get("incomplete_train"))
        used, excluded = CONC.select_overlap_rounds(sfg_timing, rmpi_timing)
        self.assertIn(2, [row["round"] for row in used])
        self.assertNotIn(2, [row["round"] for row in excluded])
        complete_rounds = [item["round"] for item in rmpi_timing["train"]]
        self.assertEqual(complete_rounds, [1, 2, 3, 4, 5])
        used_rmpi, _ = CONC.select_overlap_rounds(rmpi_timing, sfg_timing, exclude_first_train=True)
        self.assertNotIn(6, [row["round"] for row in used_rmpi])
        walls = [row["wall_s"] for row in used_rmpi]
        self.assertTrue(walls)
        self.assertAlmostEqual(sum(walls) / len(walls), sum(row["wall_s"] for row in used_rmpi) / len(used_rmpi))

    def test_warmup_critic_overlap_ratio_threshold(self):
        busy_high = [(0.0, 9.1)]
        busy_low = [(0.0, 8.9)]
        high = CONC.overlap_ratio(0.0, 10.0, busy_high)
        low = CONC.overlap_ratio(0.0, 10.0, busy_low)
        self.assertGreaterEqual(high, 0.90)
        self.assertLess(low, 0.90)
        self.assertTrue(high + 1e-12 >= CONC.WARMUP_CRITIC_OVERLAP_MIN)
        self.assertFalse(low + 1e-12 >= CONC.WARMUP_CRITIC_OVERLAP_MIN)

    def test_companion_mid_exit_is_not_treated_as_solo(self):
        dest = TMP_ROOT / "quick_sfg_sfg"
        _copy_quick_stage("sfg_sfg", dest)
        status = json.loads((dest / "status.json").read_text())
        jobs = {job["tag"]: job for job in status["jobs"]}
        main = dict(jobs["sfg_3e-6"])
        companion = dict(jobs["sfg_3e-5"])
        main["metrics_times"] = str(dest / "sfg_3e-6_metrics_times.jsonl")
        companion["metrics_times"] = str(dest / "sfg_3e-5_metrics_times.jsonl")
        main["out"] = str(dest / "sfg_3e-6")
        companion_dir = dest / "sfg_3e-5"
        companion["out"] = str(companion_dir)
        lines = (dest / "sfg_3e-5_metrics_times.jsonl").read_text().splitlines()
        truncated = dest / "sfg_3e-5_metrics_times_cut.jsonl"
        truncated.write_text("\n".join(lines[:2]) + "\n")
        companion["metrics_times"] = str(truncated)
        companion["exit_code"] = 1
        companion["stopped_by_script"] = False
        companion["companion_exit_t"] = json.loads(lines[1])["t"]
        companion_dir.mkdir(exist_ok=True)
        (companion_dir / "failure.json").write_text(json.dumps({"reason": "non_finite"}))
        info = CONC.companion_exit_report(companion)
        self.assertIsNotNone(info)
        self.assertEqual(info["reason"], "non_finite")
        self.assertEqual(info["exit_t"], companion["companion_exit_t"])
        main_timing = CONC.job_timing(dest, main)
        companion_timing = CONC.job_timing(dest, companion)
        used, excluded = CONC.select_overlap_rounds(main_timing, companion_timing)
        solo_used, _ = CONC.select_overlap_rounds(main_timing, None)
        self.assertEqual([row["round"] for row in solo_used], [1, 2])
        self.assertNotEqual([row["round"] for row in used], [1, 2])
        self.assertTrue(excluded)

    def test_incomplete_round_not_used_in_average(self):
        events = [
            {"t": 2.0, "row": {"phase": "warmup", "round": 0}},
            {"t": 8.0, "row": {"phase": "train", "round": 1, "sim_s": 1, "infer_s": 0, "train_s": 1, "direction_s": 0, "update_s": 1, "cache_s": 0}},
            {"t": 12.0, "row": {"phase": "train", "round": 2, "sim_s": 1, "infer_s": 0, "train_s": 1, "direction_s": 0, "update_s": 1, "cache_s": 0}},
        ]
        timing = CONC.reconstruct_intervals(
            events,
            job_start=0.0,
            stop_t=20.0,
            stopped_by_script=True,
            method="rmpi",
            max_rounds=80,
        )
        self.assertEqual([item["round"] for item in timing["train"]], [1, 2])
        self.assertEqual(timing["incomplete_train"]["start_t"], 12.0)
        self.assertEqual(timing["incomplete_train"]["end_t"], 20.0)
        used, _ = CONC.select_overlap_rounds(timing, None, exclude_first_train=True)
        self.assertEqual([row["round"] for row in used], [2])
        self.assertEqual(used[0]["wall_s"], 4.0)

    def test_stop_dummy_does_not_wait_full_timeout(self):
        proc = subprocess.Popen(["sleep", "30"], start_new_session=True)
        try:
            time.sleep(0.2)
            t0 = time.time()
            CONC.stop_process_tree(proc.pid, timeout_s=30)
            elapsed = time.time() - t0
            self.assertLess(elapsed, 5.0, f"stop_process_tree waited {elapsed:.2f}s")
            proc.wait(timeout=5)
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)

    def test_companion_tags_and_skip_requires_same_params(self):
        configs = {"rmpi": Path("r"), "sfg_3e-6": Path("a"), "companion": Path("c")}
        specs = CONC.stage_specs(configs, True, companion_lr=3e-6, companion_seed=101)
        stage = next(item for item in specs if item["name"] == "sfg_sfg")
        tags = [job["tag"] for job in stage["jobs"]]
        self.assertEqual(tags[0], "main_3e-6")
        self.assertEqual(tags[1], "companion_3e-6_s101")
        self.assertEqual(stage["jobs"][0]["seed"], 100)
        self.assertEqual(stage["jobs"][1]["seed"], 101)
        self.assertEqual(stage["jobs"][1]["max_rounds"], 4)
        self.assertEqual(stage["jobs"][1]["stop_when"], "main_3e-6")
        with tempfile.TemporaryDirectory(dir=str(TMP_ROOT)) as tmp:
            stage_dir = Path(tmp)
            (stage_dir / "status.json").write_text(
                json.dumps(
                    {
                        "protocol": "r5",
                        "status": "ok",
                        "companion_lr": 3e-5,
                        "companion_seed": 100,
                        "jobs": [
                            {
                                "tag": "main_3e-6",
                                "method": "sfg",
                                "out": str(stage_dir / "main_3e-6"),
                                "metrics_times": str(stage_dir / "main_3e-6_metrics_times.jsonl"),
                                "exit_code": 0,
                            },
                            {
                                "tag": "companion_3e-5_s100",
                                "method": "sfg",
                                "out": str(stage_dir / "companion_3e-5_s100"),
                                "metrics_times": str(stage_dir / "companion_3e-5_s100_metrics_times.jsonl"),
                                "exit_code": -15,
                                "stopped_by_script": True,
                            },
                        ],
                    }
                )
            )
            for tag in ("main_3e-6", "companion_3e-5_s100"):
                run = stage_dir / tag
                run.mkdir()
                rows = [{"phase": "train", "round": 1}, {"phase": "train", "round": 2}]
                text = "".join(json.dumps(row) + "\n" for row in rows)
                (run / "metrics.jsonl").write_text(text)
                (stage_dir / f"{tag}_metrics_times.jsonl").write_text(
                    "".join(json.dumps({"t": 1.0, "row": row}) + "\n" for row in rows)
                )
                (run / "summary.json").write_text("{}")
            self.assertTrue(
                CONC.stage_done(stage_dir, "sfg_sfg", companion_lr=3e-5, companion_seed=100)
            )
            self.assertFalse(
                CONC.stage_done(stage_dir, "sfg_sfg", companion_lr=3e-6, companion_seed=100)
            )
            self.assertFalse(
                CONC.stage_done(stage_dir, "sfg_sfg", companion_lr=3e-5, companion_seed=101)
            )

    def _formal_sfg_events(self, n_train: int, train_end0: float = 15.0, train_dt: float = 10.0) -> list[dict]:
        events = [
            {"t": 1.0, "row": {"phase": "warmup", "round": 0}},
            {"t": 2.0, "row": {"phase": "warmup", "round": 1}},
            {"t": 3.0, "row": {"phase": "warmup", "round": 2}},
            {"t": 8.0, "row": {"phase": "sfg_warmup_critic", "round": 3, "critic_s": 1.0, "q_steps": 1}},
        ]
        for index in range(n_train):
            events.append(
                {
                    "t": train_end0 + index * train_dt,
                    "row": {
                        "phase": "train",
                        "round": 3 + index,
                        "sim_s": 1.0,
                        "infer_s": 0.0,
                        "cache_s": 0.0,
                        "critic_s": 1.0,
                        "actor_s": 1.0,
                        "q_steps": 1,
                        "actor_steps": 1,
                    },
                }
            )
        return events

    def test_formal_round_numbers_keep_tail_until_four_train_rounds(self):
        main_events = self._formal_sfg_events(2, train_end0=20.0, train_dt=20.0)
        main_timing = CONC.reconstruct_intervals(main_events, job_start=0.0, method="sfg", max_rounds=2)
        self.assertEqual([item["round"] for item in main_timing["train"]], [3, 4])
        for n_done in (1, 2, 3):
            events = self._formal_sfg_events(n_done)
            last_t = float(events[-1]["t"])
            stop_t = last_t + 30.0
            timing = CONC.reconstruct_intervals(
                events,
                job_start=0.0,
                stop_t=stop_t,
                stopped_by_script=True,
                method="sfg",
                max_rounds=4,
            )
            self.assertIsNotNone(timing.get("incomplete_train"), f"n_done={n_done}")
            self.assertEqual(timing["incomplete_train"]["start_t"], last_t)
            self.assertEqual(timing["incomplete_train"]["end_t"], stop_t)
            used, excluded = CONC.select_overlap_rounds(main_timing, timing)
            self.assertEqual([row["round"] for row in used], [3, 4], f"n_done={n_done} excluded={excluded}")
        events = self._formal_sfg_events(4)
        timing = CONC.reconstruct_intervals(
            events,
            job_start=0.0,
            stop_t=float(events[-1]["t"]) + 30.0,
            stopped_by_script=True,
            method="sfg",
            max_rounds=4,
        )
        self.assertIsNone(timing.get("incomplete_train"))
        self.assertEqual(len(timing["train"]), 4)

    def _run_companion_exit_watch(self, companion_code: int) -> None:
        companion = subprocess.Popen(
            [sys.executable, "-c", f"import time; time.sleep(1.0); raise SystemExit({int(companion_code)})"],
            start_new_session=True,
        )
        main = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(4.0)"],
            start_new_session=True,
        )
        actual = {}

        def _watch() -> None:
            companion.wait()
            actual["t"] = time.time()
            actual["code"] = companion.returncode

        watcher = threading.Thread(target=_watch, daemon=True)
        watcher.start()
        wait_job = {"tag": "main_3e-6"}
        companion_job = {"tag": "companion_3e-6_s101"}
        try:
            CONC.wait_for_main_watching_companions(main, wait_job, [(companion, companion_job)])
            watcher.join(timeout=2)
            self.assertIn("t", actual)
            self.assertEqual(actual["code"], int(companion_code))
            self.assertEqual(companion_job.get("exit_code"), int(companion_code))
            self.assertIsNotNone(companion_job.get("companion_exit_t"))
            self.assertEqual(companion_job.get("end_t"), companion_job.get("companion_exit_t"))
            self.assertLessEqual(abs(float(companion_job["companion_exit_t"]) - float(actual["t"])), 1.0)
            self.assertGreater(float(wait_job["end_t"]) - float(companion_job["companion_exit_t"]), 1.5)
        finally:
            for proc in (companion, main):
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=5)

    def test_companion_exit_time_recorded_when_exit_zero(self):
        self._run_companion_exit_watch(0)

    def test_companion_exit_time_recorded_when_exit_nonzero(self):
        self._run_companion_exit_watch(1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
