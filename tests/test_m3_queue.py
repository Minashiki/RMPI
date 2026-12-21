#!/usr/bin/env python
"""Shared job-pool worker behaviour with dummy commands. Does not start training."""
from __future__ import annotations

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
PY = sys.executable
QUEUE = REPO / "scripts" / "m3_run_queue.py"
TMP_ROOT = Path("/tmp/rmpi_m3_r5")
DEFAULT_RESOURCE = TMP_ROOT / "queue_default_resources.json"


def _test_env(env=None):
    merged = os.environ.copy()
    if env:
        merged.update(env)
    if not merged.get("M3_QUEUE_RESOURCE_FILE"):
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        DEFAULT_RESOURCE.write_text(
            json.dumps(
                {
                    "host_avail_gb": 200.0,
                    "gpu_free_mib": 20000.0,
                    "gpu0_free_mib": 20000.0,
                    "gpu1_free_mib": 20000.0,
                }
            )
        )
        merged["M3_QUEUE_RESOURCE_FILE"] = str(DEFAULT_RESOURCE)
    return merged


def _run(args, timeout=40, env=None):
    return subprocess.run(
        [PY, "-B", str(QUEUE), *args],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_test_env(env),
    )


def _popen(args, env=None):
    return subprocess.Popen(
        [PY, "-B", str(QUEUE), *args],
        cwd=str(REPO),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_test_env(env),
        start_new_session=True,
    )


def _load_queue():
    import importlib.util

    spec = importlib.util.spec_from_file_location("m3_run_queue", QUEUE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_complete(job: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(job["expect"]))
    (out / "summary.json").write_text(
        json.dumps({"end_steps": 1_000_000, "env_steps": 1_000_000, "auc": 0.5, "method": job["method"], "seed": 100})
    )


def _expect_map(root: Path, *, phase: int = 1, sigma: float = 0.07) -> Path:
    qmod = _load_queue()
    jobs = qmod.phase1_jobs() if phase == 1 else qmod.phase2_jobs(sigma)
    path = root / "expect.json"
    path.write_text(json.dumps({job["name"]: job["expect"] for job in jobs}))
    return path


def _complete_suffix(expect_path: Path) -> str:
    return (
        f"{PY} -c \"import json,pathlib; out=pathlib.Path('{{out}}'); "
        f"cfg=json.loads(pathlib.Path('{expect_path}').read_text())['{{name}}']; "
        f"out.joinpath('config.json').write_text(json.dumps(cfg)); "
        f"out.joinpath('summary.json').write_text(json.dumps({{{{'end_steps':1000000,'env_steps':1000000,'auc':0.5}}}}))\""
    )


def _stop_pid_files(root: Path) -> None:
    for pid_file in (root / "jobs").glob("*/pid.txt"):
        try:
            pid = int(pid_file.read_text().strip())
            os.killpg(pid, signal.SIGTERM)
        except (ProcessLookupError, ValueError, PermissionError, OSError):
            try:
                os.kill(int(pid_file.read_text().strip()), signal.SIGTERM)
            except (ProcessLookupError, ValueError, PermissionError, OSError):
                pass


def _common(root: Path, worker: int, dummy: str, extra: list[str] | None = None) -> list[str]:
    args = [
        "--phase",
        "1",
        "--gpu",
        "0",
        "--worker",
        str(worker),
        "--out-root",
        str(root / "jobs"),
        "--log-dir",
        str(root / "logs"),
        "--lock-dir",
        str(root / "locks"),
        "--dummy-cmd",
        dummy,
    ]
    if extra:
        args.extend(extra)
    return args


class TestQueue(unittest.TestCase):
    def test_print_phase1_workers_without_decimals(self):
        proc = subprocess.run(
            ["bash", str(REPO / "scripts" / "m3_dev_commands.sh"), "1"],
            cwd=str(REPO),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("tmux ")]
        self.assertEqual(len(lines), 4)
        for line in lines:
            session = line.split("-s ", 1)[1].split(" ", 1)[0]
            self.assertNotIn(".", session)
            self.assertIn("--worker", line)
            self.assertNotIn("--queue", line)
        self.assertIn("机器空闲时再开", proc.stdout)
        idle_at = proc.stdout.index("机器空闲时再开")
        self.assertGreater(proc.stdout.index(lines[3]), idle_at)
        self.assertNotIn("mkdir", proc.stdout)

        proc2 = subprocess.run(
            ["bash", str(REPO / "scripts" / "m3_dev_commands.sh"), "2", "0.07"],
            cwd=str(REPO),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        lines2 = [ln for ln in proc2.stdout.splitlines() if ln.startswith("tmux ")]
        self.assertEqual(len(lines2), 2)
        for line in lines2:
            session = line.split("-s ", 1)[1].split(" ", 1)[0]
            self.assertNotIn(".", session)

    def test_three_workers_run_fifteen_jobs_without_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "order.txt"
            expect_path = _expect_map(root)
            dummy = (
                f"mkdir -p {{out}}; "
                f"( flock 9; echo {{name}} >> {marker} ) 9>{root / 'marker.lock'}; "
                f"echo ran > {{out}}/ran.txt; "
                f"{_complete_suffix(expect_path)}"
            )
            procs = [_popen(_common(root, worker, dummy)) for worker in (0, 1, 2)]
            codes = []
            for proc in procs:
                stdout, stderr = proc.communicate(timeout=40)
                codes.append(proc.returncode)
                self.assertEqual(proc.returncode, 0, stdout + stderr)
            names = marker.read_text().splitlines()
            self.assertEqual(len(names), 15)
            self.assertEqual(len(set(names)), 15)
            ran = list((root / "jobs").glob("*/ran.txt"))
            self.assertEqual(len(ran), 15)

    def test_fourth_worker_can_join_midway(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "order.txt"
            expect_path = _expect_map(root)
            dummy = (
                f"mkdir -p {{out}}; "
                f"( flock 9; echo {{name}} >> {marker} ) 9>{root / 'marker.lock'}; "
                f"sleep 0.35; echo ran > {{out}}/ran.txt; "
                f"{_complete_suffix(expect_path)}"
            )
            procs = [_popen(_common(root, worker, dummy)) for worker in (0, 1, 2)]
            time.sleep(0.4)
            procs.append(_popen(_common(root, 3, dummy)))
            for proc in procs:
                stdout, stderr = proc.communicate(timeout=40)
                self.assertEqual(proc.returncode, 0, stdout + stderr)
            names = marker.read_text().splitlines()
            self.assertEqual(len(names), 15)
            self.assertEqual(len(set(names)), 15)

    def test_failure_skip_and_retry_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "order.txt"
            expect_path = _expect_map(root)
            dummy = (
                f"mkdir -p {{out}}; echo {{name}} >> {marker}; "
                f"if [[ {{name}} == *es_lowdim && {{name}} == *0.035* ]]; then exit 7; fi; "
                f"echo ran > {{out}}/ran.txt; "
                f"{_complete_suffix(expect_path)}"
            )
            first = _run(_common(root, 0, dummy), timeout=40)
            self.assertEqual(first.returncode, 7, first.stdout + first.stderr)
            names = marker.read_text().splitlines()
            self.assertEqual(len(names), 15)
            fail_dir = root / "jobs" / "phase1_sigma_0.035_es_lowdim"
            self.assertTrue((fail_dir / "failure.json").is_file())

            qmod = _load_queue()
            for job in qmod.phase1_jobs():
                out = root / "jobs" / job["name"]
                if job["name"].endswith("0.035_es_lowdim"):
                    continue
                _write_complete(job, out)
            marker.write_text("")
            second = _run(_common(root, 0, dummy), timeout=40)
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertEqual(marker.read_text(), "")

            third = _run(_common(root, 0, dummy, extra=["--retry-failed"]), timeout=40)
            self.assertEqual(third.returncode, 7, third.stdout + third.stderr)
            self.assertEqual(marker.read_text().splitlines(), ["phase1_sigma_0.035_es_lowdim"])

    def test_interrupted_job_without_result_is_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qmod = _load_queue()
            jobs = qmod.phase1_jobs()
            for job in jobs:
                _write_complete(job, root / "jobs" / job["name"])
            broken = root / "jobs" / jobs[0]["name"]
            (broken / "summary.json").unlink()
            marker = root / "order.txt"
            expect_path = _expect_map(root)
            dummy = f"mkdir -p {{out}}; echo {{name}} >> {marker}; {_complete_suffix(expect_path)}"
            proc = _run(_common(root, 0, dummy), timeout=40)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(marker.read_text().splitlines(), [jobs[0]["name"]])

    def _pid_alive(self, pid: int) -> bool:
        return Path(f"/proc/{pid}").exists()

    def _wait_for_file(self, path: Path, timeout: float = 10.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if path.is_file() and path.read_text().strip():
                return
            time.sleep(0.05)
        self.fail(f"timed out waiting for {path}")

    def _run_signal_interrupt(self, signum: int) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            starts = root / "starts.txt"
            dummy = (
                f"mkdir -p {{out}}; echo $$ > {{out}}/pid.txt; "
                f"sleep 40 & echo $! > {{out}}/gpid.txt; "
                f"( flock 9; echo start {{name}} >> {starts} ) 9>{root / 'starts.lock'}; "
                f"wait"
            )
            worker = _popen(_common(root, 0, dummy))
            self._wait_for_file(starts)
            job_name = starts.read_text().splitlines()[0].split(" ", 1)[1]
            job_dir = root / "jobs" / job_name
            self._wait_for_file(job_dir / "pid.txt")
            self._wait_for_file(job_dir / "gpid.txt")
            child_pid = int((job_dir / "pid.txt").read_text().strip())
            grand_pid = int((job_dir / "gpid.txt").read_text().strip())
            os.kill(worker.pid, signum)
            qmod = _load_queue()
            for job in qmod.phase1_jobs():
                if job["name"] == job_name:
                    continue
                _write_complete(job, root / "jobs" / job["name"])
            expect_path = _expect_map(root)
            rerun_dummy = (
                f"mkdir -p {{out}}; "
                f"( flock 9; echo start {{name}} >> {starts} ) 9>{root / 'starts.lock'}; "
                f"{_complete_suffix(expect_path)}"
            )
            other = _popen(_common(root, 1, rerun_dummy))
            overlap = False
            deadline = time.time() + 35
            while time.time() < deadline:
                start_lines = [
                    line
                    for line in starts.read_text().splitlines()
                    if line == f"start {job_name}"
                ]
                if len(start_lines) >= 2 and (
                    self._pid_alive(child_pid) or self._pid_alive(grand_pid)
                ):
                    overlap = True
                    break
                if worker.poll() is not None and other.poll() is not None:
                    break
                time.sleep(0.05)
            self.assertFalse(overlap, "same job ran twice at once")
            worker.wait(timeout=5)
            self.assertNotEqual(worker.returncode, 0)
            deadline = time.time() + 5
            while time.time() < deadline and (self._pid_alive(child_pid) or self._pid_alive(grand_pid)):
                time.sleep(0.05)
            self.assertFalse(self._pid_alive(child_pid), f"child {child_pid} still alive")
            self.assertFalse(self._pid_alive(grand_pid), f"grandchild {grand_pid} still alive")
            self.assertFalse((job_dir / "failure.json").exists())
            summary_files = list((root / "logs").glob("queue_*.jsonl"))
            self.assertTrue(summary_files)
            rows = []
            for path in summary_files:
                rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
            interrupted = [row for row in rows if row.get("job") == job_name and row.get("interrupted")]
            self.assertTrue(interrupted, rows)
            other.wait(timeout=20)
            self.assertEqual(other.returncode, 0)
            start_lines = [line for line in starts.read_text().splitlines() if line == f"start {job_name}"]
            self.assertGreaterEqual(len(start_lines), 2, starts.read_text())
            self.assertFalse(self._pid_alive(child_pid))
            if other.poll() is None:
                other.kill()
                other.wait(timeout=5)
            _stop_pid_files(root)

    def test_sigint_stops_children_and_allows_rerun(self):
        self._run_signal_interrupt(signal.SIGINT)

    def test_sigterm_stops_children_and_allows_rerun(self):
        self._run_signal_interrupt(signal.SIGTERM)

    def test_sighup_stops_children_and_allows_rerun(self):
        self._run_signal_interrupt(signal.SIGHUP)

    def test_signal_while_waiting_for_resources_exits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resource = root / "resources.json"
            resource.write_text(json.dumps({"host_avail_gb": 1.0, "gpu_free_mib": 20000}))
            dummy = "mkdir -p {out}; echo ran > {out}/ran.txt"
            env = {
                "M3_QUEUE_RESOURCE_FILE": str(resource),
                "M3_QUEUE_POLL_S": "0.2",
                "M3_QUEUE_LOG_S": "0.2",
            }
            proc = _popen(_common(root, 0, dummy), env=env)
            time.sleep(0.6)
            self.assertIsNone(proc.poll())
            self.assertFalse(list((root / "jobs").glob("*/ran.txt")))
            os.kill(proc.pid, signal.SIGTERM)
            stdout, stderr = proc.communicate(timeout=10)
            self.assertNotEqual(proc.returncode, 0, stdout + stderr)
            self.assertFalse(list((root / "jobs").glob("*/ran.txt")))

    def test_kill9_worker_does_not_restart_live_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            starts = root / "starts.txt"
            dummy = (
                f"mkdir -p {{out}}; echo $$ > {{out}}/pid.txt; "
                f"( flock 9; echo start {{name}} >> {starts} ) 9>{root / 'starts.lock'}; "
                f"sleep 8; echo done {{name}} >> {starts}"
            )
            worker = _popen(_common(root, 0, dummy))
            deadline = time.time() + 10
            while time.time() < deadline:
                if starts.is_file() and starts.read_text().strip():
                    break
                time.sleep(0.1)
            self.assertTrue(starts.is_file() and starts.read_text().strip(), "child did not start")
            first = starts.read_text().splitlines()[0]
            job_name = first.split(" ", 1)[1]
            os.kill(worker.pid, signal.SIGKILL)
            worker.wait(timeout=5)
            other = _popen(_common(root, 1, dummy))
            time.sleep(1.5)
            starts_now = [line for line in starts.read_text().splitlines() if line == f"start {job_name}"]
            self.assertEqual(len(starts_now), 1, starts.read_text())
            other.kill()
            other.wait(timeout=5)
            _stop_pid_files(root)
            time.sleep(0.2)

    def test_same_worker_number_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dummy = "mkdir -p {out}; echo $$ > {out}/pid.txt; sleep 6"
            proc = _popen(_common(root, 0, dummy))
            time.sleep(0.4)
            blocked = _run(_common(root, 0, dummy), timeout=10)
            self.assertEqual(blocked.returncode, 2, blocked.stdout + blocked.stderr)
            self.assertIn("already running", blocked.stderr)
            proc.kill()
            proc.wait(timeout=5)
            _stop_pid_files(root)

    def test_waits_when_host_memory_or_gpu_memory_is_low(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resource = root / "resources.json"
            resource.write_text(json.dumps({"host_avail_gb": 1.0, "gpu_free_mib": 20000}))
            marker = root / "order.txt"
            expect_path = _expect_map(root)
            dummy = f"mkdir -p {{out}}; echo {{name}} >> {marker}; {_complete_suffix(expect_path)}"
            env = {
                "M3_QUEUE_RESOURCE_FILE": str(resource),
                "M3_QUEUE_POLL_S": "0.2",
                "M3_QUEUE_LOG_S": "0.2",
            }
            proc = _popen(_common(root, 0, dummy), env=env)
            time.sleep(0.7)
            self.assertFalse(marker.exists() and marker.read_text().strip())
            self.assertIsNone(proc.poll())
            resource.write_text(json.dumps({"host_avail_gb": 200.0, "gpu_free_mib": 20000}))
            stdout, stderr = proc.communicate(timeout=40)
            self.assertEqual(proc.returncode, 0, stdout + stderr)
            self.assertEqual(len(marker.read_text().splitlines()), 15)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resource = root / "resources.json"
            resource.write_text(json.dumps({"host_avail_gb": 200.0, "gpu_free_mib": 100}))
            marker = root / "order.txt"
            expect_path = _expect_map(root)
            dummy = f"mkdir -p {{out}}; echo {{name}} >> {marker}; {_complete_suffix(expect_path)}"
            env = {
                "M3_QUEUE_RESOURCE_FILE": str(resource),
                "M3_QUEUE_POLL_S": "0.2",
                "M3_QUEUE_LOG_S": "0.2",
            }
            proc = _popen(_common(root, 0, dummy), env=env)
            time.sleep(0.7)
            self.assertFalse(marker.exists() and marker.read_text().strip())
            resource.write_text(json.dumps({"host_avail_gb": 200.0, "gpu_free_mib": 20000}))
            stdout, stderr = proc.communicate(timeout=40)
            self.assertEqual(proc.returncode, 0, stdout + stderr)
            self.assertEqual(len(marker.read_text().splitlines()), 15)

    def test_phase2_at_most_one_sfg_per_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counter = root / "counter.txt"
            peak = root / "peak.txt"
            counter.write_text("0")
            peak.write_text("0")
            expect_path = _expect_map(root, phase=2, sigma=0.07)
            dummy = (
                f"mkdir -p {{out}}; "
                f"{PY} - <<'PY'\n"
                f"import fcntl, time\n"
                f"from pathlib import Path\n"
                f"counter = Path({str(counter)!r})\n"
                f"peak = Path({str(peak)!r})\n"
                f"lock_path = Path({str(root / 'count.lock')!r})\n"
                f"lock_path.touch()\n"
                f"with lock_path.open('a+') as handle:\n"
                f"    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)\n"
                f"    value = int(counter.read_text() or '0') + 1\n"
                f"    counter.write_text(str(value))\n"
                f"    peak.write_text(str(max(int(peak.read_text() or '0'), value)))\n"
                f"time.sleep(0.8)\n"
                f"with lock_path.open('a+') as handle:\n"
                f"    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)\n"
                f"    counter.write_text(str(int(counter.read_text() or '0') - 1))\n"
                f"PY\n"
                f"{_complete_suffix(expect_path)}"
            )
            common = [
                "--phase",
                "2",
                "--sigma",
                "0.07",
                "--gpu",
                "0",
                "--out-root",
                str(root / "jobs"),
                "--log-dir",
                str(root / "logs"),
                "--lock-dir",
                str(root / "locks"),
                "--dummy-cmd",
                dummy,
            ]
            env = {"M3_QUEUE_POLL_S": "0.2", "M3_QUEUE_LOG_S": "0.2"}
            procs = [
                _popen([*common, "--worker", "0"], env=env),
                _popen([*common, "--worker", "1"], env=env),
            ]
            for proc in procs:
                stdout, stderr = proc.communicate(timeout=40)
                self.assertEqual(proc.returncode, 0, stdout + stderr)
            self.assertEqual(int(peak.read_text()), 1)

    def test_gpu0_short_memory_gpu1_runs_all_fifteen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resource = root / "resources.json"
            resource.write_text(
                json.dumps({"host_avail_gb": 200.0, "gpu0_free_mib": 100.0, "gpu1_free_mib": 20000.0})
            )
            marker = root / "order.txt"
            expect_path = _expect_map(root)
            dummy = (
                f"mkdir -p {{out}}; "
                f"( flock 9; echo {{name}} >> {marker} ) 9>{root / 'marker.lock'}; "
                f"{_complete_suffix(expect_path)}"
            )
            env = {
                "M3_QUEUE_RESOURCE_FILE": str(resource),
                "M3_QUEUE_POLL_S": "0.2",
                "M3_QUEUE_LOG_S": "0.2",
            }
            gpu0 = _popen(_common(root, 0, dummy), env=env)
            gpu1_args = _common(root, 1, dummy)
            gpu1_args[gpu1_args.index("--gpu") + 1] = "1"
            gpu1 = _popen(gpu1_args, env=env)
            stdout, stderr = gpu1.communicate(timeout=60)
            self.assertEqual(gpu1.returncode, 0, stdout + stderr)
            names = marker.read_text().splitlines()
            self.assertEqual(len(names), 15)
            self.assertEqual(len(set(names)), 15)
            self.assertIsNone(gpu0.poll())
            os.kill(gpu0.pid, signal.SIGTERM)
            gpu0.communicate(timeout=10)

    def test_three_workers_do_not_pass_together_when_memory_fits_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resource = root / "resources.json"
            resource.write_text(json.dumps({"host_avail_gb": 65.0, "gpu_free_mib": 20000}))
            starts = root / "starts.txt"
            live = root / "live.txt"
            live.write_text("0")
            peak = root / "peak.txt"
            peak.write_text("0")
            expect_path = _expect_map(root)
            helper = root / "hold_one.py"
            helper.write_text(
                "import fcntl, json, time\n"
                "from pathlib import Path\n"
                f"resource = Path({str(resource)!r})\n"
                f"starts = Path({str(starts)!r})\n"
                f"live = Path({str(live)!r})\n"
                f"peak = Path({str(peak)!r})\n"
                f"lock = Path({str(root / 'live.lock')!r})\n"
                "lock.touch()\n"
                "with lock.open('a+') as handle:\n"
                "    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)\n"
                "    value = int(live.read_text() or '0') + 1\n"
                "    live.write_text(str(value))\n"
                "    peak.write_text(str(max(int(peak.read_text() or '0'), value)))\n"
                "    prev = starts.read_text() if starts.exists() else ''\n"
                "    starts.write_text(prev + 'start\\n')\n"
                "resource.write_text(json.dumps({'host_avail_gb': 1.0, 'gpu_free_mib': 20000}))\n"
                "time.sleep(1.2)\n"
                "with lock.open('a+') as handle:\n"
                "    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)\n"
                "    left = int(live.read_text() or '0') - 1\n"
                "    live.write_text(str(left))\n"
                "    if left <= 0:\n"
                "        resource.write_text(json.dumps({'host_avail_gb': 65.0, 'gpu_free_mib': 20000}))\n"
            )
            dummy = f"mkdir -p {{out}}; {PY} {helper}; {_complete_suffix(expect_path)}"
            env = {
                "M3_QUEUE_RESOURCE_FILE": str(resource),
                "M3_QUEUE_POLL_S": "0.2",
                "M3_QUEUE_LOG_S": "0.2",
            }
            procs = [_popen(_common(root, worker, dummy), env=env) for worker in (0, 1, 2)]
            time.sleep(2.0)
            self.assertEqual(int(peak.read_text()), 1, starts.read_text() if starts.exists() else "")
            for proc in procs:
                stdout, stderr = proc.communicate(timeout=90)
                self.assertEqual(proc.returncode, 0, stdout + stderr)
            self.assertEqual(int(peak.read_text()), 1)

    def test_corrupted_result_files_are_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qmod = _load_queue()
            jobs = qmod.phase1_jobs()
            for job in jobs:
                _write_complete(job, root / "jobs" / job["name"])
            cases = [
                (jobs[0], "config.json", ""),
                (jobs[1], "summary.json", "{"),
                (jobs[2], "config.json", "[]"),
                (jobs[3], "summary.json", None),
            ]
            for job, name, content in cases:
                path = root / "jobs" / job["name"] / name
                if content is None:
                    path.write_text("{}")
                    path.chmod(0)
                else:
                    path.write_text(content)
            marker = root / "order.txt"
            expect_path = _expect_map(root)
            dummy = (
                f"mkdir -p {{out}}; rm -f {{out}}/config.json {{out}}/summary.json; "
                f"echo {{name}} >> {marker}; {_complete_suffix(expect_path)}"
            )
            try:
                proc = _run(_common(root, 0, dummy), timeout=40)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                names = marker.read_text().splitlines()
                self.assertEqual(sorted(names), sorted(job["name"] for job, _, _ in cases))
            finally:
                unread = root / "jobs" / jobs[3]["name"] / "summary.json"
                if unread.exists():
                    unread.chmod(0o644)

    def test_r4_and_new_workers_share_fifteen_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r4 = root / "m3_run_queue_r4.py"
            shown = subprocess.run(
                ["git", "show", "81e37bd:scripts/m3_run_queue.py"],
                cwd=str(REPO),
                capture_output=True,
                text=True,
            )
            self.assertEqual(shown.returncode, 0, shown.stderr)
            r4.write_text(shown.stdout)
            marker = root / "order.txt"
            expect_path = _expect_map(root)
            dummy = (
                f"mkdir -p {{out}}; "
                f"( flock 9; echo {{name}} >> {marker} ) 9>{root / 'marker.lock'}; "
                f"{_complete_suffix(expect_path)}"
            )
            new_proc = _popen(_common(root, 0, dummy))
            old_args = _common(root, 1, dummy)
            old_proc = subprocess.Popen(
                [PY, "-B", str(r4), *old_args],
                cwd=str(REPO),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=_test_env(),
                start_new_session=True,
            )
            for proc in (new_proc, old_proc):
                stdout, stderr = proc.communicate(timeout=60)
                self.assertEqual(proc.returncode, 0, stdout + stderr)
            names = marker.read_text().splitlines()
            self.assertEqual(len(names), 15)
            self.assertEqual(len(set(names)), 15)

    def test_signal_while_waiting_for_startup_lock_exits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock_dir = root / "locks"
            lock_dir.mkdir()
            holder = subprocess.Popen(
                [
                    PY,
                    "-c",
                    "import fcntl, os, time, pathlib; p=pathlib.Path(%r); p.parent.mkdir(parents=True, exist_ok=True); fd=os.open(p, os.O_RDWR|os.O_CREAT); fcntl.flock(fd, fcntl.LOCK_EX); time.sleep(30)"
                    % str(lock_dir / "startup.lock"),
                ],
                start_new_session=True,
            )
            try:
                time.sleep(0.3)
                dummy = "mkdir -p {out}; echo ran > {out}/ran.txt"
                proc = _popen(_common(root, 0, dummy))
                time.sleep(0.6)
                self.assertIsNone(proc.poll())
                self.assertFalse(list((root / "jobs").glob("*/ran.txt")))
                os.kill(proc.pid, signal.SIGTERM)
                stdout, stderr = proc.communicate(timeout=10)
                self.assertNotEqual(proc.returncode, 0, stdout + stderr)
                self.assertFalse(list((root / "jobs").glob("*/ran.txt")))
            finally:
                if holder.poll() is None:
                    os.kill(holder.pid, signal.SIGTERM)
                    holder.wait(timeout=5)


class TestStartAndCleanup(unittest.TestCase):
    def test_check_start_detects_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a"
            b = Path(tmp) / "b"
            for run, flags in ((a, [1, 0]), (b, [1, 0])):
                run.mkdir()
                (run / "config.json").write_text(json.dumps({"method": "rmpi"}))
                (run / "eval.jsonl").write_text(
                    json.dumps({"env_steps": 0, "lengths": [3, 4], "success_flags": flags}) + "\n"
                )
                (run / "metrics.jsonl").write_text(
                    json.dumps(
                        {
                            "phase": "warmup",
                            "env_steps": 9,
                            "successes": 1,
                            "mean_length": 3.0,
                            "osc_overflow_rate": 0.0,
                            "gripper_sign_flip_rate": 0.0,
                        }
                    )
                    + "\n"
                )
            proc = subprocess.run(
                [PY, "-B", str(REPO / "scripts" / "m3_check_start.py"), str(a), str(b)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            (b / "eval.jsonl").write_text(
                json.dumps({"env_steps": 0, "lengths": [3, 5], "success_flags": [1, 0]}) + "\n"
            )
            proc = subprocess.run(
                [PY, "-B", str(REPO / "scripts" / "m3_check_start.py"), str(a), str(b)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("lengths", proc.stdout)

    def test_cleanup_removes_named_files_only(self):
        sys.path[:0] = [str(REPO)]
        from rmpi_square.train import cleanup_run_outputs

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "summary.json").write_text("{}")
            (out / "failure.json").write_text("{}")
            (out / "metrics.jsonl").write_text("{}\n")
            (out / "eval.jsonl").write_text("{}\n")
            (out / "theta_step_0.safetensors").write_text("x")
            nested = out / "nested"
            nested.mkdir()
            (nested / "theta_step_1.safetensors").write_text("y")
            (out / "keep.txt").write_text("z")
            cleanup_run_outputs(out)
            self.assertFalse((out / "summary.json").exists())
            self.assertFalse((out / "failure.json").exists())
            self.assertFalse((out / "metrics.jsonl").exists())
            self.assertFalse((out / "eval.jsonl").exists())
            self.assertFalse((out / "theta_step_0.safetensors").exists())
            self.assertTrue((nested / "theta_step_1.safetensors").exists())
            self.assertTrue((out / "keep.txt").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
