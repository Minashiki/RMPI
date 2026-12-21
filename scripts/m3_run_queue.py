#!/usr/bin/env python
"""Claim development-seed jobs from a shared pool. Does not launch other workers."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYTHON = os.environ.get("PYTHON", str(Path.home() / "anaconda3/envs/RMPI/bin/python"))
SIGMAS = (0.035, 0.07, 0.14)
PHASE1_METHODS = ("fullchain_pg", "rmpi_iso", "rmpi_shared", "es_lowdim", "rmpi")
LRS = (3e-7, 3e-6, 3e-5)
BUDGET = 1_000_000

# M2 single-job wall times in seconds. Longer jobs are claimed first.
M2_JOB_SECONDS = {
    "es_lowdim": 5105,
    "rmpi": 4274,
    "rmpi_iso": 4274,
    "rmpi_shared": 4274,
    "fullchain_pg": 3475,
}
SFG_JOB_SECONDS = 10.21 * 3600

# Change after the F4 measurement if a GPU can hold more than one SFG job.
MAX_SFG_PER_GPU = 1

MIN_HOST_AVAIL_GB = 60.0
MIN_GPU_FREE_MIB = 11.0 * 1024.0
RESOURCE_POLL_S = 60.0
RESOURCE_LOG_EVERY_S = 600.0
STOP_TIMEOUT_S = 30.0
STARTUP_SETTLE_S = 60.0
INTERRUPT_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


class WorkerInterrupted(Exception):
    def __init__(self, signum: int | None = None):
        super().__init__(f"worker interrupted by signal {signum}")
        self.signum = signum


class InterruptState:
    requested = False
    cleaning = False
    signum: int | None = None


def _on_interrupt(signum, _frame) -> None:
    if InterruptState.cleaning:
        return
    InterruptState.requested = True
    InterruptState.signum = int(signum)


def install_interrupt_handlers() -> None:
    for sig in INTERRUPT_SIGNALS:
        signal.signal(sig, _on_interrupt)


def begin_cleanup() -> None:
    InterruptState.cleaning = True
    for sig in INTERRUPT_SIGNALS:
        signal.signal(sig, signal.SIG_IGN)


def check_interrupt() -> None:
    if InterruptState.requested and not InterruptState.cleaning:
        raise WorkerInterrupted(InterruptState.signum)


def interruptible_sleep(seconds: float) -> None:
    deadline = time.time() + max(float(seconds), 0.0)
    while True:
        check_interrupt()
        remaining = deadline - time.time()
        if remaining <= 0:
            return
        time.sleep(min(0.2, remaining))


def sigma_tag(sigma: float) -> str:
    return f"{float(sigma):.3f}"


def lr_tag(lr: float) -> str:
    return f"{float(lr):.0e}".replace("e-0", "e-").replace("e+0", "e+")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return float(default)
    return float(raw)


def poll_seconds() -> float:
    return _env_float("M3_QUEUE_POLL_S", RESOURCE_POLL_S)


def log_every_seconds() -> float:
    return _env_float("M3_QUEUE_LOG_S", RESOURCE_LOG_EVERY_S)


def phase1_expect(method: str, sigma: float) -> dict:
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


def phase2_expect(sigma: float, lr: float) -> dict:
    payload = phase1_expect("sfg", sigma)
    payload.update(
        {
            "sfg_actor_lr": float(lr),
            "sfg_updates_per_step": 1.0,
            "sfg_delta": 0.01,
        }
    )
    return payload


def phase1_jobs() -> list[dict]:
    jobs = []
    for sigma in SIGMAS:
        for method in PHASE1_METHODS:
            tag = sigma_tag(sigma)
            jobs.append(
                {
                    "name": f"phase1_sigma_{tag}_{method}",
                    "method": method,
                    "sigma": float(sigma),
                    "seconds": float(M2_JOB_SECONDS[method]),
                    "config": REPO / "configs" / "m3_dev" / f"sigma_{tag}.yaml",
                    "out": REPO / "runs" / "M3" / "dev" / "phase1" / f"sigma_{tag}" / method,
                    "log": REPO / "runs" / "M3" / "logs" / f"dev_phase1_sigma_{tag}_{method}.log",
                    "expect": phase1_expect(method, sigma),
                }
            )
    jobs.sort(key=lambda job: (-job["seconds"], job["sigma"], job["method"]))
    return jobs


def phase2_jobs(sigma: float) -> list[dict]:
    jobs = []
    tag = sigma_tag(sigma)
    for lr in LRS:
        lr_name = lr_tag(lr)
        jobs.append(
            {
                "name": f"phase2_sigma_{tag}_sfg_lr_{lr_name}",
                "method": "sfg",
                "sigma": float(sigma),
                "lr": float(lr),
                "seconds": float(SFG_JOB_SECONDS),
                "config": REPO / "configs" / "m3_dev" / f"sfg_sigma_{tag}_lr_{lr_name}.yaml",
                "out": REPO / "runs" / "M3" / "dev" / "phase2" / f"sigma_{tag}" / f"sfg_lr_{lr_name}",
                "log": REPO / "runs" / "M3" / "logs" / f"dev_phase2_sfg_sigma_{tag}_lr_{lr_name}.log",
                "expect": phase2_expect(sigma, lr),
            }
        )
    jobs.sort(key=lambda job: (-job["seconds"], -float(job["lr"])))
    return jobs


def _close(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) <= 1e-12
    except (TypeError, ValueError):
        return a == b


def read_json_dict(path: Path) -> dict | None:
    """Return a JSON object, or None if the file is missing, empty, unreadable, or not a dict."""
    try:
        if not path.is_file():
            return None
        text = path.read_text()
    except (OSError, UnicodeDecodeError):
        return None
    if not str(text).strip():
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def config_matches(path: Path, expect: dict) -> bool:
    payload = read_json_dict(path)
    if payload is None:
        return False
    for key, value in expect.items():
        if key not in payload:
            return False
        if isinstance(value, float):
            if not _close(payload[key], value):
                return False
        elif payload[key] != value:
            return False
    return True


def job_complete(job: dict) -> bool:
    out = Path(job["out"])
    summary_path = out / "summary.json"
    config_path = out / "config.json"
    if not summary_path.is_file() or not config_path.is_file():
        return False
    if not config_matches(config_path, job["expect"]):
        return False
    summary = read_json_dict(summary_path)
    if summary is None:
        return False
    end_steps = summary.get("end_steps", summary.get("env_steps", 0))
    try:
        return float(end_steps) >= float(BUDGET)
    except (TypeError, ValueError):
        return False


def job_failed(job: dict) -> bool:
    return (Path(job["out"]) / "failure.json").is_file()


def apply_env(gpu: int) -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(int(gpu))
    env["MUJOCO_GL"] = "egl"
    env["MUJOCO_EGL_DEVICE_ID"] = str(int(gpu))
    env["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
    env["WANDB_MODE"] = "disabled"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["PYTHONPATH"] = (
        f"{REPO}:{REPO / 'third_party' / 'fpo-control' / 'manipulation_experiments'}:"
        f"{REPO / 'Docs' / 'response_matched_policy_improvement'}"
    )
    return env


def train_command(job: dict) -> list[str]:
    return [
        PYTHON,
        "-B",
        "-m",
        "rmpi_square.train",
        "--config",
        str(job["config"]),
        "--method",
        job["method"],
        "--seed",
        "100",
        "--out",
        str(job["out"]),
    ]


def format_dummy(template: str, job: dict) -> list[str]:
    filled = template.format(
        python=PYTHON,
        config=str(job["config"]),
        method=job["method"],
        seed=100,
        out=str(job["out"]),
        log=str(job["log"]),
        name=job["name"],
        repo=str(REPO),
    )
    return ["bash", "-lc", filled]


def _resource_override() -> dict | None:
    path = os.environ.get("M3_QUEUE_RESOURCE_FILE")
    if not path:
        return None
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict):
        return None
    return payload


def host_avail_gb() -> float:
    override = _resource_override()
    if override is not None and "host_avail_gb" in override:
        return float(override["host_avail_gb"])
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024.0 / 1024.0
    return 0.0


def gpu_free_mib(gpu: int) -> float:
    override = _resource_override()
    if override is not None:
        per_gpu_key = f"gpu{int(gpu)}_free_mib"
        if per_gpu_key in override:
            return float(override[per_gpu_key])
        if "gpu_free_mib" in override:
            value = override["gpu_free_mib"]
            if isinstance(value, dict):
                if str(int(gpu)) in value:
                    return float(value[str(int(gpu))])
                if int(gpu) in value:
                    return float(value[int(gpu)])
            else:
                return float(value)
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(int(gpu)),
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return float(out.strip().splitlines()[0])


def resources_ok(gpu: int) -> tuple[bool, str]:
    host = host_avail_gb()
    free = gpu_free_mib(gpu)
    problems = []
    if host < MIN_HOST_AVAIL_GB:
        problems.append(f"host_avail_gb={host:.2f} < {MIN_HOST_AVAIL_GB:.0f}")
    if free < MIN_GPU_FREE_MIB:
        problems.append(f"gpu{gpu}_free_mib={free:.1f} < {MIN_GPU_FREE_MIB:.0f}")
    if problems:
        return False, "; ".join(problems)
    return True, f"host_avail_gb={host:.2f} gpu{gpu}_free_mib={free:.1f}"


class FileLock:
    def __init__(self, path: Path, *, inheritable: bool = True):
        self.path = Path(path)
        self.fd: int | None = None
        self.inheritable = bool(inheritable)

    def acquire(self, *, blocking: bool) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            fcntl.flock(fd, flags)
        except BlockingIOError:
            os.close(fd)
            return False
        os.set_inheritable(fd, self.inheritable)
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f"{os.getpid()}\n".encode())
        self.fd = fd
        return True

    def fileno(self) -> int:
        if self.fd is None:
            raise RuntimeError(f"lock is not held: {self.path}")
        return self.fd

    def release(self) -> None:
        # Close only this process's descriptor. Do not LOCK_UN: a child may
        # still hold the inherited descriptor and must keep the flock.
        if self.fd is None:
            return
        os.close(self.fd)
        self.fd = None


def append_summary(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")


def write_failure(job: dict, code: int) -> None:
    path = Path(job["out"]) / "failure.json"
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"reason": "exit", "exit_code": int(code)}) + "\n")


def wait_for_resources(gpu: int, log) -> None:
    last_log = 0.0
    while True:
        check_interrupt()
        ok, detail = resources_ok(gpu)
        if ok:
            return
        now = time.time()
        if last_log == 0.0 or (now - last_log) >= log_every_seconds():
            log(f"{utc_now()} waiting for resources: {detail}")
            last_log = now
        interruptible_sleep(poll_seconds())


def try_sfg_slot(lock_dir: Path, gpu: int) -> FileLock | None:
    for index in range(int(MAX_SFG_PER_GPU)):
        lock = FileLock(lock_dir / f"sfg_gpu{int(gpu)}_slot{index}.lock")
        if lock.acquire(blocking=False):
            return lock
    return None


def acquire_sfg_slot(lock_dir: Path, gpu: int, log) -> FileLock:
    last_log = 0.0
    while True:
        check_interrupt()
        lock = try_sfg_slot(lock_dir, gpu)
        if lock is not None:
            return lock
        now = time.time()
        if last_log == 0.0 or (now - last_log) >= log_every_seconds():
            log(
                f"{utc_now()} waiting for SFG slot on gpu {gpu} "
                f"(max {MAX_SFG_PER_GPU} per GPU)"
            )
            last_log = now
        interruptible_sleep(min(poll_seconds(), 1.0) if os.environ.get("M3_QUEUE_POLL_S") else 5.0)


def acquire_startup_lock(lock_dir: Path, log) -> FileLock:
    lock = FileLock(lock_dir / "startup.lock", inheritable=False)
    last_log = 0.0
    while True:
        check_interrupt()
        if lock.acquire(blocking=False):
            return lock
        now = time.time()
        if last_log == 0.0 or (now - last_log) >= log_every_seconds():
            log(f"{utc_now()} waiting for startup lock")
            last_log = now
        interruptible_sleep(0.2)


def wait_startup_settle(proc: subprocess.Popen, seconds: float = STARTUP_SETTLE_S) -> None:
    deadline = time.time() + max(float(seconds), 0.0)
    while time.time() < deadline:
        if proc.poll() is not None:
            return
        check_interrupt()
        time.sleep(0.1)


def job_needs_run(job: dict, retry_failed: bool, force: bool) -> bool:
    if force:
        return True
    if job_complete(job):
        return False
    if (not retry_failed) and job_failed(job):
        return False
    return True


def claim_job(
    jobs: list[dict],
    retry_failed: bool,
    force: bool,
    attempted: set[str] | None = None,
) -> tuple[dict, FileLock] | None:
    attempted = attempted or set()
    for job in jobs:
        if job["name"] in attempted:
            continue
        if not job_needs_run(job, retry_failed, force):
            continue
        lock = FileLock(Path(job["lock"]))
        if not lock.acquire(blocking=False):
            continue
        if not job_needs_run(job, retry_failed, force):
            lock.release()
            continue
        return job, lock
    return None


def remaining_jobs(
    jobs: list[dict],
    retry_failed: bool,
    force: bool,
    attempted: set[str] | None = None,
) -> list[dict]:
    attempted = attempted or set()
    return [
        job
        for job in jobs
        if job["name"] not in attempted and job_needs_run(job, retry_failed, force)
    ]


def launch_job(cmd: list[str], log_path: Path, env: dict, pass_fds: list[int]) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("w")
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO),
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        pass_fds=tuple(pass_fds),
        start_new_session=True,
    )
    proc._log_handle = handle  # type: ignore[attr-defined]
    return proc


def close_job_log(proc: subprocess.Popen) -> None:
    handle = getattr(proc, "_log_handle", None)
    if handle is not None:
        handle.close()
        proc._log_handle = None  # type: ignore[attr-defined]


def finish_job(proc: subprocess.Popen) -> int:
    code = proc.wait()
    close_job_log(proc)
    return int(code)


def parent_pid(pid: int) -> int | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
        return None
    rparen = stat.rfind(")")
    if rparen < 0:
        return None
    fields = stat[rparen + 2 :].split()
    if len(fields) < 2:
        return None
    try:
        return int(fields[1])
    except ValueError:
        return None


def child_pids(pid: int) -> list[int]:
    kids = []
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return kids
    for entry in entries:
        if not entry.name.isdigit():
            continue
        child = int(entry.name)
        if parent_pid(child) == int(pid):
            kids.append(child)
    return kids


def process_tree(root: int) -> list[int]:
    out: list[int] = []
    stack = [int(root)]
    seen: set[int] = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        if not Path(f"/proc/{pid}").exists():
            continue
        out.append(pid)
        stack.extend(child_pids(pid))
    return out


def _signal_pids(pids: list[int], sig: int) -> None:
    for pid in list(pids):
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError):
            pass


def stop_training_job(proc: subprocess.Popen, timeout_s: float = STOP_TIMEOUT_S) -> int:
    """Stop only this worker's training process group and its descendants."""
    root = int(proc.pid)
    pids = process_tree(root)
    seen = set(pids)

    def refresh() -> None:
        for pid in list(pids):
            for child in child_pids(pid):
                if child not in seen:
                    seen.add(child)
                    pids.append(child)

    try:
        os.killpg(root, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    _signal_pids(pids, signal.SIGTERM)
    deadline = time.time() + float(timeout_s)
    while time.time() < deadline:
        refresh()
        alive = [pid for pid in pids if Path(f"/proc/{pid}").exists()]
        if proc.poll() is not None and not alive:
            close_job_log(proc)
            return int(proc.returncode if proc.returncode is not None else 1)
        time.sleep(0.1)
    refresh()
    try:
        os.killpg(root, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    _signal_pids(pids, signal.SIGKILL)
    try:
        code = proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        code = 1
    close_job_log(proc)
    return int(code)


def wait_for_job(proc: subprocess.Popen) -> int:
    while True:
        code = proc.poll()
        if code is not None:
            close_job_log(proc)
            return int(code)
        check_interrupt()
        time.sleep(0.1)


def run_worker(args: argparse.Namespace) -> int:
    gpu = int(args.gpu)
    worker = int(args.worker)
    phase = int(args.phase)
    if phase == 1:
        jobs = phase1_jobs()
        tag = f"phase1_gpu{gpu}_w{worker}"
    else:
        if args.sigma is None:
            raise SystemExit("phase 2 needs --sigma")
        jobs = phase2_jobs(float(args.sigma))
        tag = f"phase2_sigma_{sigma_tag(args.sigma)}_gpu{gpu}_w{worker}"
    if args.out_root:
        root = Path(args.out_root)
        for job in jobs:
            job["out"] = root / job["name"]
            job["log"] = root / "logs" / f"{job['name']}.log"
    log_dir = Path(args.log_dir) if args.log_dir else (REPO / "runs" / "M3" / "logs")
    lock_dir = Path(args.lock_dir) if args.lock_dir else log_dir
    for job in jobs:
        job["lock"] = lock_dir / f"job_{job['name']}.lock"
    summary_path = log_dir / f"queue_{tag}.jsonl"
    worker_lock = FileLock(lock_dir / f"worker_phase{phase}_w{worker}.lock")
    if not worker_lock.acquire(blocking=False):
        print(f"worker already running: phase {phase} worker {worker}", file=sys.stderr)
        return 2
    env = apply_env(gpu)
    worst = 0
    attempted: set[str] = set()
    log_dir.mkdir(parents=True, exist_ok=True)
    InterruptState.requested = False
    InterruptState.cleaning = False
    InterruptState.signum = None
    install_interrupt_handlers()
    current_proc: subprocess.Popen | None = None
    current_job_lock: FileLock | None = None
    current_slot: FileLock | None = None
    current_startup: FileLock | None = None
    current_job: dict | None = None
    current_started: str | None = None

    def log(message: str) -> None:
        print(message, flush=True)

    def release_startup_lock() -> None:
        nonlocal current_startup
        if current_startup is not None:
            current_startup.release()
            current_startup = None

    def release_held_locks() -> None:
        nonlocal current_job_lock, current_slot
        if current_job_lock is not None:
            current_job_lock.release()
            current_job_lock = None
        if current_slot is not None:
            current_slot.release()
            current_slot = None
        release_startup_lock()

    try:
        while True:
            check_interrupt()
            current_slot = None
            pending = remaining_jobs(
                jobs,
                retry_failed=bool(args.retry_failed),
                force=bool(args.force),
                attempted=attempted,
            )
            if not pending:
                break
            wait_for_resources(gpu, log)
            current_startup = acquire_startup_lock(lock_dir, log)
            ok, _detail = resources_ok(gpu)
            if not ok:
                release_startup_lock()
                interruptible_sleep(min(poll_seconds(), 0.5) if os.environ.get("M3_QUEUE_POLL_S") else 2.0)
                continue
            if phase == 2:
                current_slot = try_sfg_slot(lock_dir, gpu)
                if current_slot is None:
                    release_startup_lock()
                    log(
                        f"{utc_now()} waiting for SFG slot on gpu {gpu} "
                        f"(max {MAX_SFG_PER_GPU} per GPU)"
                    )
                    interruptible_sleep(
                        min(poll_seconds(), 1.0) if os.environ.get("M3_QUEUE_POLL_S") else 5.0
                    )
                    continue
            claimed = claim_job(
                jobs,
                retry_failed=bool(args.retry_failed),
                force=bool(args.force),
                attempted=attempted,
            )
            if claimed is None:
                if current_slot is not None:
                    current_slot.release()
                    current_slot = None
                release_startup_lock()
                interruptible_sleep(min(poll_seconds(), 0.5) if os.environ.get("M3_QUEUE_POLL_S") else 2.0)
                continue
            job, job_lock = claimed
            current_job = job
            current_job_lock = job_lock
            attempted.add(job["name"])
            started = utc_now()
            current_started = started
            skipped = False
            interrupted = False
            code = 0
            try:
                if not job_needs_run(job, bool(args.retry_failed), bool(args.force)):
                    skipped = True
                elif (not args.force) and job_complete(job):
                    skipped = True
                else:
                    Path(job["out"]).mkdir(parents=True, exist_ok=True)
                    Path(job["log"]).parent.mkdir(parents=True, exist_ok=True)
                    cmd = format_dummy(args.dummy_cmd, job) if args.dummy_cmd else train_command(job)
                    pass_fds = [job_lock.fileno()]
                    if current_slot is not None:
                        pass_fds.append(current_slot.fileno())
                    proc = launch_job(cmd, Path(job["log"]), env, pass_fds)
                    current_proc = proc
                    wait_startup_settle(proc, STARTUP_SETTLE_S)
                    release_startup_lock()
                    code = wait_for_job(proc)
                    current_proc = None
                    if code != 0:
                        worst = code if worst == 0 else worst
                        if not job_complete(job):
                            write_failure(job, code)
            except WorkerInterrupted:
                begin_cleanup()
                interrupted = True
                if current_proc is not None:
                    code = stop_training_job(current_proc)
                    current_proc = None
                ended = utc_now()
                append_summary(
                    summary_path,
                    {
                        "job": job["name"],
                        "start": started,
                        "end": ended,
                        "exit_code": code,
                        "skipped": False,
                        "interrupted": True,
                        "gpu": gpu,
                        "worker": worker,
                    },
                )
                log(f"{job['name']} start={started} end={ended} exit={code} interrupted=True")
                release_held_locks()
                worker_lock.release()
                signum = InterruptState.signum or 1
                return 128 + int(signum) if int(signum) > 0 else 1
            finally:
                if not interrupted:
                    release_held_locks()
            ended = utc_now()
            append_summary(
                summary_path,
                {
                    "job": job["name"],
                    "start": started,
                    "end": ended,
                    "exit_code": code,
                    "skipped": skipped,
                    "interrupted": False,
                    "gpu": gpu,
                    "worker": worker,
                },
            )
            log(f"{job['name']} start={started} end={ended} exit={code} skipped={skipped}")
            current_job = None
            current_started = None
    except WorkerInterrupted:
        begin_cleanup()
        if current_proc is not None:
            stop_training_job(current_proc)
            current_proc = None
        if current_job is not None and current_started is not None:
            ended = utc_now()
            append_summary(
                summary_path,
                {
                    "job": current_job["name"],
                    "start": current_started,
                    "end": ended,
                    "exit_code": 1,
                    "skipped": False,
                    "interrupted": True,
                    "gpu": gpu,
                    "worker": worker,
                },
            )
        release_held_locks()
        worker_lock.release()
        signum = InterruptState.signum or 1
        return 128 + int(signum) if int(signum) > 0 else 1
    finally:
        release_held_locks()
        worker_lock.release()
    return worst


def print_tmux(phase: int, sigma: float | None) -> None:
    py = PYTHON
    print("# M3 development-seed worker commands. Printed only; nothing is launched.")
    print("# Each line starts one worker that claims jobs from the shared pool.")
    if phase == 1:
        print("# Phase 1: start 3 workers first (GPU0: 1, GPU1: 2).")
        starts = ((0, 0), (1, 1), (1, 2))
        for gpu, worker in starts:
            session = f"m3p1_gpu{gpu}_w{worker}"
            cmd = (
                f"tmux new-session -d -s {session} "
                f"\"cd {REPO} && {py} -B {REPO / 'scripts' / 'm3_run_queue.py'} "
                f"--phase 1 --gpu {gpu} --worker {worker}\""
            )
            print(cmd)
        print("# 机器空闲时再开")
        gpu, worker = 0, 3
        session = f"m3p1_gpu{gpu}_w{worker}"
        cmd = (
            f"tmux new-session -d -s {session} "
            f"\"cd {REPO} && {py} -B {REPO / 'scripts' / 'm3_run_queue.py'} "
            f"--phase 1 --gpu {gpu} --worker {worker}\""
        )
        print(cmd)
        return
    if sigma is None:
        raise SystemExit("phase 2 needs --sigma")
    tag = sigma_tag(sigma)
    missing = []
    for lr in LRS:
        path = REPO / "configs" / "m3_dev" / f"sfg_sigma_{tag}_lr_{lr_tag(lr)}.yaml"
        if not path.is_file():
            missing.append(str(path.relative_to(REPO)))
    if missing:
        print("# Missing phase-2 configs:")
        for item in missing:
            print(f"#   {item}")
        print(
            f"# Generate with: {py} -B {REPO / 'scripts' / 'm3_make_dev_configs.py'} "
            f"--phase 2 --sigma {sigma}"
        )
    print(f"# Phase 2: one worker per GPU. Script enforces at most {MAX_SFG_PER_GPU} SFG job per GPU.")
    for gpu, worker in ((0, 0), (1, 1)):
        session = f"m3p2_s{tag.replace('.', '')}_gpu{gpu}_w{worker}"
        cmd = (
            f"tmux new-session -d -s {session} "
            f"\"cd {REPO} && {py} -B {REPO / 'scripts' / 'm3_run_queue.py'} "
            f"--phase 2 --sigma {sigma} --gpu {gpu} --worker {worker}\""
        )
        print(cmd)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=int, choices=(1, 2), required=True)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--gpu", type=int, choices=(0, 1), default=None)
    parser.add_argument("--worker", type=int, default=None)
    parser.add_argument("--dummy-cmd", default=None, help="Replace the train command; supports {out} {name} ...")
    parser.add_argument("--out-root", default=None, help="Override job output root, for tests")
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--lock-dir", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--print-tmux", action="store_true")
    args = parser.parse_args()
    if args.print_tmux:
        print_tmux(args.phase, args.sigma)
        return
    if args.gpu is None or args.worker is None:
        raise SystemExit("--gpu and --worker are required unless --print-tmux")
    if int(args.worker) < 0:
        raise SystemExit("--worker must be >= 0")
    raise SystemExit(run_worker(args))


if __name__ == "__main__":
    main()
