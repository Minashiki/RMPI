#!/usr/bin/env python
"""F4 same-GPU concurrency measurement. Formal runs are launched by the user."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
PYTHON = os.environ.get("PYTHON", str(Path.home() / "anaconda3/envs/RMPI/bin/python"))
GPU = 1
PROTOCOL = "r5"
STOP_TIMEOUT_S = 30.0
INTERRUPT_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
FIRST_TRAIN_EXCLUDE_REASON = "first train round excluded: extra critic warmup"
WARMUP_CRITIC_OVERLAP_MIN = 0.90
EVAL_SLOWDOWN_M2 = 1.588
EVAL_SLOWDOWN_SOURCE = (
    "tasks/M2_delivery_r2.md: 4-concurrent 200-scene eval mean 151.313 s / solo 95.287 s = 1.588"
)
M2_SOLO_EVAL_S = 95.287
BUDGET_STEPS = 1_000_000
EVAL_EVERY_STEPS = 50_000
N_EVALS_1M = 1 + BUDGET_STEPS // EVAL_EVERY_STEPS


class StageInterrupted(Exception):
    def __init__(self, signum: int | None = None):
        super().__init__(f"stage interrupted by signal {signum}")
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
        raise StageInterrupted(InterruptState.signum)
R1_TIMING = REPO / "runs" / "M3" / "timing" / "sfg" / "timing.json"
STAGE_FREE_MIB = {
    "solo_sfg": 11.5 * 1024,
    "solo_rmpi": 11.5 * 1024,
    "sfg_rmpi": 22.0 * 1024,
    "sfg_sfg": 22.0 * 1024,
}
QUICK_FREE_MIB = {
    "solo_sfg": 4.0 * 1024,
    "solo_rmpi": 4.0 * 1024,
    "sfg_rmpi": 8.0 * 1024,
    "sfg_sfg": 8.0 * 1024,
}
STAGE_HOST_GB = {
    "solo_sfg": 60.0,
    "solo_rmpi": 60.0,
    "sfg_rmpi": 110.0,
    "sfg_sfg": 110.0,
}
SOLO_RMPI_ROUNDS = 6
PAIRED_TRAIN_ROUNDS = 2
COMPANION_SFG_MAX_ROUNDS = 4
MAIN_SFG_LR = 3.0e-6
MAIN_SFG_SEED = 100
DEFAULT_COMPANION_LR = 3.0e-5
DEFAULT_COMPANION_SEED = 100
STAGE2_RMPI_MAX_ROUNDS = {"formal": 80, "quick": 40}
MAIN_TAG = "main_3e-6"
METRICS_POLL_S = 1.0
PSS_POLL_S = 15.0
GPU_POLL_S = 5.0


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def apply_env() -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(GPU)
    env["MUJOCO_GL"] = "egl"
    env["MUJOCO_EGL_DEVICE_ID"] = str(GPU)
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


def gpu_free_mib() -> float:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(GPU),
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return float(out.strip().splitlines()[0])


def host_avail_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024.0 / 1024.0
    return 0.0


def _parse_mib(text: str) -> float | None:
    value = text.strip()
    if not value or value.upper() in {"N/A", "[N/A]"}:
        return None
    return float(value)


def gpus_memory_now() -> list[dict]:
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return []
    rows = []
    for line in raw.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            rows.append(
                {
                    "index": int(parts[0]),
                    "memory_total_mib": float(parts[1]),
                    "memory_free_mib": float(parts[2]),
                    "memory_used_mib": float(parts[3]),
                }
            )
        except ValueError:
            continue
    return rows


def gpu_snapshot() -> dict:
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(GPU),
            "--query-gpu=memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    used, total, util = [x.strip() for x in gpu.split(",")]
    apps_raw = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(GPU),
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    apps = []
    if apps_raw:
        for line in apps_raw.splitlines():
            if not line.strip() or "No running" in line:
                continue
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 2:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            apps.append({"pid": pid, "used_memory_mib": _parse_mib(parts[1])})
    meminfo = Path("/proc/meminfo").read_text()
    host = {}
    for line in meminfo.splitlines():
        if line.startswith("MemTotal:") or line.startswith("MemAvailable:"):
            key, value, *_ = line.split()
            host[key[:-1]] = int(value) / 1024.0
    host_used = host.get("MemTotal", 0.0) - host.get("MemAvailable", 0.0)
    return {
        "gpu_mem_used_mib": float(used),
        "gpu_mem_total_mib": float(total),
        "gpu_util": float(util),
        "compute_apps": apps,
        "host_mem_used_mib": host_used,
        "host_mem_total_mib": host.get("MemTotal", 0.0),
        "host_mem_avail_gb": host.get("MemAvailable", 0.0) / 1024.0,
    }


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


def started_by_script(pid: int, roots: set[int]) -> bool:
    seen: set[int] = set()
    current = int(pid)
    while current > 1 and current not in seen:
        if current in roots:
            return True
        seen.add(current)
        parent = parent_pid(current)
        if parent is None:
            return False
        current = parent
    return current in roots


def pid_pss_kb(pid: int) -> int:
    rollup = Path(f"/proc/{pid}/smaps_rollup")
    try:
        for line in rollup.read_text().splitlines():
            if line.startswith("Pss:"):
                return int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
        return 0
    return 0


def tree_pss_kb(root: int) -> int:
    return int(sum(pid_pss_kb(pid) for pid in process_tree(root)))


def pid_running(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
        return False
    rparen = stat.rfind(")")
    if rparen < 0:
        return Path(f"/proc/{int(pid)}").exists()
    rest = stat[rparen + 2 :].split()
    if not rest:
        return False
    return rest[0] not in {"Z", "X"}


def reap_direct_children(pids: list[int]) -> None:
    """Reap exited direct children so a zombie is not mistaken for a live process."""
    me = os.getpid()
    for pid in list(pids):
        if parent_pid(int(pid)) != me:
            continue
        try:
            os.waitpid(int(pid), os.WNOHANG)
        except (ChildProcessError, ProcessLookupError, OSError):
            pass


def stop_process_tree(root: int, timeout_s: float = STOP_TIMEOUT_S) -> None:
    """Stop only this script's process tree. Other users' processes are left alone."""
    pids = process_tree(root)
    seen = set(pids)

    def _signal(sig: int) -> None:
        for pid in list(pids):
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass

    def _refresh() -> None:
        for pid in list(pids):
            for child in child_pids(pid):
                if child not in seen:
                    seen.add(child)
                    pids.append(child)
        reap_direct_children(pids)

    _signal(signal.SIGTERM)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        _refresh()
        alive = [pid for pid in pids if pid_running(pid)]
        if not alive:
            reap_direct_children(pids)
            return
        time.sleep(0.2)
    _refresh()
    _signal(signal.SIGKILL)
    reap_direct_children(pids)


class Sampler:
    def __init__(self, path: Path, own_pids: set[int]):
        self.path = path
        self.own_pids = own_pids
        self.rows: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)

    def _run(self) -> None:
        while not self._stop.is_set():
            snap = gpu_snapshot()
            marked = []
            foreign = False
            for app in snap["compute_apps"]:
                mine = started_by_script(int(app["pid"]), self.own_pids)
                marked.append({**app, "started_by_this_script": mine})
                if not mine:
                    foreign = True
            row = {
                "time": utc_now(),
                "t": time.time(),
                **{k: snap[k] for k in snap if k != "compute_apps"},
                "compute_apps": marked,
                "foreign_compute": foreign,
            }
            self.rows.append(row)
            with self.path.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            self._stop.wait(GPU_POLL_S)


class PssSampler:
    def __init__(self, path: Path, jobs: list[dict]):
        self.path = path
        self.jobs = jobs
        self.peaks = {job["tag"]: 0 for job in jobs}
        self.rows: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)

    def _sample_once(self) -> None:
        row = {"time": utc_now(), "t": time.time(), "jobs": {}}
        for job in self.jobs:
            pid = int(job["pid"])
            pss_kb = tree_pss_kb(pid) if Path(f"/proc/{pid}").exists() else 0
            row["jobs"][job["tag"]] = {"pid": pid, "pss_kb": pss_kb, "pss_gb": pss_kb / 1024.0 / 1024.0}
            self.peaks[job["tag"]] = max(self.peaks[job["tag"]], pss_kb)
        self.rows.append(row)
        with self.path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(PSS_POLL_S)
        self._sample_once()


class MetricsWatcher:
    def __init__(self, run_dir: Path, out_path: Path, job_start: float):
        self.run_dir = Path(run_dir)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.out_path = Path(out_path)
        self.job_start = float(job_start)
        self.events: list[dict] = []
        self._seen = 0
        self._inode: int | None = None
        self._stale_ino: int | None = None
        if self.metrics_path.is_file():
            try:
                self._stale_ino = self.metrics_path.stat().st_ino
            except OSError:
                self._stale_ino = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        if self.out_path.exists():
            self.out_path.unlink()
        self._thread.start()

    def _reset_events(self) -> None:
        self.events = []
        self._seen = 0
        if self.out_path.exists():
            self.out_path.unlink()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)
        self.poll_once()

    def poll_once(self) -> None:
        if not self.metrics_path.is_file():
            if self.events or self._seen:
                self._reset_events()
            self._inode = None
            self._stale_ino = None
            return
        try:
            stat = self.metrics_path.stat()
            inode = int(stat.st_ino)
        except OSError:
            return
        if self._stale_ino is not None and inode == self._stale_ino:
            return
        if self._inode is not None and inode != self._inode:
            self._reset_events()
        self._inode = inode
        self._stale_ino = None
        try:
            text = self.metrics_path.read_text()
        except OSError:
            return
        lines = text.splitlines()
        if len(lines) < self._seen:
            self._reset_events()
        now = time.time()
        new_events = []
        index = self._seen
        while index < len(lines):
            line = lines[index].strip()
            if not line:
                index += 1
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            event = {"t": now, "time": utc_now(), "row": row}
            new_events.append(event)
            index += 1
        if not new_events:
            self._seen = index
            return
        self.events.extend(new_events)
        self._seen = index
        with self.out_path.open("a") as handle:
            for event in new_events:
                handle.write(json.dumps(event) + "\n")

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll_once()
            self._stop.wait(METRICS_POLL_S)


def write_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def lr_tag(lr: float) -> str:
    return f"{float(lr):.0e}".replace("e-0", "e-").replace("e+0", "e+")


def companion_tag(lr: float, seed: int) -> str:
    return f"companion_{lr_tag(lr)}_s{int(seed)}"


def _close_lr(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) <= 1e-12
    except (TypeError, ValueError):
        return False


def formal_configs(out_dir: Path, companion_lr: float = DEFAULT_COMPANION_LR) -> dict[str, Path]:
    base = yaml.safe_load((REPO / "configs" / "m3_square.yaml").read_text())
    paths = {}
    rmpi = dict(base)
    rmpi.pop("max_train_rounds", None)
    paths["rmpi"] = out_dir / "configs" / "rmpi.yaml"
    write_yaml(paths["rmpi"], rmpi)
    sfg6 = dict(base)
    sfg6.pop("max_train_rounds", None)
    sfg6["sfg_actor_lr"] = 3.0e-6
    paths["sfg_3e-6"] = out_dir / "configs" / "sfg_3e-6.yaml"
    write_yaml(paths["sfg_3e-6"], sfg6)
    companion = dict(base)
    companion.pop("max_train_rounds", None)
    companion["sfg_actor_lr"] = float(companion_lr)
    tag = f"companion_{lr_tag(companion_lr)}"
    paths["companion"] = out_dir / "configs" / f"{tag}.yaml"
    write_yaml(paths["companion"], companion)
    return paths


def quick_configs(out_dir: Path, companion_lr: float = DEFAULT_COMPANION_LR) -> dict[str, Path]:
    base = yaml.safe_load((REPO / "configs" / "m3_smoke.yaml").read_text())
    base["num_envs"] = 4
    base["n_episodes"] = 4
    base["warmup_rounds"] = 1
    base["eval_scenes"] = 4
    base["eval_every_steps"] = 0
    base.pop("max_train_rounds", None)
    base["critic_warmup_steps"] = 4
    base["critic_steps"] = 4
    base["sfg_updates_per_step"] = 0.02
    base["sfg_critic_batch"] = 32
    base["sfg_actor_batch"] = 16
    paths = {}
    rmpi = dict(base)
    paths["rmpi"] = out_dir / "configs" / "rmpi.yaml"
    write_yaml(paths["rmpi"], rmpi)
    sfg6 = dict(base)
    sfg6["sfg_actor_lr"] = 3.0e-6
    paths["sfg_3e-6"] = out_dir / "configs" / "sfg_3e-6.yaml"
    write_yaml(paths["sfg_3e-6"], sfg6)
    companion = dict(base)
    companion["sfg_actor_lr"] = float(companion_lr)
    tag = f"companion_{lr_tag(companion_lr)}"
    paths["companion"] = out_dir / "configs" / f"{tag}.yaml"
    write_yaml(paths["companion"], companion)
    return paths


def train_cmd(config: Path, method: str, out: Path, seed: int, max_rounds: int) -> list[str]:
    return [
        PYTHON,
        "-B",
        "-m",
        "rmpi_square.train",
        "--config",
        str(config),
        "--method",
        method,
        "--seed",
        str(seed),
        "--out",
        str(out),
        "--max-rounds",
        str(int(max_rounds)),
        "--no-eval",
    ]


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def round_seconds(row: dict) -> float:
    keys = ("sim_s", "infer_s", "train_s", "direction_s", "update_s", "cache_s")
    return float(sum(float(row.get(k) or 0.0) for k in keys))


def train_rounds(run_dir: Path) -> list[dict]:
    return [row for row in read_jsonl(run_dir / "metrics.jsonl") if row.get("phase") == "train"]


def load_timing_events(path: Path) -> list[dict]:
    return read_jsonl(path)


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    items = sorted((float(start), float(end)) for start, end in intervals if float(end) > float(start))
    if not items:
        return []
    merged = [[items[0][0], items[0][1]]]
    for start, end in items[1:]:
        if start <= merged[-1][1] + 1e-9:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def fully_covered(start: float, end: float, intervals: list[tuple[float, float]]) -> bool:
    if end <= start:
        return False
    pos = float(start)
    for left, right in merge_intervals(intervals):
        if right < pos:
            continue
        if left > pos + 1e-9:
            return False
        pos = max(pos, right)
        if pos >= end - 1e-9:
            return True
    return pos >= end - 1e-9


def overlap_ratio(start: float, end: float, intervals: list[tuple[float, float]]) -> float:
    duration = float(end) - float(start)
    if duration <= 0:
        return 0.0
    covered = 0.0
    for left, right in merge_intervals(intervals):
        lo = max(float(start), left)
        hi = min(float(end), right)
        if hi > lo:
            covered += hi - lo
    return float(covered / duration)


def still_in_train_round(events: list[dict], method: str | None, max_rounds) -> bool:
    if not events:
        return False
    n_train = sum(1 for event in events if (event.get("row") or {}).get("phase") == "train")
    if max_rounds is not None:
        try:
            if n_train >= int(max_rounds):
                return False
        except (TypeError, ValueError):
            pass
    row = events[-1].get("row") or {}
    phase = row.get("phase")
    if phase == "train":
        return True
    if phase == "sfg_warmup_critic":
        return True
    if phase == "warmup" and method == "rmpi":
        return True
    return False


def reconstruct_intervals(
    events: list[dict],
    job_start: float,
    *,
    stop_t: float | None = None,
    stopped_by_script: bool = False,
    method: str | None = None,
    max_rounds=None,
) -> dict:
    train = []
    busy = []
    warmup_critic = None
    prev_t = float(job_start)
    for event in events:
        row = event.get("row") or {}
        now = float(event["t"])
        phase = row.get("phase")
        if phase == "sfg_warmup_critic":
            item = {"kind": "critic", "start_t": prev_t, "end_t": now, "row": row}
            busy.append(item)
            warmup_critic = item
        elif phase == "train":
            item = {
                "kind": "train",
                "round": row.get("round"),
                "start_t": prev_t,
                "end_t": now,
                "wall_s": now - prev_t,
                "row": row,
            }
            train.append(item)
            busy.append(item)
        prev_t = now
    incomplete = None
    if (
        stopped_by_script
        and stop_t is not None
        and events
        and still_in_train_round(events, method, max_rounds)
        and float(stop_t) > float(events[-1]["t"])
    ):
        incomplete = {
            "kind": "incomplete_train",
            "start_t": float(events[-1]["t"]),
            "end_t": float(stop_t),
            "incomplete": True,
        }
        busy.append(incomplete)
    return {
        "train": train,
        "busy": busy,
        "warmup_critic": warmup_critic,
        "incomplete_train": incomplete,
    }


def per_step(total, steps) -> float | None:
    try:
        denom = float(steps)
        if denom <= 0:
            return None
        return float(total) / denom
    except (TypeError, ValueError):
        return None


def load_r1_baseline() -> dict:
    if not R1_TIMING.is_file():
        return {}
    rows = json.loads(R1_TIMING.read_text())
    warm = next((row for row in rows if row.get("phase") == "warmup_critic"), None)
    train = next((row for row in rows if row.get("phase") == "train"), None)
    payload = {
        "source": str(R1_TIMING),
        "note": "r1 single-job timing was measured with no other load on the machine.",
    }
    if warm:
        payload["warmup_critic_per_step_s"] = float(warm.get("per_update_s") or 0.0) or per_step(
            warm.get("critic_s"), warm.get("q_steps")
        )
    if train:
        payload["train_critic_per_step_s"] = float(train.get("critic_per_update_s") or 0.0) or per_step(
            train.get("critic_s"), train.get("q_steps")
        )
        payload["train_actor_per_step_s"] = float(train.get("actor_per_update_s") or 0.0) or per_step(
            train.get("actor_s"), train.get("actor_steps")
        )
    return payload


def expected_jobs(stage_name: str) -> int:
    return 1 if stage_name in {"solo_sfg", "solo_rmpi"} else 2


def stage_done(
    stage_dir: Path,
    stage_name: str,
    *,
    companion_lr: float | None = None,
    companion_seed: int | None = None,
) -> bool:
    status = stage_dir / "status.json"
    if not status.is_file():
        return False
    payload = json.loads(status.read_text())
    if payload.get("protocol") != PROTOCOL or payload.get("status") != "ok":
        return False
    if stage_name == "sfg_sfg":
        if companion_lr is not None and not _close_lr(payload.get("companion_lr"), companion_lr):
            return False
        if companion_seed is not None and int(payload.get("companion_seed", -1)) != int(companion_seed):
            return False
    jobs = payload.get("jobs") or []
    if len(jobs) != expected_jobs(stage_name):
        return False
    for job in jobs:
        out = Path(job["out"])
        times = Path(job.get("metrics_times") or (stage_dir / f"{job['tag']}_metrics_times.jsonl"))
        if not (out / "metrics.jsonl").is_file() or not times.is_file():
            return False
        if len(read_jsonl(times)) != len(read_jsonl(out / "metrics.jsonl")):
            return False
        if job.get("stopped_by_script"):
            continue
        if int(job.get("exit_code", 1)) != 0:
            return False
        if not (out / "summary.json").is_file():
            return False
        n_train = len(train_rounds(out))
        if stage_name == "solo_rmpi" and n_train < SOLO_RMPI_ROUNDS:
            return False
        if job.get("method") == "sfg" and n_train < PAIRED_TRAIN_ROUNDS:
            if stage_name == "sfg_sfg" and str(job.get("tag") or "").startswith("companion_"):
                continue
            return False
    return True


def launch_job(cmd: list[str], log_path: Path, env: dict) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("w")
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO),
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    proc._log_handle = handle  # type: ignore[attr-defined]
    return proc


def finish_job(proc: subprocess.Popen) -> int:
    try:
        code = proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        reap_direct_children([proc.pid])
        code = proc.poll()
        if code is None:
            try:
                code = proc.wait(timeout=5)
            except (subprocess.TimeoutExpired, ChildProcessError):
                code = 1
    except ChildProcessError:
        reap_direct_children([proc.pid])
        code = proc.returncode if proc.returncode is not None else 0
    handle = getattr(proc, "_log_handle", None)
    if handle is not None:
        handle.close()
        proc._log_handle = None  # type: ignore[attr-defined]
    return int(code if code is not None else 1)


def proc_exit_code(proc: subprocess.Popen) -> int | None:
    code = proc.poll()
    if code is not None:
        return int(code)
    if pid_running(proc.pid):
        return None
    try:
        code = proc.wait(timeout=1)
    except (subprocess.TimeoutExpired, ChildProcessError):
        reap_direct_children([proc.pid])
        code = proc.poll()
    return None if code is None else int(code)


def record_companion_exit(proc: subprocess.Popen, job: dict) -> bool:
    """Record the first observed companion exit time. Later calls keep that time."""
    if job.get("companion_exit_t") is not None:
        return True
    code = proc_exit_code(proc)
    if code is None:
        return False
    now = time.time()
    job["companion_exit_t"] = now
    job["end_t"] = now
    job["exit_code"] = int(code)
    job["stopped_by_script"] = False
    job["companion_exited_early"] = True
    close_job_log(proc)
    return True


def wait_for_job(proc: subprocess.Popen) -> int:
    while True:
        code = proc_exit_code(proc)
        if code is not None:
            close_job_log(proc)
            return int(code)
        check_interrupt()
        time.sleep(0.2)


def wait_for_main_watching_companions(
    wait_proc: subprocess.Popen,
    wait_job: dict,
    companions: list[tuple[subprocess.Popen, dict]],
) -> int:
    """Wait for the main job and stamp companion exits as soon as they are seen."""
    while True:
        for proc, job in companions:
            record_companion_exit(proc, job)
        code = proc_exit_code(wait_proc)
        if code is not None:
            wait_job["end_t"] = time.time()
            wait_job["exit_code"] = int(code)
            wait_job["stopped_by_script"] = False
            close_job_log(wait_proc)
            for proc, job in companions:
                record_companion_exit(proc, job)
            return int(code)
        check_interrupt()
        time.sleep(0.2)


def close_job_log(proc: subprocess.Popen) -> None:
    handle = getattr(proc, "_log_handle", None)
    if handle is not None:
        handle.close()
        proc._log_handle = None  # type: ignore[attr-defined]


def skip_payload(stage: dict, reason: str, extra: dict) -> dict:
    payload = {
        "protocol": PROTOCOL,
        "name": stage["name"],
        "status": reason,
        "start": utc_now(),
        "end": utc_now(),
        "jobs": [],
        **extra,
    }
    return payload


def run_stage(stage: dict, out_dir: Path, env: dict, seed: int, quick: bool) -> dict:
    stage_dir = out_dir / stage["name"]
    stage_dir.mkdir(parents=True, exist_ok=True)
    status_path = stage_dir / "status.json"
    if stage_done(
        stage_dir,
        stage["name"],
        companion_lr=stage.get("companion_lr"),
        companion_seed=stage.get("companion_seed"),
    ):
        payload = json.loads(status_path.read_text())
        payload["skipped_completed"] = True
        return payload

    host_need = STAGE_HOST_GB[stage["name"]]
    host_free = host_avail_gb()
    if host_free < host_need:
        payload = skip_payload(
            stage,
            "skipped_host_memory",
            {"host_avail_gb": host_free, "required_host_gb": host_need},
        )
        status_path.write_text(json.dumps(payload, indent=2))
        return payload

    need = (QUICK_FREE_MIB if quick else STAGE_FREE_MIB)[stage["name"]]
    free = gpu_free_mib()
    if free < need:
        payload = skip_payload(
            stage,
            "skipped_memory",
            {"free_mib": free, "required_mib": need, "host_avail_gb": host_free},
        )
        status_path.write_text(json.dumps(payload, indent=2))
        return payload

    sample_path = stage_dir / "samples.jsonl"
    pss_path = stage_dir / "pss.jsonl"
    for path in (sample_path, pss_path):
        if path.exists():
            path.unlink()

    jobs = []
    procs = []
    watchers = []
    own_pids: set[int] = {os.getpid()}
    start_t = time.time()
    start = utc_now()
    mode = "quick" if quick else "formal"
    for spec in stage["jobs"]:
        job_out = stage_dir / spec["tag"]
        log_path = stage_dir / f"{spec['tag']}.log"
        times_path = stage_dir / f"{spec['tag']}_metrics_times.jsonl"
        job_seed = int(spec.get("seed", seed))
        cmd = train_cmd(spec["config"], spec["method"], job_out, job_seed, spec["max_rounds"])
        proc = launch_job(cmd, log_path, env)
        launched = time.time()
        procs.append(proc)
        own_pids.add(proc.pid)
        job = {
            "tag": spec["tag"],
            "method": spec["method"],
            "lr": spec.get("lr"),
            "seed": job_seed,
            "role": spec.get("role"),
            "pid": proc.pid,
            "out": str(job_out),
            "log": str(log_path),
            "metrics_times": str(times_path),
            "start_t": launched,
            "max_rounds": spec["max_rounds"],
            "stop_when": spec.get("stop_when"),
        }
        jobs.append(job)
        watcher = MetricsWatcher(job_out, times_path, launched)
        watcher.start()
        watchers.append(watcher)

    sampler = Sampler(sample_path, own_pids)
    pss = PssSampler(pss_path, jobs)
    sampler.start()
    pss.start()

    stop_target = next((job for job in jobs if job.get("stop_when")), None)
    wait_job = None
    if stop_target is not None:
        wait_job = next(job for job in jobs if job["tag"] == stop_target["stop_when"])

    codes = []
    interrupted = False
    try:
        if wait_job is None:
            for proc, job in zip(procs, jobs):
                code = wait_for_job(proc)
                job["end_t"] = time.time()
                job["exit_code"] = code
                job["stopped_by_script"] = False
                codes.append(code)
        else:
            wait_proc = procs[jobs.index(wait_job)]
            companions = [(proc, job) for proc, job in zip(procs, jobs) if job is not wait_job]
            wait_for_main_watching_companions(wait_proc, wait_job, companions)
            for proc, job in companions:
                if record_companion_exit(proc, job):
                    if job.get("exit_code") is None:
                        job["exit_code"] = finish_job(proc)
                    continue
                job["stop_t"] = time.time()
                stop_process_tree(proc.pid)
                job["stopped_by_script"] = True
                code = finish_job(proc)
                job["end_t"] = time.time()
                job["exit_code"] = code
            codes = [int(job.get("exit_code", 1)) for job in jobs]
    except StageInterrupted:
        begin_cleanup()
        interrupted = True
        for proc, job in zip(procs, jobs):
            if proc.poll() is None:
                job["stop_t"] = time.time()
                stop_process_tree(proc.pid)
                job["stopped_by_script"] = True
            else:
                job["stopped_by_script"] = False
            code = finish_job(proc) if proc.poll() is not None else proc.wait()
            close_job_log(proc)
            job["end_t"] = time.time()
            job["exit_code"] = int(code if code is not None else 1)
        codes = [int(job.get("exit_code", 1)) for job in jobs]

    for watcher in watchers:
        watcher.stop()
    sampler.stop()
    pss.stop()
    end_t = time.time()

    ok = True
    if interrupted:
        ok = False
    for job in jobs:
        if job.get("stopped_by_script"):
            if not Path(job["out"], "metrics.jsonl").is_file():
                ok = False
            continue
        if int(job.get("exit_code", 1)) != 0:
            ok = False
    payload = {
        "protocol": PROTOCOL,
        "name": stage["name"],
        "status": "interrupted" if interrupted else ("ok" if ok else "failed"),
        "start": start,
        "end": utc_now(),
        "start_t": start_t,
        "end_t": end_t,
        "jobs": jobs,
        "exit_codes": codes,
        "free_mib_at_start": free,
        "required_mib": need,
        "host_avail_gb_at_start": host_free,
        "required_host_gb": host_need,
        "pss_peak_kb": pss.peaks,
        "mode": mode,
    }
    if stage["name"] == "sfg_sfg":
        payload["companion_lr"] = stage.get("companion_lr")
        payload["companion_seed"] = stage.get("companion_seed")
        payload["main_lr"] = MAIN_SFG_LR
        payload["main_seed"] = MAIN_SFG_SEED
    status_path.write_text(json.dumps(payload, indent=2))
    return payload


def peak_from_samples(rows: list[dict]) -> dict:
    if not rows:
        return {"gpu_mem_peak_mib": None, "host_mem_peak_mib": None, "foreign_compute": False}
    return {
        "gpu_mem_peak_mib": max(float(r["gpu_mem_used_mib"]) for r in rows),
        "host_mem_peak_mib": max(float(r["host_mem_used_mib"]) for r in rows),
        "foreign_compute": any(bool(r.get("foreign_compute")) for r in rows),
    }


def sfg_round_report(row: dict) -> dict:
    paths = row.get("commit_paths") or []
    dist: dict[str, int] = {}
    for item in paths:
        dist[str(item)] = dist.get(str(item), 0) + 1
    return {
        "round": row.get("round"),
        "q_loss": row.get("q_loss"),
        "abs_q_mean": row.get("abs_q_mean"),
        "commit_d_mean": row.get("commit_d_mean"),
        "commit_paths": dist,
        "round_s": round_seconds(row),
        "critic_s": row.get("critic_s"),
        "actor_s": row.get("actor_s"),
        "q_steps": row.get("q_steps"),
        "actor_steps": row.get("actor_steps"),
        "critic_per_step_s": per_step(row.get("critic_s"), row.get("q_steps")),
        "actor_per_step_s": per_step(row.get("actor_s"), row.get("actor_steps")),
    }


def mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def ratio(num, den) -> float | None:
    if num is None or den is None:
        return None
    if float(den) == 0.0:
        return None
    return float(num) / float(den)


def job_timing(stage_dir: Path, job: dict) -> dict:
    events = load_timing_events(Path(job.get("metrics_times") or (stage_dir / f"{job['tag']}_metrics_times.jsonl")))
    stop_t = job.get("stop_t")
    if stop_t is None and job.get("stopped_by_script"):
        stop_t = job.get("end_t")
    return reconstruct_intervals(
        events,
        float(job.get("start_t") or 0.0),
        stop_t=None if stop_t is None else float(stop_t),
        stopped_by_script=bool(job.get("stopped_by_script")),
        method=job.get("method"),
        max_rounds=job.get("max_rounds"),
    )


def collect_times(row: dict) -> dict:
    return {
        "sim_s": None if row.get("sim_s") is None else float(row.get("sim_s") or 0.0),
        "infer_s": None if row.get("infer_s") is None else float(row.get("infer_s") or 0.0),
        "cache_s": None if row.get("cache_s") is None else float(row.get("cache_s") or 0.0),
    }


def mean_collect(rows: list[dict]) -> dict:
    out = {}
    for key in ("sim_s", "infer_s", "cache_s"):
        vals = [float(row[key]) for row in rows if row.get(key) is not None]
        out[key] = mean_or_none(vals)
    collect_vals = []
    for row in rows:
        if row.get("sim_s") is None and row.get("infer_s") is None and row.get("cache_s") is None:
            continue
        collect_vals.append(float(row.get("sim_s") or 0.0) + float(row.get("infer_s") or 0.0) + float(row.get("cache_s") or 0.0))
    out["collect_s"] = mean_or_none(collect_vals)
    return out


def companion_exit_report(job: dict) -> dict | None:
    if job.get("stopped_by_script"):
        return None
    code = job.get("exit_code")
    if code is None or int(code) == 0:
        return None
    reason = f"exit_code={code}"
    failure_path = Path(job.get("out") or "") / "failure.json"
    if failure_path.is_file():
        try:
            payload = json.loads(failure_path.read_text())
            if isinstance(payload, dict) and payload.get("reason"):
                reason = str(payload.get("reason"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            reason = "unreadable failure.json"
    return {
        "reason": reason,
        "exit_code": int(code),
        "exit_t": job.get("companion_exit_t", job.get("end_t")),
        "log": job.get("log"),
    }


def _metrics_rows(job: dict) -> list[dict]:
    return read_jsonl(Path(job.get("out") or "") / "metrics.jsonl")


def estimate_1m_seconds(
    *,
    method: str,
    solo_job: dict | None,
    collect_slowdown: float | None,
    critic_slowdown: float | None,
    actor_slowdown: float | None,
    warmup_critic_slowdown: float | None,
    round_slowdown: float | None,
) -> dict:
    formula = (
        "T_1M = T_warmup_collect_solo * s_collect"
        " + T_warmup_critic_solo * s_warmup_critic"
        " + N_train * (T_collect_round_solo * s_collect"
        " + T_critic_or_train_solo * s_critic"
        " + T_actor_or_update_solo * s_actor"
        " + T_other_round_solo)"
        f" + {N_EVALS_1M} * {M2_SOLO_EVAL_S} * {EVAL_SLOWDOWN_M2}"
    )
    payload = {
        "formula": formula,
        "eval_slowdown": EVAL_SLOWDOWN_M2,
        "eval_slowdown_source": EVAL_SLOWDOWN_SOURCE,
        "n_evals": N_EVALS_1M,
        "solo_eval_s": M2_SOLO_EVAL_S,
        "seconds": None,
    }
    if solo_job is None:
        payload["note"] = "solo baseline missing"
        return payload
    rows = _metrics_rows(solo_job)
    if not rows:
        payload["note"] = "solo metrics missing"
        return payload
    warmup_rows = [row for row in rows if row.get("phase") == "warmup"]
    train_rows = [row for row in rows if row.get("phase") == "train"]
    warm_critic = next((row for row in rows if row.get("phase") == "sfg_warmup_critic"), None)
    if method == "rmpi" and train_rows:
        train_rows = train_rows[1:]
    if not train_rows:
        payload["note"] = "solo train rounds missing"
        return payload
    warmup_collect = 0.0
    for row in warmup_rows:
        warmup_collect += float(row.get("sim_s") or 0.0) + float(row.get("infer_s") or 0.0) + float(row.get("cache_s") or 0.0)
    warmup_steps = float(warmup_rows[-1].get("env_steps") or 0.0) if warmup_rows else 0.0
    round_steps = []
    prev_steps = warmup_steps
    for row in [r for r in rows if r.get("phase") == "train"]:
        now_steps = float(row.get("env_steps") or 0.0)
        if now_steps > prev_steps:
            round_steps.append(now_steps - prev_steps)
        prev_steps = now_steps
    if method == "rmpi" and len(round_steps) > 1:
        round_steps = round_steps[1:]
    mean_round_steps = mean_or_none(round_steps) or 0.0
    remain = max(BUDGET_STEPS - warmup_steps, 0.0)
    n_train = int(remain / mean_round_steps) + (1 if mean_round_steps and remain % mean_round_steps else 0) if mean_round_steps else 0
    collect_round = mean_or_none(
        [
            float(row.get("sim_s") or 0.0) + float(row.get("infer_s") or 0.0) + float(row.get("cache_s") or 0.0)
            for row in train_rows
        ]
    ) or 0.0
    if method == "sfg":
        critic_round = mean_or_none([float(row.get("critic_s") or 0.0) for row in train_rows]) or 0.0
        actor_round = mean_or_none([float(row.get("actor_s") or 0.0) for row in train_rows]) or 0.0
        other_round = mean_or_none([float(row.get("proj_s") or 0.0) for row in train_rows]) or 0.0
        warm_critic_s = float((warm_critic or {}).get("critic_s") or (warm_critic or {}).get("train_s") or 0.0)
    else:
        critic_round = mean_or_none([float(row.get("train_s") or 0.0) for row in train_rows]) or 0.0
        actor_round = mean_or_none(
            [float(row.get("direction_s") or 0.0) + float(row.get("update_s") or 0.0) for row in train_rows]
        ) or 0.0
        other_round = 0.0
        warm_critic_s = 0.0
    s_collect = 1.0 if collect_slowdown is None else float(collect_slowdown)
    s_critic = 1.0 if critic_slowdown is None else float(critic_slowdown)
    s_actor = 1.0 if actor_slowdown is None else float(actor_slowdown)
    s_warm = 1.0 if warmup_critic_slowdown is None else float(warmup_critic_slowdown)
    seconds = (
        warmup_collect * s_collect
        + warm_critic_s * s_warm
        + n_train * (collect_round * s_collect + critic_round * s_critic + actor_round * s_actor + other_round)
        + N_EVALS_1M * M2_SOLO_EVAL_S * EVAL_SLOWDOWN_M2
    )
    payload.update(
        {
            "seconds": seconds,
            "n_train": n_train,
            "warmup_steps": warmup_steps,
            "mean_round_steps": mean_round_steps,
            "warmup_collect_s": warmup_collect,
            "warmup_critic_s": warm_critic_s,
            "collect_round_s": collect_round,
            "critic_round_s": critic_round,
            "actor_round_s": actor_round,
            "other_round_s": other_round,
            "s_collect": s_collect,
            "s_critic": s_critic,
            "s_actor": s_actor,
            "s_warmup_critic": s_warm,
            "round_slowdown": round_slowdown,
        }
    )
    return payload


def select_overlap_rounds(
    job_timing_info: dict,
    other_timing: dict | None,
    *,
    exclude_first_train: bool = False,
) -> tuple[list[dict], list[dict]]:
    used = []
    excluded = []
    busy = []
    if other_timing is not None:
        busy = [(item["start_t"], item["end_t"]) for item in other_timing.get("busy") or []]
    for index, item in enumerate(job_timing_info.get("train") or []):
        record = {
            "round": item.get("round"),
            "start_t": item["start_t"],
            "end_t": item["end_t"],
            "wall_s": item["wall_s"],
            "metrics_s": round_seconds(item["row"]),
            **collect_times(item["row"]),
            "critic_s": item["row"].get("critic_s"),
            "actor_s": item["row"].get("actor_s"),
            "train_s": item["row"].get("train_s"),
            "q_steps": item["row"].get("q_steps"),
            "actor_steps": item["row"].get("actor_steps"),
        }
        if exclude_first_train and index == 0:
            record["reason"] = FIRST_TRAIN_EXCLUDE_REASON
            excluded.append(record)
            continue
        if other_timing is None or fully_covered(item["start_t"], item["end_t"], busy):
            used.append(record)
        else:
            record["reason"] = "round was not entirely inside the other job's critic or train period"
            excluded.append(record)
    return used, excluded


def _used_source_rows(timing: dict, used: list[dict]) -> list[dict]:
    rows = []
    for rec in used:
        src = next((entry for entry in timing.get("train") or [] if entry.get("round") == rec.get("round")), None)
        if src is not None:
            rows.append(src["row"])
    return rows


def _solo_sfg_baseline(out_dir: Path, stages: list[dict]) -> dict:
    solo = next((s for s in stages if s["name"] == "solo_sfg"), None)
    payload = {"job": None, "round_mean_s": None, "collect": {}, "critic_per_step_s": None, "actor_per_step_s": None, "warmup_critic_per_step_s": None}
    if not solo or solo.get("status") != "ok" or not solo.get("jobs"):
        return payload
    job = solo["jobs"][0]
    timing = job_timing(out_dir / "solo_sfg", job)
    used, _excluded = select_overlap_rounds(timing, None)
    rows = _used_source_rows(timing, used)
    warm = timing.get("warmup_critic")
    payload.update(
        {
            "job": job,
            "round_mean_s": mean_or_none([item["wall_s"] for item in used]),
            "collect": mean_collect(used),
            "critic_per_step_s": mean_or_none(
                [per_step(row.get("critic_s"), row.get("q_steps")) for row in rows if per_step(row.get("critic_s"), row.get("q_steps")) is not None]
            ),
            "actor_per_step_s": mean_or_none(
                [per_step(row.get("actor_s"), row.get("actor_steps")) for row in rows if per_step(row.get("actor_s"), row.get("actor_steps")) is not None]
            ),
            "warmup_critic_per_step_s": None
            if warm is None
            else per_step(warm["row"].get("critic_s"), warm["row"].get("q_steps")),
        }
    )
    return payload


def build_report(out_dir: Path, stages: list[dict], quick: bool) -> dict:
    r1 = load_r1_baseline()
    solo = next((s for s in stages if s["name"] == "solo_rmpi"), None)
    solo_used = []
    solo_rmpi_job = None
    if solo and solo.get("status") == "ok" and solo.get("jobs"):
        solo_rmpi_job = solo["jobs"][0]
        timing = job_timing(out_dir / "solo_rmpi", solo_rmpi_job)
        solo_used, _solo_excluded = select_overlap_rounds(timing, None, exclude_first_train=True)
    solo_mean = mean_or_none([item["wall_s"] for item in solo_used])
    solo_rmpi_collect = mean_collect(solo_used)
    solo_sfg = _solo_sfg_baseline(out_dir, stages)
    gpu_now = gpus_memory_now()
    report_stages = []
    estimates = {}
    for stage in stages:
        stage_dir = out_dir / stage["name"]
        sample_rows = read_jsonl(stage_dir / "samples.jsonl")
        peaks = peak_from_samples(sample_rows)
        pss_peaks = stage.get("pss_peak_kb") or {}
        item = {
            "name": stage["name"],
            "status": stage.get("status"),
            "skipped_completed": bool(stage.get("skipped_completed")),
            "foreign_load": peaks["foreign_compute"],
            "gpu_mem_peak_mib": peaks["gpu_mem_peak_mib"],
            "host_mem_peak_mib": peaks["host_mem_peak_mib"],
            "host_avail_gb_at_start": stage.get("host_avail_gb_at_start"),
            "required_host_gb": stage.get("required_host_gb") or STAGE_HOST_GB.get(stage["name"]),
            "companion_lr": stage.get("companion_lr"),
            "companion_seed": stage.get("companion_seed"),
            "jobs": [],
        }
        timings = {}
        for job in stage.get("jobs") or []:
            timings[job["tag"]] = job_timing(stage_dir, job)
        for job in stage.get("jobs") or []:
            others = [other for other in stage.get("jobs") or [] if other["tag"] != job["tag"]]
            other_timing = timings[others[0]["tag"]] if others else None
            is_companion = str(job.get("role") or "") == "companion" or str(job.get("tag") or "").startswith("companion_")
            used, excluded = select_overlap_rounds(
                timings[job["tag"]],
                other_timing,
                exclude_first_train=(job["method"] == "rmpi"),
            )
            used_walls = [row["wall_s"] for row in used]
            mean_s = mean_or_none(used_walls)
            collect = mean_collect(used)
            job_item = {
                "tag": job["tag"],
                "method": job["method"],
                "lr": job.get("lr"),
                "seed": job.get("seed"),
                "role": job.get("role"),
                "exit_code": job.get("exit_code"),
                "stopped_by_script": bool(job.get("stopped_by_script")),
                "stop_t": job.get("stop_t"),
                "wall_s": None
                if job.get("end_t") is None
                else float(job["end_t"]) - float(job["start_t"]),
                "pss_peak_kb": pss_peaks.get(job["tag"]),
                "pss_peak_gb": None
                if pss_peaks.get(job["tag"]) is None
                else float(pss_peaks[job["tag"]]) / 1024.0 / 1024.0,
                "used_rounds": used,
                "excluded_rounds": excluded,
                "incomplete_train": timings[job["tag"]].get("incomplete_train"),
                "train_round_mean_s": mean_s,
                "collect_mean": collect,
            }
            if is_companion:
                companion_rows = [sfg_round_report(entry["row"]) for entry in timings[job["tag"]].get("train") or []]
                job_item["sfg_rounds"] = [
                    {
                        "round": row["round"],
                        "q_loss": row["q_loss"],
                        "abs_q_mean": row["abs_q_mean"],
                        "commit_d_mean": row["commit_d_mean"],
                        "commit_paths": row["commit_paths"],
                    }
                    for row in companion_rows
                ]
                exit_info = companion_exit_report(job)
                if exit_info is not None:
                    job_item["companion_exit"] = exit_info
                item["jobs"].append(job_item)
                continue
            if job["method"] == "rmpi":
                job_item["slowdown_vs_solo_rmpi"] = ratio(mean_s, solo_mean)
                job_item["collect_slowdown_vs_solo_rmpi"] = {
                    key: ratio(collect.get(key), solo_rmpi_collect.get(key)) for key in ("sim_s", "infer_s", "cache_s", "collect_s")
                }
            if job["method"] == "sfg":
                used_rows = [sfg_round_report(row) for row in _used_source_rows(timings[job["tag"]], used)]
                job_item["sfg_rounds"] = used_rows
                warm = timings[job["tag"]].get("warmup_critic")
                warm_ratio = None
                warm_overlap = False
                busy = []
                if other_timing is not None:
                    busy = [(entry["start_t"], entry["end_t"]) for entry in other_timing.get("busy") or []]
                if warm is not None and other_timing is not None:
                    warm_ratio = overlap_ratio(warm["start_t"], warm["end_t"], busy)
                    warm_overlap = warm_ratio + 1e-12 >= WARMUP_CRITIC_OVERLAP_MIN
                elif warm is not None and other_timing is None:
                    warm_ratio = 1.0
                    warm_overlap = True
                warm_per = None if warm is None else per_step(warm["row"].get("critic_s"), warm["row"].get("q_steps"))
                critic_vals = [row["critic_per_step_s"] for row in used_rows if row.get("critic_per_step_s") is not None]
                actor_vals = [row["actor_per_step_s"] for row in used_rows if row.get("actor_per_step_s") is not None]
                critic_mean = mean_or_none(critic_vals)
                actor_mean = mean_or_none(actor_vals)
                job_item["sfg_warmup_critic_overlap"] = warm_overlap
                job_item["sfg_warmup_critic_overlap_ratio"] = warm_ratio
                job_item["sfg_warmup_critic_per_step_s"] = warm_per if warm_overlap else None
                job_item["sfg_train_critic_per_step_s"] = critic_mean
                job_item["sfg_train_actor_per_step_s"] = actor_mean
                job_item["slowdown_vs_solo_sfg"] = {
                    "round_wall": ratio(mean_s, solo_sfg.get("round_mean_s")),
                    "warmup_critic_per_step": ratio(
                        job_item["sfg_warmup_critic_per_step_s"], solo_sfg.get("warmup_critic_per_step_s")
                    ),
                    "train_critic_per_step": ratio(critic_mean, solo_sfg.get("critic_per_step_s")),
                    "train_actor_per_step": ratio(actor_mean, solo_sfg.get("actor_per_step_s")),
                    "sim_s": ratio(collect.get("sim_s"), (solo_sfg.get("collect") or {}).get("sim_s")),
                    "infer_s": ratio(collect.get("infer_s"), (solo_sfg.get("collect") or {}).get("infer_s")),
                    "cache_s": ratio(collect.get("cache_s"), (solo_sfg.get("collect") or {}).get("cache_s")),
                    "collect_s": ratio(collect.get("collect_s"), (solo_sfg.get("collect") or {}).get("collect_s")),
                }
                job_item["slowdown_vs_r1_reference"] = {
                    "warmup_critic_per_step": ratio(
                        job_item["sfg_warmup_critic_per_step_s"], r1.get("warmup_critic_per_step_s")
                    ),
                    "train_critic_per_step": ratio(critic_mean, r1.get("train_critic_per_step_s")),
                    "train_actor_per_step": ratio(actor_mean, r1.get("train_actor_per_step_s")),
                    "note": "r1 numbers are reference only; slowdown uses solo_sfg from this run.",
                }
                if stage["name"] in {"sfg_rmpi", "sfg_sfg"} and job.get("tag") in {MAIN_TAG, "sfg_3e-6"}:
                    slow = job_item["slowdown_vs_solo_sfg"]
                    estimates[f"{stage['name']}_sfg"] = estimate_1m_seconds(
                        method="sfg",
                        solo_job=solo_sfg.get("job"),
                        collect_slowdown=slow.get("collect_s"),
                        critic_slowdown=slow.get("train_critic_per_step"),
                        actor_slowdown=slow.get("train_actor_per_step"),
                        warmup_critic_slowdown=slow.get("warmup_critic_per_step"),
                        round_slowdown=slow.get("round_wall"),
                    )
            if job["method"] == "rmpi" and stage["name"] == "sfg_rmpi":
                estimates["sfg_rmpi_rmpi"] = estimate_1m_seconds(
                    method="rmpi",
                    solo_job=solo_rmpi_job,
                    collect_slowdown=(job_item.get("collect_slowdown_vs_solo_rmpi") or {}).get("collect_s"),
                    critic_slowdown=job_item.get("slowdown_vs_solo_rmpi"),
                    actor_slowdown=job_item.get("slowdown_vs_solo_rmpi"),
                    warmup_critic_slowdown=None,
                    round_slowdown=job_item.get("slowdown_vs_solo_rmpi"),
                )
            item["jobs"].append(job_item)
        report_stages.append(item)
    sfg_sfg_stage = next((s for s in report_stages if s["name"] == "sfg_sfg"), None)
    payload = {
        "protocol": PROTOCOL,
        "quick": quick,
        "gpu": GPU,
        "overlap_rule": (
            "metrics.jsonl has no absolute timestamps, so this script polls new lines every "
            f"{METRICS_POLL_S:.0f}s and records arrival time. A train round starts at the previous "
            "metrics line (or job start) and ends when its train line arrives. Train rounds count only "
            "when the entire interval lies inside the other job's critic-update or train-round periods. "
            "Warmup critic counts when overlap with the other job's busy interval is at least "
            f"{WARMUP_CRITIC_OVERLAP_MIN:.0%}; the report writes the actual ratio. "
            "If a companion job is stopped by the script and is still in a train round after its last "
            "metrics line, [last line, stop_t] is added to its busy interval. That unfinished round is "
            "not used as a complete round in the average. Warmup collection is not treated as a critic "
            "update or train round. The first rmpi train round is excluded on both sides because it "
            "includes extra critic warmup."
        ),
        "r1_baseline": r1,
        "solo_rmpi_round_mean_s": solo_mean,
        "solo_sfg_round_mean_s": solo_sfg.get("round_mean_s"),
        "solo_sfg_baseline": {
            "round_mean_s": solo_sfg.get("round_mean_s"),
            "collect": solo_sfg.get("collect"),
            "critic_per_step_s": solo_sfg.get("critic_per_step_s"),
            "actor_per_step_s": solo_sfg.get("actor_per_step_s"),
            "warmup_critic_per_step_s": solo_sfg.get("warmup_critic_per_step_s"),
        },
        "gpu_memory_now": gpu_now,
        "sfg_sfg_gpu_mem_peak_mib": None if sfg_sfg_stage is None else sfg_sfg_stage.get("gpu_mem_peak_mib"),
        "estimates_1m": estimates,
        "stages": report_stages,
        "note": (
            "SFG slowdown uses the solo_sfg stage from this run. r1 SFG timing is listed only as a "
            "reference. Formal F4 is launched by the user; this report does not change the concurrency plan."
        ),
    }
    (out_dir / "report.json").write_text(json.dumps(payload, indent=2))
    lines = [
        "# M3 F4 concurrency report",
        "",
        f"- quick: {quick}",
        f"- GPU: {GPU}",
        f"- overlap rule: {payload['overlap_rule']}",
        f"- r1 baseline (reference only): {r1.get('note', 'missing r1 timing.json')}",
        f"- eval slowdown {EVAL_SLOWDOWN_M2} from {EVAL_SLOWDOWN_SOURCE}",
        "",
        "## GPU memory now",
        "",
    ]
    for gpu in gpu_now:
        lines.append(
            f"- GPU{gpu['index']}: total={gpu['memory_total_mib']} MiB free={gpu['memory_free_mib']} MiB "
            f"used={gpu['memory_used_mib']} MiB"
        )
    lines.append(f"- sfg_sfg whole-GPU peak: {payload['sfg_sfg_gpu_mem_peak_mib']} MiB")
    lines.append("")
    if estimates:
        lines.append("## 1M-step same-GPU estimates")
        lines.append("")
        for name, est in estimates.items():
            lines.append(f"- {name}: {est.get('seconds')} s")
            lines.append(f"  - formula: {est.get('formula')}")
            lines.append(f"  - eval: {est.get('n_evals')} * {est.get('solo_eval_s')} * {est.get('eval_slowdown')} ({est.get('eval_slowdown_source')})")
        lines.append("")
    for stage in report_stages:
        flag = "有他人负载" if stage["foreign_load"] else "无他人负载"
        lines.append(f"## {stage['name']} ({stage['status']}, {flag})")
        lines.append("")
        lines.append(f"- GPU peak: {stage['gpu_mem_peak_mib']} MiB")
        lines.append(f"- host peak: {stage['host_mem_peak_mib']} MiB")
        if stage.get("companion_lr") is not None:
            lines.append(f"- companion_lr={stage.get('companion_lr')} companion_seed={stage.get('companion_seed')}")
        if stage.get("host_avail_gb_at_start") is not None:
            lines.append(
                f"- host available at start: {stage['host_avail_gb_at_start']:.2f} GB "
                f"(required {stage.get('required_host_gb')} GB)"
            )
        for job in stage["jobs"]:
            slow = job.get("slowdown_vs_solo_rmpi")
            if job.get("method") == "sfg" and job.get("slowdown_vs_solo_sfg"):
                slow = (job.get("slowdown_vs_solo_sfg") or {}).get("round_wall")
            slow_txt = "n/a" if slow is None else f"{slow:.3f}"
            if stage["foreign_load"] and slow is not None:
                slow_txt += "（有他人负载）"
            wall = job["wall_s"]
            wall_txt = "n/a" if wall is None else f"{wall:.1f}s"
            if stage["foreign_load"]:
                wall_txt += "（有他人负载）"
            stop_txt = " stopped_by_script" if job.get("stopped_by_script") else ""
            pss_txt = "n/a" if job.get("pss_peak_gb") is None else f"{job['pss_peak_gb']:.2f} GB"
            lines.append(
                f"- {job['tag']}: exit={job['exit_code']}{stop_txt} wall={wall_txt} "
                f"pss_peak={pss_txt} round_mean={job['train_round_mean_s']} slowdown={slow_txt}"
            )
            used_ids = [row.get("round") for row in job.get("used_rounds") or []]
            excluded_rows = job.get("excluded_rounds") or []
            excluded_ids = [row.get("round") for row in excluded_rows]
            lines.append(f"  - used rounds: {used_ids}")
            lines.append(f"  - excluded rounds: {excluded_ids}")
            for row in excluded_rows:
                if row.get("reason"):
                    lines.append(f"    - round {row.get('round')}: {row['reason']}")
            if job.get("incomplete_train"):
                inc = job["incomplete_train"]
                lines.append(f"  - incomplete train busy: [{inc.get('start_t')}, {inc.get('end_t')}]")
            collect_slow = job.get("collect_slowdown_vs_solo_rmpi") or (job.get("slowdown_vs_solo_sfg") or {})
            if collect_slow:
                lines.append(
                    "  - collect slowdown: "
                    f"sim={collect_slow.get('sim_s')} infer={collect_slow.get('infer_s')} cache={collect_slow.get('cache_s')}"
                )
            if job.get("method") == "sfg" and job.get("sfg_warmup_critic_overlap_ratio") is not None:
                lines.append(
                    f"  - warmup critic overlap ratio: {job.get('sfg_warmup_critic_overlap_ratio')} "
                    f"counted={job.get('sfg_warmup_critic_overlap')}"
                )
            if job.get("slowdown_vs_solo_sfg"):
                slow_sfg = job["slowdown_vs_solo_sfg"]
                lines.append(
                    "  - SFG vs solo_sfg: "
                    f"round={slow_sfg.get('round_wall')} warmup_critic={slow_sfg.get('warmup_critic_per_step')} "
                    f"train_critic={slow_sfg.get('train_critic_per_step')} actor={slow_sfg.get('train_actor_per_step')}"
                )
            if job.get("slowdown_vs_r1_reference"):
                slow_r1 = job["slowdown_vs_r1_reference"]
                lines.append(
                    "  - SFG vs r1 reference: "
                    f"warmup_critic={slow_r1.get('warmup_critic_per_step')} "
                    f"train_critic={slow_r1.get('train_critic_per_step')} "
                    f"actor={slow_r1.get('train_actor_per_step')}"
                )
            if job.get("companion_exit"):
                info = job["companion_exit"]
                lines.append(
                    f"  - companion exited early: reason={info.get('reason')} t={info.get('exit_t')} exit={info.get('exit_code')}"
                )
            for row in job.get("sfg_rounds") or []:
                lines.append(
                    f"  - round {row['round']}: q_loss={row['q_loss']} abs_q_mean={row['abs_q_mean']} "
                    f"commit_d_mean={row['commit_d_mean']} commit_paths={row['commit_paths']}"
                )
        lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    return payload


def print_tmux() -> None:
    py = PYTHON
    log = REPO / "runs" / "M3" / "logs" / "m3_concurrency.log"
    session = "m3_f4_concurrency"
    print(
        f"tmux new-session -d -s {session} "
        f"\"mkdir -p {REPO / 'runs' / 'M3' / 'logs'} && cd {REPO} && "
        f"{py} -B {REPO / 'scripts' / 'm3_concurrency.py'} > {log} 2>&1\""
    )


def stage_specs(
    configs: dict[str, Path],
    quick: bool,
    *,
    companion_lr: float = DEFAULT_COMPANION_LR,
    companion_seed: int = DEFAULT_COMPANION_SEED,
) -> list[dict]:
    rmpi_stage2_rounds = STAGE2_RMPI_MAX_ROUNDS["quick" if quick else "formal"]
    companion = companion_tag(companion_lr, companion_seed)
    return [
        {
            "name": "solo_sfg",
            "jobs": [
                {
                    "tag": "sfg_3e-6",
                    "method": "sfg",
                    "lr": MAIN_SFG_LR,
                    "seed": MAIN_SFG_SEED,
                    "config": configs["sfg_3e-6"],
                    "max_rounds": PAIRED_TRAIN_ROUNDS,
                }
            ],
        },
        {
            "name": "solo_rmpi",
            "jobs": [
                {
                    "tag": "rmpi",
                    "method": "rmpi",
                    "config": configs["rmpi"],
                    "max_rounds": SOLO_RMPI_ROUNDS,
                }
            ],
        },
        {
            "name": "sfg_rmpi",
            "jobs": [
                {
                    "tag": "sfg_3e-6",
                    "method": "sfg",
                    "lr": MAIN_SFG_LR,
                    "config": configs["sfg_3e-6"],
                    "max_rounds": PAIRED_TRAIN_ROUNDS,
                },
                {
                    "tag": "rmpi",
                    "method": "rmpi",
                    "config": configs["rmpi"],
                    "max_rounds": rmpi_stage2_rounds,
                    "stop_when": "sfg_3e-6",
                },
            ],
        },
        {
            "name": "sfg_sfg",
            "companion_lr": float(companion_lr),
            "companion_seed": int(companion_seed),
            "jobs": [
                {
                    "tag": MAIN_TAG,
                    "method": "sfg",
                    "lr": MAIN_SFG_LR,
                    "seed": MAIN_SFG_SEED,
                    "role": "main",
                    "config": configs["sfg_3e-6"],
                    "max_rounds": PAIRED_TRAIN_ROUNDS,
                },
                {
                    "tag": companion,
                    "method": "sfg",
                    "lr": float(companion_lr),
                    "seed": int(companion_seed),
                    "role": "companion",
                    "config": configs["companion"],
                    "max_rounds": COMPANION_SFG_MAX_ROUNDS,
                    "stop_when": MAIN_TAG,
                },
            ],
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--print-tmux", action="store_true")
    parser.add_argument("--companion-lr", type=float, default=DEFAULT_COMPANION_LR)
    parser.add_argument("--companion-seed", type=int, default=DEFAULT_COMPANION_SEED)
    args = parser.parse_args()
    if args.print_tmux:
        print_tmux()
        return
    out_dir = REPO / "runs" / "M3" / "timing" / ("concurrency_quick" if args.quick else "concurrency")
    out_dir.mkdir(parents=True, exist_ok=True)
    (REPO / "runs" / "M3" / "logs").mkdir(parents=True, exist_ok=True)
    configs = (
        quick_configs(out_dir, companion_lr=float(args.companion_lr))
        if args.quick
        else formal_configs(out_dir, companion_lr=float(args.companion_lr))
    )
    seed = 0 if args.quick else 100
    env = apply_env()
    InterruptState.requested = False
    InterruptState.cleaning = False
    InterruptState.signum = None
    install_interrupt_handlers()
    results = []
    worst = 0
    t0 = time.time()
    for spec in stage_specs(
        configs,
        bool(args.quick),
        companion_lr=float(args.companion_lr),
        companion_seed=int(args.companion_seed),
    ):
        print(f"stage {spec['name']} start {utc_now()}", flush=True)
        result = run_stage(spec, out_dir, env, seed, quick=bool(args.quick))
        results.append(result)
        print(f"stage {spec['name']} status={result.get('status')}", flush=True)
        if result.get("status") != "ok":
            worst = 1
        if result.get("status") == "interrupted":
            break
    build_report(out_dir, results, quick=bool(args.quick))
    elapsed = time.time() - t0
    print(
        json.dumps(
            {"elapsed_s": elapsed, "worst": worst, "report": str(out_dir / "report.md")},
            indent=2,
        )
    )
    if args.quick and elapsed > 480:
        print("quick run exceeded 8 minutes", file=sys.stderr)
        worst = 1
    raise SystemExit(worst)


if __name__ == "__main__":
    main()
