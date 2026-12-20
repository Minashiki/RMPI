"""Seedable Square environments and synchronous-round vector rollouts.

Third-party sources are not modified. Scene identity is restored by writing
``env.rng.bit_generator.state`` in place so ``placement_initializer`` keeps
using the same Generator object. Construction of NutAssemblySquare consumes
13 PCG64 draws after ``default_rng(seed)``; the restored state is the
post-construction, pre-reset state.

Synchronous rounds never autoreset. Each parallel worker runs at most one
episode per wave. Finished workers idle until the wave ends. Terminal
observations are the last processed observations of the finished episode.
"""
from __future__ import annotations

import os
from multiprocessing import get_context
from typing import Any

import numpy as np

MAKE_RNG_DRAWS = 13
IMAGE_KEY = "observation.images.agentview"
STATE_KEY = "observation.state"


def post_make_rng_state(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    for _ in range(MAKE_RNG_DRAWS):
        rng.random()
    return rng.bit_generator.state


def restore_scene_rng(rs_env, seed: int) -> None:
    """Restore the robosuite Generator in place. Never assign a new rng object."""
    rs_env.rng.bit_generator.state = post_make_rng_state(seed)
    initializer = getattr(rs_env, "placement_initializer", None)
    if initializer is None:
        raise RuntimeError("placement_initializer missing after env construction")
    samplers = getattr(initializer, "samplers", None)
    if samplers is None:
        if getattr(initializer, "rng", None) is not rs_env.rng:
            raise RuntimeError("placement_initializer is not using env.rng")
        return
    items = samplers.values() if hasattr(samplers, "values") else samplers
    for sampler in items:
        if getattr(sampler, "rng", None) is not rs_env.rng:
            raise RuntimeError("placement sampler rng is not env.rng")


def processed_to_storage(obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    image = np.asarray(obs[IMAGE_KEY], dtype=np.float32)
    image_u8 = np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)
    return {
        STATE_KEY: np.asarray(obs[STATE_KEY], dtype=np.float32).copy(),
        IMAGE_KEY: image_u8,
    }


def storage_to_policy_obs(stored: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    image = np.asarray(stored[IMAGE_KEY])
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    return {
        STATE_KEY: np.asarray(stored[STATE_KEY], dtype=np.float32),
        IMAGE_KEY: np.asarray(image, dtype=np.float32),
    }


def stack_policy_obs(obs_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    converted = [storage_to_policy_obs(o) if o[IMAGE_KEY].dtype == np.uint8 else o for o in obs_list]
    return {
        STATE_KEY: np.stack([o[STATE_KEY] for o in converted], 0),
        IMAGE_KEY: np.stack([o[IMAGE_KEY] for o in converted], 0),
    }


class SeededSquareEnv:
    """Single Square env with deterministic scene seeds."""

    def __init__(
        self,
        camera_size: int = 84,
        render_gpu_device_id: int = 1,
        horizon: int = 400,
        create_seed: int | None = None,
    ):
        from src.dexmg_env import RobosuiteGymWrapper
        import robosuite

        orig_make = robosuite.make

        def _seeded_make(*args, **kwargs):
            if create_seed is not None:
                kwargs["seed"] = int(create_seed)
            return orig_make(*args, **kwargs)

        robosuite.make = _seeded_make
        try:
            self.wrapper = RobosuiteGymWrapper(
                env_name="Square",
                camera_size=camera_size,
                expected_image_keys=["agentview"],
                render_gpu_device_id=render_gpu_device_id,
                video_key="agentview",
            )
        finally:
            robosuite.make = orig_make
        self.rs_env = self.wrapper.env
        self.horizon = int(horizon)
        self._last_obs: dict[str, np.ndarray] | None = None

    def reset_scene(self, scene_seed: int) -> dict[str, np.ndarray]:
        restore_scene_rng(self.rs_env, int(scene_seed))
        obs, _ = self.wrapper.reset()
        stored = processed_to_storage(obs)
        self._last_obs = stored
        return stored

    def current_obs(self) -> dict[str, np.ndarray]:
        raw = self.rs_env._get_observations(force_update=True)
        processed = self.wrapper._process_obs(raw)
        stored = processed_to_storage(processed)
        self._last_obs = stored
        return stored

    def reset_native(self) -> dict[str, np.ndarray]:
        """Reset without reseeding. Used only to compare against a freshly made env."""
        obs, _ = self.wrapper.reset()
        stored = processed_to_storage(obs)
        self._last_obs = stored
        return stored

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict]:
        obs, reward, terminated, truncated, info = self.wrapper.step(np.asarray(action, dtype=np.float32))
        stored = processed_to_storage(obs)
        self._last_obs = stored
        success = bool(info.get("success", False) or reward == 1.0 or terminated)
        timeout = bool(truncated) and not success
        return stored, float(reward), success, timeout, info

    def close(self) -> None:
        self.wrapper.env.close()


def make_fresh_seeded_env(scene_seed: int, **kwargs) -> tuple[SeededSquareEnv, dict[str, np.ndarray]]:
    """Create a new env with ``robosuite.make(..., seed=scene_seed)``.

    This path is **not** equivalent to ``SeededSquareEnv.reset_scene``. The FPO
    wrapper already resets once during construction; calling ``current_obs()``
    afterwards samples observations one extra 0.002 s physics substep later.
    From the first env step onward, images and states lag ``reset_scene`` by
    that substep even though qpos matches. See M2 recheck R1-6. Do not use
    this helper for collection or evaluation.
    """
    env = SeededSquareEnv(create_seed=int(scene_seed), **kwargs)
    # Wrapper construction already reset the robosuite env once to infer spaces.
    return env, env.current_obs()


def _worker(conn, render_gpu_device_id: int, camera_size: int) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    env = SeededSquareEnv(camera_size=camera_size, render_gpu_device_id=render_gpu_device_id)
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                conn.send(env.reset_scene(int(payload)))
            elif cmd == "step":
                conn.send(env.step(payload))
            elif cmd == "close":
                break
            else:
                raise RuntimeError(f"unknown worker command {cmd}")
    finally:
        env.close()
        conn.close()


class SyncVectorSquare:
    """Process-parallel Square envs without autoreset."""

    def __init__(
        self,
        num_envs: int,
        camera_size: int = 84,
        render_gpu_device_id: int = 1,
    ):
        self.num_envs = int(num_envs)
        self.camera_size = int(camera_size)
        ctx = get_context("spawn")
        self._ctx = ctx
        self._conns = []
        self._procs = []
        for _ in range(self.num_envs):
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=_worker,
                args=(child, int(render_gpu_device_id), int(camera_size)),
                daemon=True,
            )
            proc.start()
            child.close()
            self._conns.append(parent)
            self._procs.append(proc)

    def reset_scenes(self, scene_seeds: list[int]) -> list[dict[str, np.ndarray]]:
        if len(scene_seeds) != self.num_envs:
            raise ValueError("need one scene seed per environment")
        for conn, seed in zip(self._conns, scene_seeds):
            conn.send(("reset", int(seed)))
        return [conn.recv() for conn in self._conns]

    def step_active(
        self, actions: np.ndarray, active: np.ndarray
    ) -> list[tuple[dict[str, np.ndarray], float, bool, bool, dict] | None]:
        actions = np.asarray(actions, dtype=np.float32)
        active = np.asarray(active, dtype=bool)
        for i, conn in enumerate(self._conns):
            if active[i]:
                conn.send(("step", actions[i]))
        out: list[tuple[dict[str, np.ndarray], float, bool, bool, dict] | None] = []
        for i, conn in enumerate(self._conns):
            out.append(conn.recv() if active[i] else None)
        return out

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for proc in self._procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
        self._conns.clear()
        self._procs.clear()


def _parse_device_index(value: str | None) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def render_device_id() -> int:
    """EGL device: MUJOCO_EGL_DEVICE_ID, else the first CUDA_VISIBLE_DEVICES entry."""
    egl = os.environ.get("MUJOCO_EGL_DEVICE_ID")
    parsed = _parse_device_index(egl) if egl is not None and str(egl).strip() != "" else None
    if egl is not None and str(egl).strip() != "" and parsed is None:
        raise RuntimeError(f"MUJOCO_EGL_DEVICE_ID={egl!r} is not an integer device id")
    if parsed is not None:
        return parsed
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and str(visible).strip() != "":
        first = str(visible).split(",")[0]
        parsed = _parse_device_index(first)
        if parsed is None:
            raise RuntimeError(
                "cannot parse an integer EGL device id from "
                f"CUDA_VISIBLE_DEVICES={visible!r}; set MUJOCO_EGL_DEVICE_ID"
            )
        return parsed
    raise RuntimeError(
        "cannot determine EGL device id: set MUJOCO_EGL_DEVICE_ID or an integer CUDA_VISIBLE_DEVICES"
    )
