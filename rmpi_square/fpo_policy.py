"""Differentiable adapter around the FPO Square flow-matching policy.

Loads FPO model classes and observation preprocessing. Trainable parameters
are the last action-output linear layer of the velocity MLP. Sampling matches
FPO Euler inference, including time grid, zero_sampling, and the absence of
intermediate clipping on this checkpoint.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[1]
FPO_ROOT = REPO_ROOT / "third_party" / "fpo-control" / "manipulation_experiments"
DOCS_ROOT = REPO_ROOT / "Docs" / "response_matched_policy_improvement"
for _p in (str(FPO_ROOT), str(DOCS_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_checkpoint import load_policy as fpo_load_policy  # noqa: E402
from sampler_adapter import ActionView, Sampler, functional_parameters  # noqa: E402
from src.flow_model import FlowMatchingPolicy  # noqa: E402

LAST_LAYER_NAMES = ("mlp.6.weight", "mlp.6.bias")
DEFAULT_CKPT = REPO_ROOT / "checkpoints" / "fpo" / "trc7rbt0_step_110000"
DEFAULT_EMA_CKPT = REPO_ROOT / "checkpoints" / "fpo" / "trc7rbt0_step_110000_ema"


def load_square_policy(
    checkpoint_dir: str | Path = DEFAULT_CKPT,
    device: str = "cuda",
    load_ema: bool = True,
    n_action_steps: int | None = 16,
    source: str | None = None,
) -> FlowMatchingPolicy:
    """Load the Square checkpoint with EMA weights and eval mode.

    ``source="ema_safetensors"`` reads the exported EMA file and never opens
    pickle. ``source="pickle"`` keeps the M1 path: FPO safetensors plus
    ``torch.load(..., weights_only=True)`` for ``optimizer.pt``. ``source=None``
    uses the exported EMA file when it exists, otherwise the pickle path.
    """
    checkpoint_dir = Path(checkpoint_dir)
    if source is None:
        source = "ema_safetensors" if (DEFAULT_EMA_CKPT / "model.safetensors").exists() else "pickle"
    if source not in {"ema_safetensors", "pickle"}:
        raise ValueError(f"unknown policy source {source}")
    if source == "ema_safetensors":
        ema_dir = checkpoint_dir if (checkpoint_dir / "model.safetensors").exists() else DEFAULT_EMA_CKPT
        if not (ema_dir / "model.safetensors").exists():
            raise FileNotFoundError(f"EMA safetensors export missing under {ema_dir}")
        policy = fpo_load_policy(ema_dir, device=device, load_ema=False)
    else:
        policy = fpo_load_policy(checkpoint_dir, device=device, load_ema=False)
        if load_ema:
            if policy.ema_model is None:
                policy.config.ema_power = 1.0
                from diffusers import EMAModel

                policy.ema_model = EMAModel(
                    policy.model.parameters(),
                    power=policy.config.ema_power,
                    model_cls=type(policy.model),
                    model_config=None,
                )
            optimizer_path = checkpoint_dir / "optimizer.pt"
            if not optimizer_path.exists() and (checkpoint_dir / "policy").exists():
                optimizer_path = checkpoint_dir / "optimizer.pt"
            if not optimizer_path.exists():
                raise FileNotFoundError(f"EMA requested but missing {optimizer_path}")
            payload = torch.load(optimizer_path, map_location="cpu", weights_only=True)
            if "ema_state_dict" not in payload:
                raise RuntimeError("optimizer.pt has no ema_state_dict")
            policy.ema_model.to(device)
            policy.ema_model.load_state_dict(payload["ema_state_dict"])
            policy.ema_model.copy_to(policy.model.parameters())
    if n_action_steps is not None:
        if n_action_steps > policy.config.horizon:
            raise ValueError("n_action_steps cannot exceed horizon")
        policy.config.n_action_steps = int(n_action_steps)
    policy.to(device)
    policy.eval()
    for module in policy.modules():
        module.eval()
    return policy


class FPOSquareAdapter:
    """Frozen Square policy with a functional last-layer parameter vector."""

    def __init__(
        self,
        policy: FlowMatchingPolicy,
        n_action_steps: int | None = None,
        zero_sampling: bool = True,
    ):
        self.policy = policy
        self.policy.eval()
        self.model = policy.model
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.dtype = next(self.model.parameters()).dtype
        self.horizon = int(policy.config.horizon)
        self.sampling_steps = int(policy.config.sampling_steps)
        self.n_action_steps = int(
            policy.config.n_action_steps if n_action_steps is None else n_action_steps
        )
        self.action_dim = int(self.model.action_dim)
        self.zero_sampling = bool(zero_sampling)
        self.policy.requires_grad_(False)
        self.model.requires_grad_(False)
        self.theta0, self._call_model = functional_parameters(self.model, LAST_LAYER_NAMES)
        self.theta0 = self.theta0.to(device=self.device)
        self.action_view = ActionView(0, self.n_action_steps, tuple(range(self.action_dim)))
        self._obs_cache: dict[int, Tensor] = {}
        names = dict(self.model.named_parameters())
        missing = [n for n in LAST_LAYER_NAMES if n not in names]
        if missing:
            raise RuntimeError(
                "expected last action linear layer mlp.6.{weight,bias}; "
                f"missing {missing}; available mlp keys: "
                f"{[n for n in names if n.startswith('mlp.')]}"
            )

    @property
    def p(self) -> int:
        return int(self.theta0.numel())

    @property
    def D(self) -> int:
        return int(self.n_action_steps * self.action_dim)

    def snapshot_state_dict(self) -> dict[str, Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.policy.state_dict().items()}

    def encode(self, obs: dict[str, Tensor], cache_key: int | None = None) -> Tensor:
        """Normalize observations and run the frozen vision encoder. No grad."""
        if cache_key is not None and cache_key in self._obs_cache:
            return self._obs_cache[cache_key]
        batch = {}
        for key, value in obs.items():
            if not torch.is_tensor(value):
                value = torch.as_tensor(value)
            batch[key] = value.to(device=self.device)
        with torch.no_grad():
            batch = self.policy.normalize_inputs(batch)
            cond = self.model.encode_observations(batch)
        if cache_key is not None:
            self._obs_cache[cache_key] = cond
        return cond

    def clear_encode_cache(self) -> None:
        self._obs_cache.clear()

    def initial_noise(self, batch: int, xi: Tensor | None = None) -> Tensor:
        if xi is not None:
            return xi.to(device=self.device, dtype=self.dtype)
        if self.zero_sampling:
            return torch.zeros(
                (batch, self.horizon, self.action_dim),
                device=self.device,
                dtype=self.dtype,
            )
        return torch.randn(
            (batch, self.horizon, self.action_dim),
            device=self.device,
            dtype=self.dtype,
        )

    def time_grid(self, dtype: torch.dtype | None = None) -> Tensor:
        return torch.linspace(
            1.0,
            0.0,
            self.sampling_steps + 1,
            device=self.device,
            dtype=dtype or self.dtype,
        )

    def _velocity(self, theta: Tensor, x_t: Tensor, t_current: Tensor, cond: Tensor) -> Tensor:
        batch = x_t.shape[0]
        timeembedding = self.model.diffusion_step_encoder(
            t_current.reshape(1).to(device=x_t.device, dtype=torch.float32)
        )
        timeembedding = timeembedding.expand(batch, -1).to(dtype=x_t.dtype)
        network_output = self._call_model(theta.to(dtype=self.dtype), x_t, timeembedding, cond)
        network_output = self.policy.config.mlp_output_scale * network_output
        clip = self.policy.config.transported_clip_value
        if clip is not None:
            network_output = network_output.clamp(-clip, clip)
        if self.policy.config.flow_network_output_param == "u":
            return network_output
        if self.policy.config.flow_network_output_param == "x0":
            if float(t_current) > 1e-5:
                return (x_t - network_output) / t_current
            return torch.zeros_like(x_t)
        raise ValueError(self.policy.config.flow_network_output_param)

    def sample(self, theta: Tensor, cond: Tensor, xi: Tensor) -> Tensor:
        """Euler sample. Returns normalized actions [B, H, d_a] before unnormalize/clip."""
        x_t = xi.to(device=self.device, dtype=cond.dtype)
        cond = cond.to(device=self.device, dtype=x_t.dtype)
        grid = self.time_grid(dtype=x_t.dtype)
        for i in range(self.sampling_steps):
            t_current = grid[i]
            dt = grid[i + 1] - grid[i]
            velocity = self._velocity(theta, x_t, t_current, cond)
            x_t = x_t + velocity * dt
        return self.policy.config.actor_scale * x_t

    def make_step(self, cond: Tensor):
        grid = self.time_grid()

        def step(theta: Tensor, state: tuple[Tensor, ...], k: int) -> tuple[Tensor, ...]:
            x_t = state[0]
            dt = grid[k + 1] - grid[k]
            velocity = self._velocity(theta, x_t, grid[k], cond)
            return (x_t + velocity * dt,)

        return step

    def make_sampler(self, cond: Tensor, xi: Tensor) -> Sampler:
        select = self.action_view
        actor_scale = float(self.policy.config.actor_scale)

        def select_scaled(x: Tensor) -> Tensor:
            return select(actor_scale * x)

        return Sampler(
            initial=(xi.to(device=self.device, dtype=self.dtype),),
            steps=self.sampling_steps,
            step=self.make_step(cond),
            select=select_scaled,
        )

    def to_env(self, a_norm: Tensor) -> Tensor:
        """Unnormalize with FPO/LeRobot stats. This checkpoint does not clip in the policy."""
        from lerobot.common.constants import ACTION

        actions = self.policy.unnormalize_outputs({ACTION: a_norm})[ACTION]
        return actions

    def native_normalized_chunk(
        self, obs: dict[str, Tensor], xi: Tensor, zero_sampling: bool | None = None
    ) -> Tensor:
        """Native FPO inference, inverted back to normalized actions."""
        if zero_sampling is None:
            zero_sampling = self.zero_sampling
        # Recreate the native initial condition: native ignores xi when zero_sampling.
        batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in obs.items()}
        with torch.no_grad():
            env_actions, _ = self.policy.predict_action_chunk(
                batch, zero_sampling=zero_sampling, sde_sampling=False
            )
        # Invert MEAN_STD unnormalization using the same buffers.
        mean = self.policy.unnormalize_outputs.buffer_action["mean"]
        std = self.policy.unnormalize_outputs.buffer_action["std"]
        a_norm = (env_actions - mean) / (std + 1e-8)
        return a_norm

    def native_sample_from_noise(self, obs: dict[str, Tensor], xi: Tensor) -> Tensor:
        """Native Euler loop with a provided initial noise, returning normalized actions."""
        cond = self.encode(obs)
        x_t = xi.to(device=self.device, dtype=self.dtype)
        grid = self.policy.get_schedule(x_t.device)
        batch = x_t.shape[0]
        with torch.no_grad():
            for i in range(self.sampling_steps):
                t_current = grid[i]
                dt = grid[i + 1] - grid[i]
                timeembedding = self.model.diffusion_step_encoder(
                    torch.tensor([t_current], device=x_t.device)
                )
                timeembedding = timeembedding.expand(batch, -1)
                network_output = self.model(x_t, timeembedding, cond)
                network_output = self.policy.config.mlp_output_scale * network_output
                clip = self.policy.config.transported_clip_value
                if clip is not None:
                    network_output = network_output.clamp(-clip, clip)
                if self.policy.config.flow_network_output_param == "u":
                    velocity = network_output
                else:
                    if t_current > 1e-5:
                        velocity = (x_t - network_output) / t_current
                    else:
                        velocity = torch.zeros_like(x_t)
                x_t = x_t + velocity * dt
            return self.policy.config.actor_scale * x_t


def apply_theta(adapter: FPOSquareAdapter, theta: Tensor) -> None:
    """Write a flat last-layer vector into the live module. Buffers stay frozen."""
    names = dict(adapter.model.named_parameters())
    offset = 0
    with torch.no_grad():
        for name in LAST_LAYER_NAMES:
            param = names[name]
            n = param.numel()
            param.copy_(theta[offset : offset + n].reshape_as(param).to(dtype=param.dtype, device=param.device))
            offset += n
    if offset != int(theta.numel()):
        raise ValueError("theta length does not match last-layer parameters")
    adapter.theta0 = theta.detach().to(device=adapter.device, dtype=adapter.dtype).clone()


def snapshot_with_theta(adapter: FPOSquareAdapter, theta: Tensor) -> dict[str, Tensor]:
    state = adapter.snapshot_state_dict()
    offset = 0
    for name in LAST_LAYER_NAMES:
        key = f"model.{name}"
        if key not in state:
            key = name
        tensor = state[key]
        n = tensor.numel()
        state[key] = theta[offset : offset + n].reshape_as(tensor).detach().cpu().clone()
        offset += n
    return state


def load_adapter(
    checkpoint_dir: str | Path = DEFAULT_CKPT,
    device: str = "cuda",
    n_action_steps: int = 16,
    zero_sampling: bool = True,
    source: str | None = None,
) -> FPOSquareAdapter:
    policy = load_square_policy(
        checkpoint_dir,
        device=device,
        load_ema=True,
        n_action_steps=n_action_steps,
        source=source,
    )
    return FPOSquareAdapter(policy, n_action_steps=n_action_steps, zero_sampling=zero_sampling)
