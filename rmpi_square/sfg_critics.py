"""Ten-head SFG critic ensemble with target networks."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn

from rmpi_square.sfg import require_finite_float, sfg_td_target


def _to_device(array: np.ndarray, device: torch.device) -> Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(array))
    if device.type == "cuda":
        tensor = tensor.pin_memory()
        return tensor.to(device, non_blocking=True)
    return tensor.to(device)


class FusedEnsemble(nn.Module):
    """Ten independent MLPs evaluated with batched GEMMs."""

    def __init__(self, in_dim: int, hidden: int = 512, layers: int = 4, n_heads: int = 10):
        super().__init__()
        self.n_heads = int(n_heads)
        self.hidden = int(hidden)
        self.layers = int(layers)
        dims = [in_dim] + [hidden] * layers
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        self.ln_weight = nn.ParameterList()
        self.ln_bias = nn.ParameterList()
        for i in range(layers):
            fan_in = dims[i]
            bound = 1.0 / math.sqrt(fan_in)
            w = torch.empty(n_heads, hidden, fan_in)
            b = torch.empty(n_heads, hidden)
            nn.init.uniform_(w, -bound, bound)
            nn.init.uniform_(b, -bound, bound)
            self.weights.append(nn.Parameter(w))
            self.biases.append(nn.Parameter(b))
            self.ln_weight.append(nn.Parameter(torch.ones(n_heads, hidden)))
            self.ln_bias.append(nn.Parameter(torch.zeros(n_heads, hidden)))
        bound = 1.0 / math.sqrt(hidden)
        out_w = torch.empty(n_heads, 1, hidden)
        out_b = torch.empty(n_heads, 1)
        nn.init.uniform_(out_w, -bound, bound)
        nn.init.uniform_(out_b, -bound, bound)
        self.out_weight = nn.Parameter(out_w)
        self.out_bias = nn.Parameter(out_b)

    def forward(self, x: Tensor) -> Tensor:
        h = x.unsqueeze(0).expand(self.n_heads, -1, -1)
        for i in range(self.layers):
            h = torch.einsum("hbi,hoi->hbo", h, self.weights[i]) + self.biases[i][:, None, :]
            mean = h.mean(dim=-1, keepdim=True)
            var = h.var(dim=-1, keepdim=True, unbiased=False)
            h = (h - mean) * torch.rsqrt(var + 1e-5)
            h = h * self.ln_weight[i][:, None, :] + self.ln_bias[i][:, None, :]
            h = torch.relu(h)
        q = torch.einsum("hbi,hoi->hbo", h, self.out_weight) + self.out_bias[:, None, :]
        return q.squeeze(-1)

    def forward_subset(self, x: Tensor, index: Tensor) -> Tensor:
        h = x.unsqueeze(0).expand(int(index.numel()), -1, -1)
        for i in range(self.layers):
            weight = self.weights[i].index_select(0, index)
            bias = self.biases[i].index_select(0, index)
            ln_w = self.ln_weight[i].index_select(0, index)
            ln_b = self.ln_bias[i].index_select(0, index)
            h = torch.einsum("hbi,hoi->hbo", h, weight) + bias[:, None, :]
            mean = h.mean(dim=-1, keepdim=True)
            var = h.var(dim=-1, keepdim=True, unbiased=False)
            h = (h - mean) * torch.rsqrt(var + 1e-5)
            h = h * ln_w[:, None, :] + ln_b[:, None, :]
            h = torch.relu(h)
        out_w = self.out_weight.index_select(0, index)
        out_b = self.out_bias.index_select(0, index)
        q = torch.einsum("hbi,hoi->hbo", h, out_w) + out_b[:, None, :]
        return q.squeeze(-1)


class SFGCriticEnsemble:
    def __init__(
        self,
        feat_dim: int,
        action_dim: int = 112,
        hidden: int = 512,
        layers: int = 4,
        n_heads: int = 10,
        device: str = "cuda",
        seed: int = 0,
        lr: float = 3e-4,
        weight_decay: float = 1e-5,
        tau: float = 0.05,
        grad_clip: float = 1000.0,
        subset: int = 2,
    ):
        self.device = torch.device(device)
        self.feat_dim = int(feat_dim)
        self.action_dim = int(action_dim)
        self.n_heads = int(n_heads)
        self.tau = float(tau)
        self.grad_clip = float(grad_clip)
        self.subset = int(subset)
        torch.manual_seed(int(seed) + 1000)
        self.heads = FusedEnsemble(feat_dim + action_dim, hidden, layers, n_heads).to(self.device)
        torch.manual_seed(int(seed) + 2000)
        self.targets = FusedEnsemble(feat_dim + action_dim, hidden, layers, n_heads).to(self.device)
        self.targets.load_state_dict(self.heads.state_dict())
        self.targets.requires_grad_(False)
        fused = self.device.type == "cuda"
        self.opt = torch.optim.AdamW(
            self.heads.parameters(), lr=lr, weight_decay=weight_decay, fused=fused
        )
        self.heads.eval()
        self.targets.eval()

    def _input(self, feat: Tensor, action: Tensor) -> Tensor:
        return torch.cat([feat, action.reshape(action.shape[0], -1)], dim=-1)

    def q_all(self, feat: Tensor, action: Tensor, target: bool = False) -> Tensor:
        x = self._input(feat, action)
        nets = self.targets if target else self.heads
        return nets(x)

    def q_min_subset(self, feat: Tensor, action: Tensor, index: Tensor, target: bool = False) -> Tensor:
        x = self._input(feat, action)
        nets = self.targets if target else self.heads
        chosen = nets.forward_subset(x, index)
        return chosen.min(dim=0).values

    def sample_subset(self, generator: torch.Generator) -> Tensor:
        perm = torch.randperm(self.n_heads, generator=generator)
        return perm[: self.subset].to(device=self.device, dtype=torch.long)

    def _soft_update(self) -> None:
        with torch.no_grad():
            for p, pt in zip(self.heads.parameters(), self.targets.parameters()):
                pt.mul_(1.0 - self.tau).add_(p, alpha=self.tau)

    def update(
        self,
        feat: Tensor,
        action: Tensor,
        next_feat: Tensor,
        next_action: Tensor,
        block_reward: Tensor,
        length: Tensor,
        success: Tensor,
        gamma: float,
        generator: torch.Generator,
    ) -> dict:
        self.heads.train()
        subset = self.sample_subset(generator)
        with torch.no_grad():
            q_next = self.q_min_subset(next_feat, next_action, subset, target=True)
            target = sfg_td_target(block_reward, length, success, q_next, gamma)
        pred = self.q_all(feat, action, target=False)
        loss = torch.mean((pred - target.unsqueeze(0)) ** 2)
        require_finite_float(float(loss.detach()), "critic_loss")
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.heads.parameters(), self.grad_clip)
        self.opt.step()
        self._soft_update()
        self.heads.eval()
        return {
            "q_loss": float(loss.detach()),
            "subset": subset.detach().cpu().tolist(),
            "q_next_min_mean": float(q_next.mean()),
        }
