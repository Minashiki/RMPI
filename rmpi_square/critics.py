"""Twin critics, target networks, and a time-aware value baseline."""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import Tensor, nn

from rmpi_square.data import ReplayBuffer


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 512, layers: int = 3):
        super().__init__()
        blocks: list[nn.Module] = []
        dim = in_dim
        for _ in range(layers):
            blocks.extend([nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.ReLU()])
            dim = hidden
        blocks.append(nn.Linear(dim, 1))
        self.net = nn.Sequential(*blocks)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x).squeeze(-1)


def _to_device(array: np.ndarray, device: torch.device) -> Tensor:
    return torch.from_numpy(np.ascontiguousarray(array)).to(device, non_blocking=False)


class CriticBundle:
    def __init__(
        self,
        feat_dim: int,
        action_dim: int = 112,
        hidden: int = 512,
        device: str = "cuda",
        seed: int = 0,
        lr: float = 3e-4,
        tau: float = 0.005,
    ):
        self.device = torch.device(device)
        self.tau = float(tau)
        self.feat_dim = int(feat_dim)
        self.action_dim = int(action_dim)
        torch.manual_seed(int(seed) + 101)
        self.q1 = MLP(feat_dim + action_dim, hidden).to(self.device)
        torch.manual_seed(int(seed) + 202)
        self.q2 = MLP(feat_dim + action_dim, hidden).to(self.device)
        torch.manual_seed(int(seed) + 303)
        self.v = MLP(feat_dim + 1, hidden).to(self.device)
        self.q1_tgt = copy.deepcopy(self.q1).requires_grad_(False)
        self.q2_tgt = copy.deepcopy(self.q2).requires_grad_(False)
        self.q1_opt = torch.optim.Adam(self.q1.parameters(), lr=lr)
        self.q2_opt = torch.optim.Adam(self.q2.parameters(), lr=lr)
        self.v_opt = torch.optim.Adam(self.v.parameters(), lr=lr)
        self.q1.eval()
        self.q2.eval()
        self.v.eval()

    def _q_input(self, feat: Tensor, action: Tensor) -> Tensor:
        return torch.cat([feat, action.reshape(action.shape[0], -1)], dim=-1)

    @torch.no_grad()
    def q_values(self, feat: Tensor, action: Tensor, target: bool = False) -> tuple[Tensor, Tensor]:
        x = self._q_input(feat, action)
        q1 = self.q1_tgt if target else self.q1
        q2 = self.q2_tgt if target else self.q2
        return q1(x), q2(x)

    def q_scores(self, feat: Tensor, action: Tensor) -> Tensor:
        x = self._q_input(feat, action)
        return torch.stack([self.q1(x), self.q2(x)], 0)

    @torch.no_grad()
    def value(self, feat: Tensor, elapsed_frac: Tensor) -> Tensor:
        x = torch.cat([feat, elapsed_frac.reshape(-1, 1)], dim=-1)
        return self.v(x)

    def _soft_update(self, online: nn.Module, target: nn.Module) -> None:
        with torch.no_grad():
            for p, pt in zip(online.parameters(), target.parameters()):
                pt.mul_(1.0 - self.tau).add_(p, alpha=self.tau)

    def train_value(
        self,
        replay: ReplayBuffer,
        steps: int,
        batch: int,
        gamma: float,
        generator: torch.Generator,
        horizon_steps: int = 400,
    ) -> dict:
        del gamma  # returns are cached at insert time
        if steps <= 0 or len(replay) == 0:
            return {"v_loss": 0.0, "v_steps": 0}
        self.v.train()
        table = replay.feature_table()
        feat_rows = replay.feature_rows()
        frac = replay.elapsed_frac(horizon_steps)
        returns = replay.returns().astype(np.float32)
        last = 0.0
        n = len(replay)
        for _ in range(steps):
            idx = torch.randint(n, (batch,), generator=generator).numpy()
            feat = _to_device(table[feat_rows[idx]], self.device)
            elapsed = _to_device(frac[idx], self.device)
            target = _to_device(returns[idx], self.device)
            pred = self.v(torch.cat([feat, elapsed.reshape(-1, 1)], dim=-1))
            loss = torch.mean((pred - target) ** 2)
            self.v_opt.zero_grad(set_to_none=True)
            loss.backward()
            self.v_opt.step()
            last = float(loss.detach())
        self.v.eval()
        return {"v_loss": last, "v_steps": int(steps)}

    def train_critics(
        self,
        replay: ReplayBuffer,
        next_clean_actions: np.ndarray,
        steps: int,
        batch: int,
        gamma: float,
        generator_q1: torch.Generator,
        generator_q2: torch.Generator,
    ) -> dict:
        if steps <= 0 or len(replay) == 0:
            return {"q_loss": 0.0, "q_steps": 0}
        self.q1.train()
        self.q2.train()
        table = replay.feature_table()
        feat_rows = replay.feature_rows()
        next_feats = replay.next_features()
        actions = replay.requests().astype(np.float32)
        next_u = np.asarray(next_clean_actions, dtype=np.float32).reshape(len(replay), -1)
        block = replay.block_rewards().astype(np.float32)
        lengths = replay.lengths().astype(np.int32)
        success = replay.successes()
        discounts = np.where(success, 0.0, np.power(float(gamma), lengths.astype(np.float64))).astype(np.float32)
        n = len(replay)
        last = 0.0
        for _ in range(steps):
            loss_sum = 0.0
            for net, opt, gen in (
                (self.q1, self.q1_opt, generator_q1),
                (self.q2, self.q2_opt, generator_q2),
            ):
                idx = torch.randint(n, (batch,), generator=gen).numpy()
                feat = _to_device(table[feat_rows[idx]], self.device)
                act = _to_device(actions[idx], self.device)
                nxt_feat = _to_device(next_feats[idx], self.device)
                nxt_u = _to_device(next_u[idx], self.device)
                with torch.no_grad():
                    q1n, q2n = self.q_values(nxt_feat, nxt_u, target=True)
                    y = _to_device(block[idx], self.device) + _to_device(discounts[idx], self.device) * torch.minimum(
                        q1n, q2n
                    )
                pred = net(self._q_input(feat, act))
                loss = torch.mean((pred - y) ** 2)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                loss_sum += float(loss.detach())
            self._soft_update(self.q1, self.q1_tgt)
            self._soft_update(self.q2, self.q2_tgt)
            last = 0.5 * loss_sum
        self.q1.eval()
        self.q2.eval()
        return {"q_loss": last, "q_steps": int(steps)}
