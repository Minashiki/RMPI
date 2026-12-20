"""Decision records, replay, discounted returns, and critic TD targets."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import torch
from torch import Tensor

from policy_update import returns_and_weights

from rmpi_square.envs import IMAGE_KEY, STATE_KEY, storage_to_policy_obs


@dataclass
class Decision:
    episode: int
    decision: int
    elapsed: int
    obs: dict[str, np.ndarray]
    next_obs: dict[str, np.ndarray]
    base: np.ndarray
    eps: np.ndarray
    request: np.ndarray
    length: int
    rewards: np.ndarray
    success: bool
    timeout: bool
    replay_group: int
    z: np.ndarray | None = None
    env_actions: np.ndarray | None = None
    clean_env_actions: np.ndarray | None = None
    feat: np.ndarray | None = None
    next_feat: np.ndarray | None = None


@dataclass
class EpisodeTape:
    episode: int
    scene_seed: int
    decisions: list[Decision] = field(default_factory=list)
    success: bool = False
    length: int = 0
    ret: float = 0.0


def discounted_chunk_reward(rewards: np.ndarray, gamma: float) -> float:
    rewards = np.asarray(rewards, dtype=np.float64)
    if rewards.size == 0:
        raise ValueError("executed chunk must contain at least one reward")
    weights = gamma ** np.arange(rewards.size, dtype=np.float64)
    return float(np.dot(weights, rewards))


def flatten_decisions(episodes: list[EpisodeTape]) -> list[Decision]:
    out: list[Decision] = []
    for ep in episodes:
        out.extend(ep.decisions)
    return out


def compute_returns_weights(
    decisions: list[Decision], gamma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not decisions:
        raise ValueError("no decisions")
    block = []
    lengths = []
    episodes = []
    for dec in decisions:
        block.append(discounted_chunk_reward(dec.rewards, gamma))
        lengths.append(int(dec.length))
        episodes.append(int(dec.episode))
    block_t = torch.tensor(block, dtype=torch.float64)
    len_t = torch.tensor(lengths, dtype=torch.long)
    ep_t = torch.tensor(episodes, dtype=torch.long)
    g, w = returns_and_weights(block_t, len_t, ep_t, gamma=gamma)
    return g.numpy(), w.numpy(), block_t.numpy()


def td_targets(
    decisions: list[Decision],
    block_rewards: np.ndarray,
    q_next: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Semi-MDP targets. Success terminates; timeout bootstraps."""
    y = np.empty(len(decisions), dtype=np.float64)
    for i, dec in enumerate(decisions):
        bootstrap = 0.0 if dec.success else float(q_next[i])
        y[i] = float(block_rewards[i]) + (gamma ** int(dec.length)) * bootstrap
    return y


def _obs_nbytes(obs: dict[str, np.ndarray]) -> int:
    return int(obs[STATE_KEY].nbytes + obs[IMAGE_KEY].nbytes)


class ReplayBuffer:
    """Append-only replay with host-side contiguous feature storage.

    Observation features live in one growable array. A decision's next feature
    is the following decision's feature row when the episode continues, and a
    separately stored terminal row only at episode end.
    """

    def __init__(self, gamma: float = 0.995) -> None:
        self.decisions: list[Decision] = []
        self.episodes: list[EpisodeTape] = []
        self.gamma = float(gamma)
        self._feat_dim: int | None = None
        self._feat_cap = 0
        self._feat: np.ndarray | None = None
        self._n_feat = 0
        self._feat_row = np.zeros((0,), dtype=np.int64)
        self._next_row = np.zeros((0,), dtype=np.int64)
        self._next_feat = np.zeros((0, 0), dtype=np.float32)
        self._returns = np.zeros((0,), dtype=np.float64)
        self._weights = np.zeros((0,), dtype=np.float64)
        self._block = np.zeros((0,), dtype=np.float64)
        self._requests = np.zeros((0, 0), dtype=np.float32)
        self._lengths = np.zeros((0,), dtype=np.int32)
        self._success = np.zeros((0,), dtype=np.bool_)
        self._elapsed = np.zeros((0,), dtype=np.int32)
        self._packed_n = 0
        self._feat_packed_n = 0

    def __len__(self) -> int:
        return len(self.decisions)

    def add_episodes(self, episodes: list[EpisodeTape]) -> None:
        for ep in episodes:
            if not ep.decisions:
                continue
            self.episodes.append(ep)
            self.decisions.extend(ep.decisions)
            g, w, block = compute_returns_weights(ep.decisions, self.gamma)
            self._append_return_cache(ep.decisions, g, w, block)
        self._packed_n = len(self.decisions)

    def add_decisions_for_test(self, decisions: list[Decision]) -> None:
        """Pack a synthetic decision list that may not come from EpisodeTape."""
        self.decisions.extend(decisions)
        if decisions:
            g, w, block = compute_returns_weights(decisions, self.gamma)
            self._append_return_cache(decisions, g, w, block)
        self._packed_n = len(self.decisions)

    def _append_return_cache(
        self,
        decisions: list[Decision],
        g: np.ndarray,
        w: np.ndarray,
        block: np.ndarray,
    ) -> None:
        req = np.stack([d.request.reshape(-1) for d in decisions], 0).astype(np.float32)
        if self._requests.size == 0:
            self._requests = req
        else:
            self._requests = np.concatenate([self._requests, req], 0)
        self._returns = np.concatenate([self._returns, np.asarray(g, dtype=np.float64)])
        self._weights = np.concatenate([self._weights, np.asarray(w, dtype=np.float64)])
        self._block = np.concatenate([self._block, np.asarray(block, dtype=np.float64)])
        self._lengths = np.concatenate(
            [self._lengths, np.asarray([d.length for d in decisions], dtype=np.int32)]
        )
        self._success = np.concatenate(
            [self._success, np.asarray([d.success for d in decisions], dtype=np.bool_)]
        )
        self._elapsed = np.concatenate(
            [self._elapsed, np.asarray([d.elapsed for d in decisions], dtype=np.int32)]
        )

    def _ensure_return_cache(self) -> None:
        if self._packed_n == len(self.decisions) and len(self._returns) == len(self.decisions):
            return
        if not self.decisions:
            return
        g, w, block = compute_returns_weights(self.decisions, self.gamma)
        self._returns = np.asarray(g, dtype=np.float64)
        self._weights = np.asarray(w, dtype=np.float64)
        self._block = np.asarray(block, dtype=np.float64)
        self._requests = np.stack([d.request.reshape(-1) for d in self.decisions], 0).astype(np.float32)
        self._lengths = np.asarray([d.length for d in self.decisions], dtype=np.int32)
        self._success = np.asarray([d.success for d in self.decisions], dtype=np.bool_)
        self._elapsed = np.asarray([d.elapsed for d in self.decisions], dtype=np.int32)
        self._packed_n = len(self.decisions)

    def sample_indices(self, n: int, generator: torch.Generator) -> np.ndarray:
        if len(self.decisions) == 0:
            raise RuntimeError("empty replay")
        idx = torch.randint(len(self.decisions), (n,), generator=generator)
        return idx.numpy()

    def sample_old_obs(self, n: int, generator: torch.Generator) -> list[Decision]:
        if len(self.decisions) == 0:
            raise RuntimeError("cannot sample old observations from an empty replay")
        if len(self.decisions) >= n:
            idx = torch.randperm(len(self.decisions), generator=generator)[:n]
        else:
            idx = torch.randint(len(self.decisions), (n,), generator=generator)
        return [self.decisions[int(i)] for i in idx.tolist()]

    def _ensure_feat_capacity(self, extra: int, feat_dim: int) -> None:
        need = self._n_feat + int(extra)
        if self._feat is None:
            cap = max(1024, need)
            self._feat = np.empty((cap, feat_dim), dtype=np.float32)
            self._feat_cap = cap
            self._feat_dim = feat_dim
            return
        if feat_dim != self._feat_dim:
            raise RuntimeError("feature dimension changed")
        if need <= self._feat_cap:
            return
        cap = self._feat_cap
        while cap < need:
            cap *= 2
        grown = np.empty((cap, feat_dim), dtype=np.float32)
        grown[: self._n_feat] = self._feat[: self._n_feat]
        self._feat = grown
        self._feat_cap = cap
        self._rebind_feat_views()

    def _append_feat_row(self, feat: np.ndarray) -> int:
        feat = np.asarray(feat, dtype=np.float32).reshape(-1)
        self._ensure_feat_capacity(1, int(feat.shape[0]))
        assert self._feat is not None
        row = self._n_feat
        self._feat[row] = feat
        self._n_feat += 1
        return row

    def _rebind_feat_views(self) -> None:
        if self._feat is None or len(self._feat_row) != len(self.decisions):
            return
        for dec, row, next_row in zip(self.decisions, self._feat_row.tolist(), self._next_row.tolist()):
            # Keep collection-time feat for replay. Critic/V/u' read the host store.
            dec.critic_feat = self._feat[int(row)]
            dec.critic_next_feat = self._feat[int(next_row)]
            dec.next_feat = None

    def _continues(self, i: int) -> bool:
        if i + 1 >= len(self.decisions):
            return False
        cur = self.decisions[i]
        nxt = self.decisions[i + 1]
        return int(nxt.episode) == int(cur.episode) and int(nxt.decision) == int(cur.decision) + 1

    def features(self) -> np.ndarray:
        self.pack_features()
        if self._feat is None or len(self.decisions) == 0:
            raise RuntimeError("features have not been cached")
        return self._feat[self._feat_row]

    def next_features(self) -> np.ndarray:
        self.pack_features()
        if self._next_feat.shape[0] == len(self.decisions) and self._next_feat.size:
            return self._next_feat
        if self._feat is None or len(self.decisions) == 0:
            raise RuntimeError("next features have not been cached")
        return self._feat[self._next_row]

    def feature_rows(self) -> np.ndarray:
        self.pack_features()
        return self._feat_row

    def next_feature_rows(self) -> np.ndarray:
        self.pack_features()
        return self._next_row

    def feature_table(self) -> np.ndarray:
        self.pack_features()
        if self._feat is None:
            raise RuntimeError("features have not been cached")
        return self._feat[: self._n_feat]

    def requests(self) -> np.ndarray:
        self._ensure_return_cache()
        return self._requests

    def returns(self) -> np.ndarray:
        self._ensure_return_cache()
        return self._returns

    def weights(self) -> np.ndarray:
        self._ensure_return_cache()
        return self._weights

    def block_rewards(self) -> np.ndarray:
        self._ensure_return_cache()
        return self._block

    def lengths(self) -> np.ndarray:
        self._ensure_return_cache()
        return self._lengths

    def successes(self) -> np.ndarray:
        self._ensure_return_cache()
        return self._success

    def elapsed_frac(self, horizon: int = 400) -> np.ndarray:
        self._ensure_return_cache()
        return (self._elapsed.astype(np.float32) / float(horizon)).astype(np.float32)

    def cache_features(self, encode_fn, batch_size: int = 32) -> None:
        """Cache critic features with a fixed encode batch.

        Collection may already have stored ``Decision.feat`` from the replay
        batch. Those tensors stay on the decision for ``make_full_map``.
        Critic, V, and u' use a separately encoded host store so u' matches
        the old batch-32 encode path within 1e-5.
        """
        start = self._feat_packed_n
        missing_obs: list[tuple[int, dict[str, np.ndarray]]] = []
        for i, dec in enumerate(self.decisions):
            if i < start:
                continue
            if dec.feat is None:
                missing_obs.append((i, dec.obs))
        if missing_obs:
            encoded = self._encode_obs_list([obs for _, obs in missing_obs], encode_fn, batch_size)
            for (i, _), feat in zip(missing_obs, encoded):
                self.decisions[i].feat = np.asarray(feat, dtype=np.float32)
        pending = list(range(start, len(self.decisions)))
        if pending:
            encoded = self._encode_obs_list([self.decisions[i].obs for i in pending], encode_fn, batch_size)
            for i, feat in zip(pending, encoded):
                self.decisions[i].critic_feat = np.asarray(feat, dtype=np.float32)
        # Encode next_obs in replay order with the same batch size as the old
        # u' path. Deduped next-row indexing is kept for storage accounting,
        # but u'/TD read this contiguous table so the 1e-5 match holds.
        if pending:
            encoded_next = self._encode_obs_list(
                [self.decisions[i].next_obs for i in pending], encode_fn, batch_size
            )
            if self._next_feat.size == 0:
                self._next_feat = encoded_next
            else:
                self._next_feat = np.concatenate([self._next_feat, encoded_next], 0)
        for i in range(start, len(self.decisions)):
            if self._continues(i):
                continue
            # Terminal next features come from the batch-32 next_obs table.
            self.decisions[i].next_feat = np.asarray(self._next_feat[i], dtype=np.float32)
        self.pack_features()

    def _encode_obs_list(self, obs_list, encode_fn, batch_size: int) -> np.ndarray:
        if not obs_list:
            return np.zeros((0, 0), dtype=np.float32)
        feats = []
        for start in range(0, len(obs_list), batch_size):
            chunk = [storage_to_policy_obs(o) for o in obs_list[start : start + batch_size]]
            batch = {
                STATE_KEY: torch.from_numpy(np.stack([o[STATE_KEY] for o in chunk], 0)),
                IMAGE_KEY: torch.from_numpy(np.stack([o[IMAGE_KEY] for o in chunk], 0)),
            }
            feats.append(encode_fn(batch).detach().cpu().numpy())
        return np.concatenate(feats, 0).astype(np.float32)

    def pack_features(self) -> None:
        n = len(self.decisions)
        if n == 0:
            return
        if self._feat_packed_n == n and self._feat is not None and len(self._feat_row) == n:
            return
        start = 0 if self._feat_packed_n != len(self._feat_row) else self._feat_packed_n
        if start == 0:
            self._feat = None
            self._feat_cap = 0
            self._n_feat = 0
            self._feat_row = np.zeros((0,), dtype=np.int64)
            self._next_row = np.zeros((0,), dtype=np.int64)
        def _critic_feat(dec: Decision):
            feat = getattr(dec, "critic_feat", None)
            return dec.feat if feat is None else feat

        if any(_critic_feat(d) is None for d in self.decisions[start:]):
            raise RuntimeError("features have not been cached")
        feat_rows = list(self._feat_row.tolist())
        next_rows = list(self._next_row.tolist())
        for i in range(start, n):
            feat_rows.append(self._append_feat_row(_critic_feat(self.decisions[i])))
        for i in range(start, n):
            if self._continues(i):
                next_rows.append(feat_rows[i + 1])
            else:
                if self.decisions[i].next_feat is None:
                    raise RuntimeError("terminal next features have not been cached")
                next_rows.append(self._append_feat_row(self.decisions[i].next_feat))
        self._feat_row = np.asarray(feat_rows, dtype=np.int64)
        self._next_row = np.asarray(next_rows, dtype=np.int64)
        self._feat_packed_n = n
        self._rebind_feat_views()

    def memory_bytes(self) -> dict[str, int]:
        raw = 0
        seen: set[int] = set()
        extra = 0
        for dec in self.decisions:
            for obs in (dec.obs, dec.next_obs):
                oid = id(obs)
                if oid in seen:
                    continue
                seen.add(oid)
                raw += _obs_nbytes(obs)
            extra += dec.base.nbytes + dec.eps.nbytes + dec.request.nbytes
            if dec.env_actions is not None:
                extra += dec.env_actions.nbytes
            if dec.clean_env_actions is not None:
                extra += dec.clean_env_actions.nbytes
        feat = 0
        if self._feat is not None:
            feat = int(self._n_feat * self._feat.shape[1] * self._feat.dtype.itemsize)
        if self._next_feat.size:
            feat += int(self._next_feat.nbytes)
        elif any(d.feat is not None for d in self.decisions):
            feat = int(sum(0 if d.feat is None else d.feat.nbytes for d in self.decisions))
        return {
            "raw_bytes": int(raw + extra),
            "obs_bytes": int(raw),
            "feat_bytes": int(feat),
            "n": len(self.decisions),
            "n_feat_rows": int(self._n_feat),
        }


def decisions_to_torch_obs(decisions: list[Decision], which: str = "obs") -> dict[str, Tensor]:
    converted = [storage_to_policy_obs(getattr(d, which)) for d in decisions]
    return {
        STATE_KEY: torch.from_numpy(np.stack([o[STATE_KEY] for o in converted], 0)),
        IMAGE_KEY: torch.from_numpy(np.stack([o[IMAGE_KEY] for o in converted], 0)),
    }
