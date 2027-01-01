"""Online running mean/variance normalizer (Welford / Chan parallel algorithm).

NumPy-only so Phase 1 stays PyTorch-free. Used by continuous-control adapters
such as ``MuJoCoEnvAdapter(normalize_obs=True)`` for PPO.
"""

from __future__ import annotations

import numpy as np


class RunningMeanStd:
    """Tracks running element-wise mean and variance of 1D observation vectors."""

    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == len(self.mean.shape):
            arr = arr[np.newaxis, ...]
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        batch_count = float(arr.shape[0])
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self,
        batch_mean: np.ndarray,
        batch_var: np.ndarray,
        batch_count: float,
    ) -> None:
        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        new_mean = self.mean + delta * (batch_count / total_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * (self.count * batch_count / total_count)
        new_var = m2 / total_count

        self.mean = new_mean
        self.var = new_var
        self.count = total_count

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        norm = (np.asarray(x, dtype=np.float64) - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(norm, -clip, clip).astype(np.float32)

    def state_dict(self) -> dict[str, object]:
        return {
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "count": self.count,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])  # type: ignore[arg-type]


class RewardNormalizer:
    """Scales rewards by running std of discounted returns (without mean shifting).

    Matches OpenAI Baselines / CleanRL ``NormalizeReward``: preserves reward sign
    and survival bonus while keeping critic targets well-scaled for PPO.
    """

    def __init__(self, gamma: float = 0.99, clip: float = 10.0) -> None:
        self.gamma = float(gamma)
        self.clip = float(clip)
        self._rms = RunningMeanStd(shape=())
        self._ret = 0.0

    def normalize(self, reward: float, done: bool) -> float:
        self._ret = self._ret * self.gamma + float(reward)
        self._rms.update(np.array([self._ret], dtype=np.float64))
        scaled = float(reward) / float(np.sqrt(self._rms.var + 1e-8))
        if done:
            self._ret = 0.0
        return float(np.clip(scaled, -self.clip, self.clip))

