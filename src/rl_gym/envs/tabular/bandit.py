"""k-armed Bandit environment adapter (U of A Course 1 testbed)."""

from __future__ import annotations

from typing import Any, Literal

import gymnasium as gym
import numpy as np

from rl_gym.core.registry import ENVS
from rl_gym.core.types import StepResult


@ENVS.register("bandit")
class BanditEnvAdapter:
    """Multi-armed bandit implementing EnvAdapter[int, int] as a 1-state episodic MDP."""

    num_envs: int = 1
    num_states: int = 1

    def __init__(
        self,
        k: int = 10,
        distribution: Literal["gaussian", "bernoulli"] = "gaussian",
        reward_std: float = 1.0,
        nonstationary_std: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        self.k = k
        self.num_actions = k
        self.distribution = distribution
        self.reward_std = reward_std
        self.nonstationary_std = nonstationary_std
        self.observation_space = gym.spaces.Discrete(1)
        self.action_space = gym.spaces.Discrete(k)
        self._rng = np.random.default_rng(seed)
        self.true_values = self._init_true_values()

    def _init_true_values(self) -> np.ndarray:
        if self.distribution == "gaussian":
            return self._rng.normal(loc=0.0, scale=1.0, size=self.k).astype(np.float64)
        return self._rng.uniform(low=0.1, high=0.9, size=self.k).astype(np.float64)

    @property
    def optimal_action(self) -> int:
        return int(np.argmax(self.true_values))

    @property
    def optimal_value(self) -> float:
        return float(np.max(self.true_values))

    def reset(self, *, seed: int | None = None) -> tuple[int, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.true_values = self._init_true_values()
        return 0, {"optimal_action": self.optimal_action, "optimal_value": self.optimal_value}

    def step(self, action: int) -> StepResult[int]:
        arm = int(action)
        if not 0 <= arm < self.k:
            raise IndexError(f"Arm index {arm} out of bounds for k={self.k}.")

        is_optimal = arm == self.optimal_action
        if self.distribution == "gaussian":
            reward = float(self._rng.normal(loc=self.true_values[arm], scale=self.reward_std))
        else:
            reward = float(self._rng.random() < self.true_values[arm])

        if self.nonstationary_std > 0.0:
            self.true_values += self._rng.normal(0.0, self.nonstationary_std, size=self.k)
            if self.distribution == "bernoulli":
                self.true_values = np.clip(self.true_values, 0.0, 1.0)

        return StepResult(
            obs=0,
            reward=reward,
            terminated=True,
            truncated=False,
            info={"is_optimal": float(is_optimal), "optimal_action": self.optimal_action},
        )

    def close(self) -> None:
        pass
