"""Thin adapter for Gymnasium environments with continuous Box observations."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from rl_gym.core.registry import ENVS
from rl_gym.core.types import StepResult


@ENVS.register("gym_box")
class GymBoxAdapter:
    """Wraps Gymnasium envs with Box observations and Discrete or Box actions.

    Covers classic control benchmarks such as CartPole-v1, MountainCar-v0,
    Acrobot-v1, and continuous-action Pendulum-v1.
    """

    num_envs: int = 1

    def __init__(self, env_id: str, **gym_kwargs: Any) -> None:
        self.env_id = env_id
        self._env = gym.make(env_id, **gym_kwargs)
        self.observation_space = self._env.observation_space
        self.action_space = self._env.action_space

        if not isinstance(self.observation_space, gym.spaces.Box):
            raise TypeError(
                f"GymBoxAdapter expects Box observation_space, got "
                f"{type(self.observation_space).__name__} for '{env_id}'."
            )

        self.obs_dim = int(np.prod(self.observation_space.shape))
        self.is_discrete_action = isinstance(self.action_space, gym.spaces.Discrete)
        if self.is_discrete_action:
            assert isinstance(self.action_space, gym.spaces.Discrete)
            self.num_actions = int(self.action_space.n)
            self.action_dim = self.num_actions
        elif isinstance(self.action_space, gym.spaces.Box):
            self.num_actions = 0
            self.action_dim = int(np.prod(self.action_space.shape))
        else:
            raise TypeError(
                f"Unsupported action_space {type(self.action_space).__name__} for '{env_id}'."
            )

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self._env.reset(seed=seed)
        return np.asarray(obs, dtype=np.float32).reshape(-1), dict(info)

    def step(self, action: int | np.ndarray) -> StepResult[np.ndarray]:
        env_action: Any
        if self.is_discrete_action:
            env_action = int(action)
        else:
            assert isinstance(self.action_space, gym.spaces.Box)
            env_action = np.clip(
                np.asarray(action, dtype=np.float32).reshape(self.action_space.shape),
                self.action_space.low,
                self.action_space.high,
            )
        obs, reward, terminated, truncated, info = self._env.step(env_action)
        return StepResult(
            obs=np.asarray(obs, dtype=np.float32).reshape(-1),
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=dict(info),
        )

    def close(self) -> None:
        self._env.close()
