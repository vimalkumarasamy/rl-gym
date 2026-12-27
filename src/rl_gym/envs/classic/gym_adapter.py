"""Thin adapter over classic Gymnasium discrete environments (FrozenLake, CliffWalking, Taxi)."""

from __future__ import annotations

from typing import Any

import gymnasium as gym

from rl_gym.core.protocols import TransitionModel
from rl_gym.core.registry import ENVS
from rl_gym.core.types import StepResult


@ENVS.register("gym_discrete")
class GymDiscreteAdapter:
    """Wraps discrete Gymnasium envs while preserving terminated vs truncated and P matrix."""

    num_envs: int = 1

    def __init__(self, env_id: str, **gym_kwargs: Any) -> None:
        self.env_id = env_id
        self._env = gym.make(env_id, **gym_kwargs)
        self.observation_space = self._env.observation_space
        self.action_space = self._env.action_space

        if not isinstance(self.observation_space, gym.spaces.Discrete):
            raise TypeError(
                f"GymDiscreteAdapter expects Discrete observation_space, got "
                f"{type(self.observation_space).__name__} for '{env_id}'."
            )
        if not isinstance(self.action_space, gym.spaces.Discrete):
            raise TypeError(
                f"GymDiscreteAdapter expects Discrete action_space, got "
                f"{type(self.action_space).__name__} for '{env_id}'."
            )

        self.num_states = int(self.observation_space.n)
        self.num_actions = int(self.action_space.n)
        raw_p = getattr(self._env.unwrapped, "P", None)
        self.transitions: TransitionModel | None = raw_p

    def reset(self, *, seed: int | None = None) -> tuple[int, dict[str, Any]]:
        obs, info = self._env.reset(seed=seed)
        return int(obs), dict(info)

    def step(self, action: int) -> StepResult[int]:
        obs, reward, terminated, truncated, info = self._env.step(int(action))
        return StepResult(
            obs=int(obs),
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=dict(info),
        )

    def close(self) -> None:
        self._env.close()
