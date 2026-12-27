"""MuJoCo environment adapter (lazy import so tabular Phase 1 stays lightweight)."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from rl_gym.core.registry import ENVS
from rl_gym.core.types import StepResult


@ENVS.register("mujoco")
class MuJoCoEnvAdapter:
    """Thin wrapper over Gymnasium MuJoCo environments.

    Note for macOS: headless training/eval runs under normal ``python``.
    Interactive viewer windows (``render_mode="human"``) require ``mjpython``.
    """

    num_envs: int = 1

    def __init__(
        self,
        env_id: str = "InvertedPendulum-v5",
        render_mode: str | None = None,
        **gym_kwargs: Any,
    ) -> None:
        try:
            import mujoco  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "MuJoCo environments require the `mujoco` extra. "
                "Install with `pip install -e '.[mujoco]'`."
            ) from exc

        self.env_id = env_id
        self._env = gym.make(env_id, render_mode=render_mode, **gym_kwargs)
        self.observation_space = self._env.observation_space
        self.action_space = self._env.action_space

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self._env.reset(seed=seed)
        return np.asarray(obs, dtype=np.float32), dict(info)

    def step(self, action: np.ndarray) -> StepResult[np.ndarray]:
        obs, reward, terminated, truncated, info = self._env.step(action)
        return StepResult(
            obs=np.asarray(obs, dtype=np.float32),
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=dict(info),
        )

    def close(self) -> None:
        self._env.close()
