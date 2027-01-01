"""MuJoCo environment adapter (lazy import so tabular Phase 1 stays lightweight)."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from rl_gym.core.normalizer import RunningMeanStd
from rl_gym.core.registry import ENVS
from rl_gym.core.types import StepResult


@ENVS.register("mujoco")
class MuJoCoEnvAdapter:
    """Thin wrapper over Gymnasium MuJoCo environments.

    Supports optional action clipping and online observation normalization
    (automatically frozen during ``evaluate_agent`` via ``set_eval_mode``).

    Note for macOS: headless training/eval runs under normal ``python``.
    Interactive viewer windows (``render_mode="human"``) require ``mjpython``.
    """

    num_envs: int = 1

    def __init__(
        self,
        env_id: str = "InvertedPendulum-v5",
        render_mode: str | None = None,
        clip_actions: bool = True,
        normalize_obs: bool = False,
        obs_clip: float = 10.0,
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
        self.clip_actions = bool(clip_actions)
        self.normalize_obs = bool(normalize_obs)
        self.obs_clip = float(obs_clip)
        self._eval_mode = False
        self._env = gym.make(env_id, render_mode=render_mode, **gym_kwargs)
        self.observation_space = self._env.observation_space
        self.action_space = self._env.action_space

        if not isinstance(self.observation_space, gym.spaces.Box):
            raise TypeError(
                f"MuJoCoEnvAdapter expects Box observation_space, got "
                f"{type(self.observation_space).__name__} for '{env_id}'."
            )
        if not isinstance(self.action_space, gym.spaces.Box):
            raise TypeError(
                f"MuJoCoEnvAdapter expects Box action_space, got "
                f"{type(self.action_space).__name__} for '{env_id}'."
            )

        self.obs_dim = int(np.prod(self.observation_space.shape))
        self.action_dim = int(np.prod(self.action_space.shape))
        self.is_discrete_action = False
        self.num_actions = 0
        self.obs_rms: RunningMeanStd | None = (
            RunningMeanStd((self.obs_dim,)) if self.normalize_obs else None
        )

    def set_eval_mode(self, eval_mode: bool) -> None:
        """Freeze observation normalization statistics during evaluation."""
        self._eval_mode = bool(eval_mode)

    def _process_obs(self, obs: np.ndarray) -> np.ndarray:
        flat = np.asarray(obs, dtype=np.float32).reshape(-1)
        if self.obs_rms is None:
            return flat
        if not self._eval_mode:
            self.obs_rms.update(flat)
        return self.obs_rms.normalize(flat, clip=self.obs_clip)

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self._env.reset(seed=seed)
        return self._process_obs(obs), dict(info)

    def step(self, action: np.ndarray) -> StepResult[np.ndarray]:
        assert isinstance(self.action_space, gym.spaces.Box)
        env_action = np.asarray(action, dtype=np.float32).reshape(self.action_space.shape)
        if self.clip_actions:
            env_action = np.clip(env_action, self.action_space.low, self.action_space.high)
        obs, reward, terminated, truncated, info = self._env.step(env_action)
        return StepResult(
            obs=self._process_obs(obs),
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=dict(info),
        )

    def close(self) -> None:
        self._env.close()
