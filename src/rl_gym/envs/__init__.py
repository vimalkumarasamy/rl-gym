"""Environment adapters package (auto-registers Phase 1 adapters)."""

from rl_gym.envs.classic import GymDiscreteAdapter
from rl_gym.envs.mujoco import MuJoCoEnvAdapter
from rl_gym.envs.tabular import BanditEnvAdapter, DynaMazeEnvAdapter, GridworldEnvAdapter

__all__ = [
    "BanditEnvAdapter",
    "DynaMazeEnvAdapter",
    "GridworldEnvAdapter",
    "GymDiscreteAdapter",
    "MuJoCoEnvAdapter",
]
