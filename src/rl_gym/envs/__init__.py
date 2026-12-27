"""Environment adapters package (auto-registers Phase 1–2 adapters)."""

from rl_gym.envs.classic import GymBoxAdapter, GymDiscreteAdapter
from rl_gym.envs.mujoco import MuJoCoEnvAdapter
from rl_gym.envs.tabular import BanditEnvAdapter, DynaMazeEnvAdapter, GridworldEnvAdapter

__all__ = [
    "BanditEnvAdapter",
    "DynaMazeEnvAdapter",
    "GridworldEnvAdapter",
    "GymBoxAdapter",
    "GymDiscreteAdapter",
    "MuJoCoEnvAdapter",
]
