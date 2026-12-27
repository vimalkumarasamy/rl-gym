"""Classic Gymnasium environment adapters (discrete and continuous Box)."""

from rl_gym.envs.classic.box_adapter import GymBoxAdapter
from rl_gym.envs.classic.gym_adapter import GymDiscreteAdapter

__all__ = ["GymBoxAdapter", "GymDiscreteAdapter"]
