"""Linear function approximation features and agents."""

from rl_gym.policies.linear.agents import LinearQAgent, LinearValueAgent
from rl_gym.policies.linear.features import IdentityFeatures, TileCoder

__all__ = ["IdentityFeatures", "LinearQAgent", "LinearValueAgent", "TileCoder"]
