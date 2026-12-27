"""Value function approximation algorithms (linear & neural)."""

from rl_gym.algorithms.value_approx.methods import (
    DQN,
    SemiGradientQLearning,
    SemiGradientSARSA,
    SemiGradientTD0,
)

__all__ = ["DQN", "SemiGradientQLearning", "SemiGradientSARSA", "SemiGradientTD0"]
