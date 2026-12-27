"""Value function approximation algorithms (linear/tile coding & DQN).

Math notations, derivations & scope: see ``README.md`` in this directory.
"""

from rl_gym.algorithms.value_approx.dqn import DQN
from rl_gym.algorithms.value_approx.semi_grad_q_learning import SemiGradientQLearning
from rl_gym.algorithms.value_approx.semi_grad_sarsa import SemiGradientSARSA
from rl_gym.algorithms.value_approx.semi_grad_td0 import SemiGradientTD0

__all__ = [
    "DQN",
    "SemiGradientQLearning",
    "SemiGradientSARSA",
    "SemiGradientTD0",
]
