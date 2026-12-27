"""Multi-armed bandit algorithms.

Math notations, derivations & scope: see ``README.md`` in this directory.
"""

from rl_gym.algorithms.bandits.epsilon_greedy import EpsilonGreedyBandit
from rl_gym.algorithms.bandits.gradient_bandit import GradientBandit
from rl_gym.algorithms.bandits.ucb import UCBBandit

__all__ = ["EpsilonGreedyBandit", "GradientBandit", "UCBBandit"]
