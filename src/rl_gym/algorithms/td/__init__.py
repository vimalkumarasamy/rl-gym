"""Temporal-Difference and Dyna-Q planning algorithms.

Math notations, derivations & scope: see ``README.md`` in this directory.
"""

from rl_gym.algorithms.td.dyna_q import DynaQ
from rl_gym.algorithms.td.expected_sarsa import ExpectedSARSA
from rl_gym.algorithms.td.n_step_sarsa import NStepSARSA
from rl_gym.algorithms.td.q_learning import QLearning
from rl_gym.algorithms.td.sarsa import SARSA
from rl_gym.algorithms.td.td0 import TD0

__all__ = ["SARSA", "TD0", "DynaQ", "ExpectedSARSA", "NStepSARSA", "QLearning"]
