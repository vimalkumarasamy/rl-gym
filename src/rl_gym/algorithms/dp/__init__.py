"""Dynamic Programming algorithms (exact-model planning).

Math notations, derivations & scope: see ``README.md`` in this directory.
"""

from rl_gym.algorithms.dp.policy_evaluation import IterativePolicyEvaluation
from rl_gym.algorithms.dp.policy_iteration import PolicyIteration
from rl_gym.algorithms.dp.value_iteration import ValueIteration

__all__ = ["IterativePolicyEvaluation", "PolicyIteration", "ValueIteration"]
