"""Monte Carlo prediction and control algorithms.

Math notations, derivations & scope: see ``README.md`` in this directory.
"""

from rl_gym.algorithms.mc.epsilon_soft_control import MCControl
from rl_gym.algorithms.mc.first_visit_prediction import FirstVisitMCPrediction
from rl_gym.algorithms.mc.off_policy_wis import OffPolicyMC

__all__ = ["FirstVisitMCPrediction", "MCControl", "OffPolicyMC"]
