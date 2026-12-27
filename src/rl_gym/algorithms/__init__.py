"""Algorithms package (auto-registers Phase 1 algorithms)."""

from rl_gym.algorithms.bandits import EpsilonGreedyBandit, GradientBandit, UCBBandit
from rl_gym.algorithms.dp import IterativePolicyEvaluation, PolicyIteration, ValueIteration
from rl_gym.algorithms.mc import FirstVisitMCPrediction, MCControl, OffPolicyMC
from rl_gym.algorithms.td import SARSA, TD0, DynaQ, ExpectedSARSA, NStepSARSA, QLearning

__all__ = [
    "SARSA",
    "TD0",
    "DynaQ",
    "EpsilonGreedyBandit",
    "ExpectedSARSA",
    "FirstVisitMCPrediction",
    "GradientBandit",
    "IterativePolicyEvaluation",
    "MCControl",
    "NStepSARSA",
    "OffPolicyMC",
    "PolicyIteration",
    "QLearning",
    "UCBBandit",
    "ValueIteration",
]
