"""Algorithms package (auto-registers all algorithm families)."""

from rl_gym.algorithms.actor_critic import AdvantageActorCritic, OneStepActorCritic
from rl_gym.algorithms.bandits import EpsilonGreedyBandit, GradientBandit, UCBBandit
from rl_gym.algorithms.dp import IterativePolicyEvaluation, PolicyIteration, ValueIteration
from rl_gym.algorithms.dpo import DPO, PreferencePair
from rl_gym.algorithms.grpo import GRPO
from rl_gym.algorithms.mc import FirstVisitMCPrediction, MCControl, OffPolicyMC
from rl_gym.algorithms.policy_gradient import REINFORCE
from rl_gym.algorithms.ppo import PPO
from rl_gym.algorithms.td import SARSA, TD0, DynaQ, ExpectedSARSA, NStepSARSA, QLearning
from rl_gym.algorithms.value_approx import (
    DQN,
    SemiGradientQLearning,
    SemiGradientSARSA,
    SemiGradientTD0,
)

__all__ = [
    "DPO",
    "DQN",
    "GRPO",
    "PPO",
    "REINFORCE",
    "SARSA",
    "TD0",
    "AdvantageActorCritic",
    "DynaQ",
    "EpsilonGreedyBandit",
    "ExpectedSARSA",
    "FirstVisitMCPrediction",
    "GradientBandit",
    "IterativePolicyEvaluation",
    "MCControl",
    "NStepSARSA",
    "OffPolicyMC",
    "OneStepActorCritic",
    "PolicyIteration",
    "PreferencePair",
    "QLearning",
    "SemiGradientQLearning",
    "SemiGradientSARSA",
    "SemiGradientTD0",
    "UCBBandit",
    "ValueIteration",
]
