"""Linear Semi-Gradient Q-Learning control.

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.policies.linear.agents import LinearQAgent


@ALGORITHMS.register("semi_gradient_q_learning")
class SemiGradientQLearning:
    """Linear off-policy semi-gradient Q-learning control.

    Note: combines function approximation, bootstrapping, and off-policy updates
    (the Deadly Triad — see ./README.md).
    """

    def __init__(
        self,
        agent: LinearQAgent,
        alpha: float = 0.1,
        gamma: float = 0.99,
    ) -> None:
        self.agent = agent
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def update(self, batch: Transition[np.ndarray, int]) -> MetricsDict:
        # Step 1: Evaluate q̂(S_t, A_t, w) and off-policy bootstrap γ · max_a q̂(S_{t+1}, a, w).
        q_sa = self.agent.q_value(batch.obs, int(batch.action))
        if batch.terminated:
            bootstrap = 0.0
        else:
            bootstrap = self.gamma * float(np.max(self.agent.q_values(batch.next_obs)))

        # Step 2: Compute TD error δ_t.
        delta = float(batch.reward) + bootstrap - q_sa

        # Step 3: Semi-gradient update w_{A_t} <- w_{A_t} + α_eff · δ_t · φ(S_t).
        self.agent.apply_update(batch.obs, int(batch.action), self.alpha, delta)
        return {"td_error": float(abs(delta)), "q_value": float(q_sa)}
