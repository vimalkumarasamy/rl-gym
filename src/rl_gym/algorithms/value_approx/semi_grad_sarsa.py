"""Linear Episodic Semi-Gradient SARSA control (Sutton & Barto Section 10.1).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.policies.linear.agents import LinearQAgent


@ALGORITHMS.register("semi_gradient_sarsa")
class SemiGradientSARSA:
    """Linear episodic semi-gradient SARSA control (requires ``info['next_action']``).

    Example config: ``configs/value_approx/semi_grad_sarsa_mountaincar.yaml``.
    """

    def __init__(
        self,
        agent: LinearQAgent,
        alpha: float = 0.1,
        gamma: float = 1.0,
    ) -> None:
        self.agent = agent
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def update(self, batch: Transition[np.ndarray, int]) -> MetricsDict:
        # Step 1: Evaluate q̂(S_t, A_t, w) and on-policy bootstrap γ · q̂(S_{t+1}, A_{t+1}, w).
        q_sa = self.agent.q_value(batch.obs, int(batch.action))
        if batch.terminated:
            bootstrap = 0.0
        else:
            next_a = int(batch.info["next_action"])
            bootstrap = self.gamma * self.agent.q_value(batch.next_obs, next_a)

        # Step 2: Compute TD error δ_t (treating bootstrap target as constant).
        delta = float(batch.reward) + bootstrap - q_sa

        # Step 3: Semi-gradient update w_{A_t} <- w_{A_t} + α_eff · δ_t · φ(S_t).
        self.agent.apply_update(batch.obs, int(batch.action), self.alpha, delta)
        return {"td_error": float(abs(delta)), "q_value": float(q_sa)}
