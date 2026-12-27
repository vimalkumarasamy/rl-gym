"""Linear Semi-Gradient TD(0) prediction (Sutton & Barto Section 9.3).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.policies.linear.agents import LinearValueAgent


@ALGORITHMS.register("semi_gradient_td0")
class SemiGradientTD0:
    """Linear semi-gradient TD(0) prediction: w <- w + α · δ · φ(s)."""

    def __init__(
        self,
        agent: LinearValueAgent,
        alpha: float = 0.05,
        gamma: float = 0.99,
    ) -> None:
        self.agent = agent
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def update(self, batch: Transition[np.ndarray, Any]) -> MetricsDict:
        # Step 1: Evaluate current estimate v̂(S_t, w) and bootstrapped target.
        v_s = self.agent.value(batch.obs)
        bootstrap = 0.0 if batch.terminated else self.gamma * self.agent.value(batch.next_obs)

        # Step 2: Compute semi-gradient TD error δ_t (target treated as constant w.r.t. ∇_w).
        delta = float(batch.reward) + bootstrap - v_s

        # Step 3: Semi-gradient update w <- w + α_eff · δ_t · φ(S_t).
        from rl_gym.policies.linear.features import TileCoder

        if isinstance(self.agent.featurizer, TileCoder):
            idx = self.agent.featurizer.active_indices(batch.obs)
            step = self.alpha / self.agent.featurizer.num_tilings
            self.agent.weights[idx] += step * delta
        else:
            phi = self.agent.features(batch.obs)
            self.agent.weights += self.alpha * delta * phi

        return {"td_error": float(abs(delta)), "value": float(v_s)}
