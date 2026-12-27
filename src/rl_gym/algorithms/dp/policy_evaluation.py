"""Iterative Policy Evaluation (Sutton & Barto Section 4.1).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

import numpy as np

from rl_gym.algorithms.dp.bellman import evaluate_policy
from rl_gym.core.protocols import DiscreteMDPAdapter
from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict
from rl_gym.policies.tabular.value_table import TabularValueAgent


@ALGORITHMS.register("policy_evaluation")
class IterativePolicyEvaluation:
    """Evaluates a fixed policy π via exact Bellman expectation sweeps.

    Requires a ``DiscreteMDPAdapter`` exposing ``env.transitions`` (P[s][a]).
    """

    def __init__(
        self,
        agent: TabularValueAgent,
        gamma: float = 0.99,
        theta: float = 1e-8,
        max_sweeps: int = 10_000,
    ) -> None:
        self.agent = agent
        self.gamma = float(gamma)
        self.theta = float(theta)
        self.max_sweeps = max_sweeps

    def solve(self, env: DiscreteMDPAdapter) -> MetricsDict:
        if env.transitions is None:
            raise ValueError("IterativePolicyEvaluation requires an env with exact `transitions`.")

        # Run in-place Bellman expectation sweeps until Δ = max_s |V_new(s) - V_old(s)| < θ.
        sweeps, delta = evaluate_policy(
            env.transitions,
            self.agent.policy,
            self.agent.v_table,
            self.gamma,
            self.theta,
            self.max_sweeps,
        )
        return {
            "sweeps": float(sweeps),
            "max_delta": float(delta),
            "mean_value": float(np.mean(self.agent.v_table)),
        }
