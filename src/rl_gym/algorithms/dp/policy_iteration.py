"""Policy Iteration (Generalized Policy Iteration, Sutton & Barto Section 4.3).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

import numpy as np

from rl_gym.algorithms.dp.bellman import evaluate_policy, greedy_policy_from_v
from rl_gym.core.protocols import DiscreteMDPAdapter
from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict
from rl_gym.policies.tabular.value_table import TabularValueAgent


@ALGORITHMS.register("policy_iteration")
class PolicyIteration:
    """Alternates full iterative policy evaluation and greedy policy improvement.

    Requires a ``DiscreteMDPAdapter`` exposing ``env.transitions`` (P[s][a]).
    """

    def __init__(
        self,
        agent: TabularValueAgent,
        gamma: float = 0.99,
        theta: float = 1e-8,
        max_iterations: int = 1000,
        max_eval_sweeps: int = 10_000,
    ) -> None:
        self.agent = agent
        self.gamma = float(gamma)
        self.theta = float(theta)
        self.max_iterations = max_iterations
        self.max_eval_sweeps = max_eval_sweeps

    def solve(self, env: DiscreteMDPAdapter) -> MetricsDict:
        if env.transitions is None:
            raise ValueError("PolicyIteration requires an env with exact `transitions`.")

        total_sweeps = 0
        iters = 0
        delta = 0.0
        for step in range(1, self.max_iterations + 1):
            iters = step
            # Step 1: Policy Evaluation — solve V ≈ v_π for the current policy π.
            sweeps, delta = evaluate_policy(
                env.transitions,
                self.agent.policy,
                self.agent.v_table,
                self.gamma,
                self.theta,
                self.max_eval_sweeps,
            )
            total_sweeps += sweeps

            # Step 2: Policy Improvement — compute greedy π'(s) = argmax_a q_V(s, a).
            new_policy = greedy_policy_from_v(
                env.transitions,
                self.agent.v_table,
                env.num_states,
                env.num_actions,
                self.gamma,
            )

            # Step 3: Stop when policy is stable (π' == π ⇒ optimal π*).
            if np.allclose(new_policy, self.agent.policy, atol=1e-12):
                self.agent.policy = new_policy
                break
            self.agent.policy = new_policy

        return {
            "iterations": float(iters),
            "total_eval_sweeps": float(total_sweeps),
            "max_delta": float(delta),
            "mean_value": float(np.mean(self.agent.v_table)),
        }
