"""Value Iteration (Sutton & Barto Section 4.4).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

import numpy as np

from rl_gym.algorithms.dp.bellman import action_value, greedy_policy_from_v
from rl_gym.core.protocols import DiscreteMDPAdapter
from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict
from rl_gym.policies.tabular.value_table import TabularValueAgent


@ALGORITHMS.register("value_iteration")
class ValueIteration:
    """Applies the Bellman optimality operator directly until convergence.

    Requires a ``DiscreteMDPAdapter`` exposing ``env.transitions`` (P[s][a]).
    Example config: ``configs/phase1/dp_frozenlake.yaml``.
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
            raise ValueError("ValueIteration requires an env with exact `transitions`.")

        # Step 1: Repeat Bellman optimality sweeps V(s) <- max_a q_V(s, a) until Δ < θ.
        sweeps = 0
        delta = 0.0
        for step in range(1, self.max_sweeps + 1):
            sweeps = step
            delta = 0.0
            for s in range(env.num_states):
                old_v = float(self.agent.v_table[s])
                best_q = max(
                    action_value(env.transitions, self.agent.v_table, s, a, self.gamma)
                    for a in range(env.num_actions)
                )
                self.agent.v_table[s] = best_q
                delta = max(delta, abs(old_v - best_q))
            if delta < self.theta:
                break

        # Step 2: Extract deterministic (tie-split) greedy optimal policy π*.
        self.agent.policy = greedy_policy_from_v(
            env.transitions,
            self.agent.v_table,
            env.num_states,
            env.num_actions,
            self.gamma,
        )
        return {
            "sweeps": float(sweeps),
            "max_delta": float(delta),
            "mean_value": float(np.mean(self.agent.v_table)),
        }
