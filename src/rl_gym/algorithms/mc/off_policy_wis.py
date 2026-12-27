"""Off-Policy Monte Carlo Control with Weighted Importance Sampling (Sutton & Barto 5.7).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.policies.tabular.q_table import QTableAgent


@ALGORITHMS.register("off_policy_mc")
class OffPolicyMC:
    """Off-policy MC control learning greedy target π from exploratory behavior policy b."""

    def __init__(self, agent: QTableAgent, gamma: float = 0.99) -> None:
        self.agent = agent
        self.gamma = float(gamma)
        self.c_table = np.zeros((agent.num_states, agent.num_actions), dtype=np.float64)

    def update(self, batch: list[Transition[int, int]]) -> MetricsDict:
        if not batch:
            return {"mc_updates": 0.0}

        g = 0.0
        w = 1.0
        updates = 0
        # Walk backward from episode end with importance sampling weight W = 1.
        for t in range(len(batch) - 1, -1, -1):
            tr = batch[t]
            s, a = int(tr.obs), int(tr.action)
            g = self.gamma * g + float(tr.reward)

            # Step 1: Accumulate cumulative weight C(s, a) <- C(s, a) + W.
            self.c_table[s, a] += w

            # Step 2: Weighted IS update Q(s, a) <- Q(s, a) + (W / C(s, a)) [G_t - Q(s, a)].
            if self.c_table[s, a] > 0.0:
                self.agent.q_table[s, a] += (w / self.c_table[s, a]) * (
                    g - self.agent.q_table[s, a]
                )
            updates += 1

            # Step 3: Greedy target policy π — stop backtracking if action is not greedy.
            greedy_action = int(np.argmax(self.agent.q_table[s]))
            if a != greedy_action:
                break

            # Step 4: Scale importance ratio W <- W / b(A_t | S_t).
            if tr.log_prob is not None:
                b_prob = max(float(np.exp(float(tr.log_prob))), 1e-12)
            else:
                b_prob = max(float(self.agent.action_probs(s)[a]), 1e-12)
            w /= b_prob

        return {"mc_updates": float(updates), "final_weight": float(min(w, 1e6))}
