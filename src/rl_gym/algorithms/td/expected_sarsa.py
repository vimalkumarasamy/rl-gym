"""Expected SARSA (Sutton & Barto Section 6.6).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.policies.tabular.q_table import QTableAgent


@ALGORITHMS.register("expected_sarsa")
class ExpectedSARSA:
    """Expected SARSA using exact expectation under ``agent.action_probs(next_obs)``."""

    def __init__(
        self,
        agent: QTableAgent,
        alpha: float = 0.5,
        gamma: float = 0.99,
    ) -> None:
        self.agent = agent
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def update(self, batch: Transition[int, int]) -> MetricsDict:
        s = int(batch.obs)
        a = int(batch.action)
        next_s = int(batch.next_obs)
        r = float(batch.reward)

        # Step 1: Exact expectation bootstrap γ · sum_a π(a | S_{t+1}) Q(S_{t+1}, a).
        if batch.terminated:
            bootstrap = 0.0
        else:
            probs = self.agent.action_probs(next_s)
            expected_q = float(np.dot(probs, self.agent.q_table[next_s]))
            bootstrap = self.gamma * expected_q

        # Step 2: TD error δ_t = R_{t+1} + γ Q̄(S_{t+1}) - Q(S_t, A_t).
        td_error = r + bootstrap - float(self.agent.q_table[s, a])

        # Step 3: Update Q(S_t, A_t) <- Q(S_t, A_t) + α δ_t.
        self.agent.q_table[s, a] += self.alpha * td_error
        self.agent.action_counts[s, a] += 1
        return {"td_error": float(abs(td_error))}
