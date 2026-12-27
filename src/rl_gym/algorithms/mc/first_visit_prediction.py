"""First-Visit Monte Carlo Prediction (Sutton & Barto Section 5.1).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.policies.tabular.value_table import TabularValueAgent


@ALGORITHMS.register("mc_prediction")
class FirstVisitMCPrediction:
    """First-visit Monte Carlo prediction updating ``TabularValueAgent.v_table``."""

    def __init__(self, agent: TabularValueAgent, gamma: float = 0.99) -> None:
        self.agent = agent
        self.gamma = float(gamma)
        self.counts = np.zeros(agent.num_states, dtype=np.int64)

    def update(self, batch: list[Transition[int, int]]) -> MetricsDict:
        if not batch:
            return {"mc_updates": 0.0}

        # Step 1: Record the first index at which each state appears in the episode.
        states = [int(t.obs) for t in batch]
        first_visit_idx: dict[int, int] = {}
        for idx, s in enumerate(states):
            first_visit_idx.setdefault(s, idx)

        # Step 2: Walk backward accumulating discounted return G_t = R_{t+1} + γ G_{t+1}.
        g = 0.0
        updates = 0
        mean_abs_err = 0.0
        for t in range(len(batch) - 1, -1, -1):
            g = self.gamma * g + float(batch[t].reward)
            s = states[t]
            # Step 3: On first visit, apply incremental sample-average update toward G_t.
            if first_visit_idx[s] == t:
                self.counts[s] += 1
                err = g - self.agent.v_table[s]
                self.agent.v_table[s] += err / self.counts[s]
                mean_abs_err += abs(err)
                updates += 1

        return {
            "mc_updates": float(updates),
            "mean_abs_error": float(mean_abs_err / max(1, updates)),
        }
