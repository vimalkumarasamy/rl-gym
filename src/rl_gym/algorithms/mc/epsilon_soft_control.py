"""On-Policy First-Visit ε-Soft Monte Carlo Control (Sutton & Barto Section 5.4).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.policies.tabular.q_table import QTableAgent


@ALGORITHMS.register("mc_control")
class MCControl:
    """On-policy first-visit ε-soft Monte Carlo control updating ``QTableAgent.q_table``."""

    def __init__(
        self,
        agent: QTableAgent,
        gamma: float = 0.99,
        alpha: float | None = None,
    ) -> None:
        self.agent = agent
        self.gamma = float(gamma)
        self.alpha = alpha

    def update(self, batch: list[Transition[int, int]]) -> MetricsDict:
        if not batch:
            return {"mc_updates": 0.0}

        # Step 1: Record the first visit index for each (state, action) pair in the episode.
        first_visit_idx: dict[tuple[int, int], int] = {}
        for idx, tr in enumerate(batch):
            key = (int(tr.obs), int(tr.action))
            first_visit_idx.setdefault(key, idx)

        # Step 2: Walk backward accumulating discounted return G_t = R_{t+1} + γ G_{t+1}.
        g = 0.0
        updates = 0
        mean_abs_err = 0.0
        for t in range(len(batch) - 1, -1, -1):
            tr = batch[t]
            g = self.gamma * g + float(tr.reward)
            key = (int(tr.obs), int(tr.action))
            # Step 3: On first visit, update Q(s, a) <- Q(s, a) + η [G_t - Q(s, a)].
            if first_visit_idx[key] == t:
                s, a = key
                self.agent.action_counts[s, a] += 1
                step_size = (
                    1.0 / self.agent.action_counts[s, a]
                    if self.alpha is None
                    else float(self.alpha)
                )
                err = g - self.agent.q_table[s, a]
                self.agent.q_table[s, a] += step_size * err
                mean_abs_err += abs(err)
                updates += 1

        return {
            "mc_updates": float(updates),
            "mean_abs_error": float(mean_abs_err / max(1, updates)),
        }
