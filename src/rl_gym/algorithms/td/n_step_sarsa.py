"""Episodic n-Step SARSA (Sutton & Barto Section 7.2).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.policies.tabular.q_table import QTableAgent


@ALGORITHMS.register("n_step_sarsa")
class NStepSARSA:
    """Episodic n-step SARSA (consumes a full episode ``list[Transition]``)."""

    def __init__(
        self,
        agent: QTableAgent,
        n: int = 4,
        alpha: float = 0.2,
        gamma: float = 0.99,
    ) -> None:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}.")
        self.agent = agent
        self.n = int(n)
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def update(self, batch: list[Transition[int, int]]) -> MetricsDict:
        if not batch:
            return {"td_error": 0.0}

        t_end = len(batch)
        total_abs_err = 0.0
        updates = 0

        for t in range(t_end):
            # Step 1: Sum discounted rewards over the n-step window [t, min(t+n, T)).
            horizon = min(t + self.n, t_end)
            g = 0.0
            for idx in range(t, horizon):
                g += (self.gamma ** (idx - t)) * float(batch[idx].reward)

            # Step 2: Bootstrap if horizon did not end at a true terminal transition.
            if horizon < t_end:
                boot_s = int(batch[horizon].obs)
                boot_a = int(batch[horizon].action)
                g += (self.gamma**self.n) * float(self.agent.q_table[boot_s, boot_a])
            elif not batch[-1].terminated:
                boot_s = int(batch[-1].next_obs)
                g += (self.gamma ** (t_end - t)) * float(np.max(self.agent.q_table[boot_s]))

            # Step 3: Update Q(S_t, A_t) <- Q(S_t, A_t) + α [G_{t:t+n} - Q(S_t, A_t)].
            s = int(batch[t].obs)
            a = int(batch[t].action)
            err = g - float(self.agent.q_table[s, a])
            self.agent.q_table[s, a] += self.alpha * err
            self.agent.action_counts[s, a] += 1
            total_abs_err += abs(err)
            updates += 1

        return {"td_error": float(total_abs_err / max(1, updates)), "updates": float(updates)}
