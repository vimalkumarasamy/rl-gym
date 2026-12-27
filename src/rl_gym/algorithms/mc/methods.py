"""Monte Carlo prediction & control algorithms (U of A Course 2)."""

from __future__ import annotations

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.policies.tabular.q_table import QTableAgent
from rl_gym.policies.tabular.value_table import TabularValueAgent


@ALGORITHMS.register("mc_prediction")
class FirstVisitMCPrediction:
    """First-visit Monte Carlo prediction updating TabularValueAgent.v_table."""

    def __init__(self, agent: TabularValueAgent, gamma: float = 0.99) -> None:
        self.agent = agent
        self.gamma = float(gamma)
        self.counts = np.zeros(agent.num_states, dtype=np.int64)

    def update(self, batch: list[Transition[int, int]]) -> MetricsDict:
        if not batch:
            return {"mc_updates": 0.0}

        states = [int(t.obs) for t in batch]
        first_visit_idx: dict[int, int] = {}
        for idx, s in enumerate(states):
            first_visit_idx.setdefault(s, idx)

        g = 0.0
        updates = 0
        mean_abs_err = 0.0
        for t in range(len(batch) - 1, -1, -1):
            g = self.gamma * g + float(batch[t].reward)
            s = states[t]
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


@ALGORITHMS.register("mc_control")
class MCControl:
    """On-policy first-visit ε-soft Monte Carlo control."""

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

        first_visit_idx: dict[tuple[int, int], int] = {}
        for idx, tr in enumerate(batch):
            key = (int(tr.obs), int(tr.action))
            first_visit_idx.setdefault(key, idx)

        g = 0.0
        updates = 0
        mean_abs_err = 0.0
        for t in range(len(batch) - 1, -1, -1):
            tr = batch[t]
            g = self.gamma * g + float(tr.reward)
            key = (int(tr.obs), int(tr.action))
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


@ALGORITHMS.register("off_policy_mc")
class OffPolicyMC:
    """Off-policy MC control via weighted importance sampling (Sutton & Barto 5.7)."""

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
        for t in range(len(batch) - 1, -1, -1):
            tr = batch[t]
            s, a = int(tr.obs), int(tr.action)
            g = self.gamma * g + float(tr.reward)

            self.c_table[s, a] += w
            if self.c_table[s, a] > 0.0:
                self.agent.q_table[s, a] += (w / self.c_table[s, a]) * (
                    g - self.agent.q_table[s, a]
                )
            updates += 1

            # Greedy target policy π: stop backtracking if action is not greedy.
            greedy_action = int(np.argmax(self.agent.q_table[s]))
            if a != greedy_action:
                break

            if tr.log_prob is not None:
                b_prob = max(float(np.exp(float(tr.log_prob))), 1e-12)
            else:
                b_prob = max(float(self.agent.action_probs(s)[a]), 1e-12)
            w /= b_prob

        return {"mc_updates": float(updates), "final_weight": float(min(w, 1e6))}
