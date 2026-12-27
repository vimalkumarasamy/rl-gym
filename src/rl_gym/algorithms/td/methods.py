"""Temporal-Difference learning, n-step SARSA, and Dyna-Q (U of A Course 2)."""

from __future__ import annotations

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.data.model_buffer import TabularModelBuffer
from rl_gym.policies.tabular.q_table import QTableAgent
from rl_gym.policies.tabular.value_table import TabularValueAgent


@ALGORITHMS.register("td0")
class TD0:
    """One-step TD(0) state-value prediction on TabularValueAgent."""

    def __init__(
        self,
        agent: TabularValueAgent,
        alpha: float = 0.1,
        gamma: float = 0.99,
    ) -> None:
        self.agent = agent
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def update(self, batch: Transition[int, int]) -> MetricsDict:
        s = int(batch.obs)
        next_s = int(batch.next_obs)
        r = float(batch.reward)
        bootstrap = 0.0 if batch.terminated else self.gamma * float(self.agent.v_table[next_s])
        td_error = r + bootstrap - float(self.agent.v_table[s])
        self.agent.v_table[s] += self.alpha * td_error
        return {"td_error": float(abs(td_error))}


@ALGORITHMS.register("sarsa")
class SARSA:
    """On-policy SARSA control (requires next_action in transition.info['next_action'])."""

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

        if batch.terminated:
            bootstrap = 0.0
        else:
            next_a = int(batch.info["next_action"])
            bootstrap = self.gamma * float(self.agent.q_table[next_s, next_a])

        td_error = r + bootstrap - float(self.agent.q_table[s, a])
        self.agent.q_table[s, a] += self.alpha * td_error
        self.agent.action_counts[s, a] += 1
        return {"td_error": float(abs(td_error))}


@ALGORITHMS.register("q_learning")
class QLearning:
    """Off-policy Q-learning control."""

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

        bootstrap = (
            0.0 if batch.terminated else self.gamma * float(np.max(self.agent.q_table[next_s]))
        )
        td_error = r + bootstrap - float(self.agent.q_table[s, a])
        self.agent.q_table[s, a] += self.alpha * td_error
        self.agent.action_counts[s, a] += 1
        return {"td_error": float(abs(td_error))}


@ALGORITHMS.register("expected_sarsa")
class ExpectedSARSA:
    """Expected SARSA using exact expectation under agent.action_probs(next_obs)."""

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

        if batch.terminated:
            bootstrap = 0.0
        else:
            probs = self.agent.action_probs(next_s)
            expected_q = float(np.dot(probs, self.agent.q_table[next_s]))
            bootstrap = self.gamma * expected_q

        td_error = r + bootstrap - float(self.agent.q_table[s, a])
        self.agent.q_table[s, a] += self.alpha * td_error
        self.agent.action_counts[s, a] += 1
        return {"td_error": float(abs(td_error))}


@ALGORITHMS.register("n_step_sarsa")
class NStepSARSA:
    """Episodic n-step SARSA (consumes a full episode list[Transition])."""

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
            horizon = min(t + self.n, t_end)
            g = 0.0
            for idx in range(t, horizon):
                g += (self.gamma ** (idx - t)) * float(batch[idx].reward)

            # Bootstrap when horizon did not end at a true terminal transition.
            if horizon < t_end:
                boot_s = int(batch[horizon].obs)
                boot_a = int(batch[horizon].action)
                g += (self.gamma**self.n) * float(self.agent.q_table[boot_s, boot_a])
            elif not batch[-1].terminated:
                boot_s = int(batch[-1].next_obs)
                g += (self.gamma ** (t_end - t)) * float(np.max(self.agent.q_table[boot_s]))

            s = int(batch[t].obs)
            a = int(batch[t].action)
            err = g - float(self.agent.q_table[s, a])
            self.agent.q_table[s, a] += self.alpha * err
            self.agent.action_counts[s, a] += 1
            total_abs_err += abs(err)
            updates += 1

        return {"td_error": float(total_abs_err / max(1, updates)), "updates": float(updates)}


@ALGORITHMS.register("dyna_q")
class DynaQ:
    """Tabular Dyna-Q: direct Q-learning update + n planning updates from learned model."""

    def __init__(
        self,
        agent: QTableAgent,
        buffer: TabularModelBuffer | None = None,
        alpha: float = 0.1,
        gamma: float = 0.95,
        planning_steps: int = 50,
    ) -> None:
        self.agent = agent
        self.model = buffer if buffer is not None else TabularModelBuffer()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.planning_steps = int(planning_steps)
        self._q_learning = QLearning(agent=agent, alpha=alpha, gamma=gamma)

    def update(self, batch: Transition[int, int]) -> MetricsDict:
        metrics = self._q_learning.update(batch)
        self.model.add(batch)

        if self.planning_steps > 0 and len(self.model) > 0:
            sim_transitions = self.model.sample(self.planning_steps)
            for sim_tr in sim_transitions:
                self._q_learning.update(sim_tr)

        metrics["model_size"] = float(len(self.model))
        metrics["planning_steps"] = float(self.planning_steps)
        return metrics
