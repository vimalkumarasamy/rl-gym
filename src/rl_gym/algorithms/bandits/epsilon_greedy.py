"""ε-Greedy Bandit update rule.

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.policies.tabular.q_table import QTableAgent


@ALGORITHMS.register("bandit_epsilon_greedy")
class EpsilonGreedyBandit:
    """Action-value bandit update (sample-average when alpha=None, else constant step-size).

    Pair with ``QTableAgent(num_states=1, exploration="epsilon_greedy")``.
    Example config: ``configs/phase1/bandit_10arm.yaml``.
    """

    def __init__(self, agent: QTableAgent, alpha: float | None = None) -> None:
        self.agent = agent
        self.alpha = alpha

    def update(self, batch: Transition[int, int]) -> MetricsDict:
        s = int(batch.obs)
        a = int(batch.action)
        r = float(batch.reward)

        # Step 1: Increment arm pull count N(a) and total step counter t.
        self.agent.action_counts[s, a] += 1
        self.agent.total_steps += 1
        n = self.agent.action_counts[s, a]

        # Step 2: Select step size η_t = 1 / N(a) (stationary) or constant α (non-stationary).
        step_size = (1.0 / n) if self.alpha is None else float(self.alpha)

        # Step 3: Incremental update Q_{t+1}(a) <- Q_t(a) + η_t [R_t - Q_t(a)].
        error = r - self.agent.q_table[s, a]
        self.agent.q_table[s, a] += step_size * error
        return {
            "td_error": float(abs(error)),
            "is_optimal": float(batch.info.get("is_optimal", 0.0)),
        }
