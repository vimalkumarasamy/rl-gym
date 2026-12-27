"""Multi-armed bandit update rules: ε-greedy, UCB, and Gradient Bandit."""

from __future__ import annotations

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.policies.tabular.preferences import TabularPreferenceAgent
from rl_gym.policies.tabular.q_table import QTableAgent


@ALGORITHMS.register("bandit_epsilon_greedy")
class EpsilonGreedyBandit:
    """Action-value bandit update (sample-average when alpha=None, else constant step-size)."""

    def __init__(self, agent: QTableAgent, alpha: float | None = None) -> None:
        self.agent = agent
        self.alpha = alpha

    def update(self, batch: Transition[int, int]) -> MetricsDict:
        s = int(batch.obs)
        a = int(batch.action)
        r = float(batch.reward)

        self.agent.action_counts[s, a] += 1
        self.agent.total_steps += 1
        n = self.agent.action_counts[s, a]
        step_size = (1.0 / n) if self.alpha is None else float(self.alpha)

        error = r - self.agent.q_table[s, a]
        self.agent.q_table[s, a] += step_size * error
        return {
            "td_error": float(abs(error)),
            "is_optimal": float(batch.info.get("is_optimal", 0.0)),
        }


@ALGORITHMS.register("bandit_ucb")
class UCBBandit(EpsilonGreedyBandit):
    """Upper-Confidence-Bound bandit update (pair with QTableAgent(exploration='ucb'))."""

    def __init__(self, agent: QTableAgent, alpha: float | None = None) -> None:
        if agent.exploration != "ucb":
            agent.exploration = "ucb"
        super().__init__(agent=agent, alpha=alpha)


@ALGORITHMS.register("bandit_gradient")
class GradientBandit:
    """Preference-based Gradient Bandit update with optional average-reward baseline."""

    def __init__(
        self,
        agent: TabularPreferenceAgent,
        alpha: float = 0.1,
        use_baseline: bool = True,
    ) -> None:
        self.agent = agent
        self.alpha = float(alpha)
        self.use_baseline = use_baseline

    def update(self, batch: Transition[int, int]) -> MetricsDict:
        a = int(batch.action)
        r = float(batch.reward)

        probs = self.agent.action_probs()
        baseline = self.agent.baseline if self.use_baseline else 0.0
        advantage = r - baseline

        self.agent.preferences -= self.alpha * advantage * probs
        self.agent.preferences[a] += self.alpha * advantage

        self.agent.total_steps += 1
        if self.use_baseline:
            self.agent.baseline += advantage / self.agent.total_steps

        return {
            "baseline": float(self.agent.baseline),
            "is_optimal": float(batch.info.get("is_optimal", 0.0)),
        }
