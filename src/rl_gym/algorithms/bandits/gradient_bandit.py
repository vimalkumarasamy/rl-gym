"""Gradient Bandit preference-learning update rule.

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.policies.tabular.preferences import TabularPreferenceAgent


@ALGORITHMS.register("bandit_gradient")
class GradientBandit:
    """Preference-based Gradient Bandit update with optional average-reward baseline.

    Pair with ``TabularPreferenceAgent(num_states=1)``.
    """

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

        # Step 1: Compute softmax policy probabilities π_t(·) from preferences H_t(·).
        probs = self.agent.action_probs()

        # Step 2: Center reward around running average baseline R̄_t (0 if disabled).
        baseline = self.agent.baseline if self.use_baseline else 0.0
        advantage = r - baseline

        # Step 3: Stochastic gradient ascent on all preferences H_t:
        #   non-selected: H(b) <- H(b) - α (R - R̄) π(b)
        #   selected:     H(a) <- H(a) + α (R - R̄) (1 - π(a))
        self.agent.preferences -= self.alpha * advantage * probs
        self.agent.preferences[a] += self.alpha * advantage

        # Step 4: Update running average reward baseline R̄_{t+1} <- R̄_t + (R_t - R̄_t) / t.
        self.agent.total_steps += 1
        if self.use_baseline:
            self.agent.baseline += advantage / self.agent.total_steps

        return {
            "baseline": float(self.agent.baseline),
            "is_optimal": float(batch.info.get("is_optimal", 0.0)),
        }
