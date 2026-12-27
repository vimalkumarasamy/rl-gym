"""One-step Temporal-Difference prediction: TD(0) (Sutton & Barto Section 6.1).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.policies.tabular.value_table import TabularValueAgent


@ALGORITHMS.register("td0")
class TD0:
    """One-step TD(0) state-value prediction on ``TabularValueAgent``."""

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

        # Step 1: Bootstrapped target (0 at true MDP terminal; keep bootstrapping on truncation).
        bootstrap = 0.0 if batch.terminated else self.gamma * float(self.agent.v_table[next_s])

        # Step 2: TD error δ_t = R_{t+1} + γ V(S_{t+1}) - V(S_t).
        td_error = r + bootstrap - float(self.agent.v_table[s])

        # Step 3: Update V(S_t) <- V(S_t) + α δ_t.
        self.agent.v_table[s] += self.alpha * td_error
        return {"td_error": float(abs(td_error))}
