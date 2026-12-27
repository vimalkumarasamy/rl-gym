"""On-policy TD control: SARSA (Sutton & Barto Section 6.4).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.policies.tabular.q_table import QTableAgent


@ALGORITHMS.register("sarsa")
class SARSA:
    """On-policy SARSA control (requires ``transition.info['next_action']``).

    Example config: ``configs/phase1/td_cliffwalking.yaml``
    (with ``--override algorithm.name=sarsa``).
    """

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

        # Step 1: On-policy bootstrap using the actual next action A_{t+1}.
        if batch.terminated:
            bootstrap = 0.0
        else:
            next_a = int(batch.info["next_action"])
            bootstrap = self.gamma * float(self.agent.q_table[next_s, next_a])

        # Step 2: TD error δ_t = R_{t+1} + γ Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t).
        td_error = r + bootstrap - float(self.agent.q_table[s, a])

        # Step 3: Update Q(S_t, A_t) <- Q(S_t, A_t) + α δ_t.
        self.agent.q_table[s, a] += self.alpha * td_error
        self.agent.action_counts[s, a] += 1
        return {"td_error": float(abs(td_error))}
