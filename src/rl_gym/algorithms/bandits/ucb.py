"""Upper-Confidence-Bound (UCB) Bandit update rule.

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

from rl_gym.algorithms.bandits.epsilon_greedy import EpsilonGreedyBandit
from rl_gym.core.registry import ALGORITHMS
from rl_gym.policies.tabular.q_table import QTableAgent


@ALGORITHMS.register("bandit_ucb")
class UCBBandit(EpsilonGreedyBandit):
    """Upper-Confidence-Bound bandit update (pair with ``QTableAgent(exploration="ucb")``).

    Reuses the exact incremental value update from ``EpsilonGreedyBandit`` while
    switching the agent's action selection rule to maximize Q_t(a) + c * sqrt(ln(t) / N_t(a)).
    """

    def __init__(self, agent: QTableAgent, alpha: float | None = None) -> None:
        if agent.exploration != "ucb":
            agent.exploration = "ucb"
        super().__init__(agent=agent, alpha=alpha)
