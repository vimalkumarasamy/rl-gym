"""Tabular Dyna-Q: integrated learning and planning (Sutton & Barto Section 8.2).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

from rl_gym.algorithms.td.q_learning import QLearning
from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.data.model_buffer import TabularModelBuffer
from rl_gym.policies.tabular.q_table import QTableAgent


@ALGORITHMS.register("dyna_q")
class DynaQ:
    """Direct Q-learning update + ``planning_steps`` simulated updates from a learned model.

    Example config: ``configs/phase1/dyna_maze.yaml``.
    """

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
        # Step 1: Direct RL — Q-learning update on real transition (S, A, R, S').
        metrics = self._q_learning.update(batch)

        # Step 2: Model learning — store deterministic transition in TabularModelBuffer.
        self.model.add(batch)

        # Step 3: Planning — replay n random previously observed transitions through Q-learning.
        if self.planning_steps > 0 and len(self.model) > 0:
            sim_transitions = self.model.sample(self.planning_steps)
            for sim_tr in sim_transitions:
                self._q_learning.update(sim_tr)

        metrics["model_size"] = float(len(self.model))
        metrics["planning_steps"] = float(self.planning_steps)
        return metrics
