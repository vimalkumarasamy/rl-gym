"""Tabular Q-table agent with tie-breaking, ε-greedy, UCB, and softmax policies."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from rl_gym.core.registry import AGENTS
from rl_gym.core.types import PolicyOutput

ExplorationMode = Literal["epsilon_greedy", "greedy", "ucb", "softmax"]


def random_argmax(values: np.ndarray, rng: np.random.Generator) -> int:
    """Break ties uniformly at random (critical for bandits and tabular control)."""
    max_val = np.max(values)
    ties = np.flatnonzero(np.isclose(values, max_val, rtol=1e-12, atol=1e-12))
    return int(rng.choice(ties))


@AGENTS.register("q_table")
class QTableAgent:
    """Tabular action-value agent implementing the Agent[int, int] protocol."""

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        initial_value: float = 0.0,
        epsilon: float = 0.1,
        epsilon_min: float = 0.0,
        epsilon_decay: float = 1.0,
        exploration: ExplorationMode = "epsilon_greedy",
        ucb_c: float = 2.0,
        temperature: float = 1.0,
        seed: int | None = None,
    ) -> None:
        self.num_states = num_states
        self.num_actions = num_actions
        self.q_table = np.full((num_states, num_actions), float(initial_value), dtype=np.float64)
        self.action_counts = np.zeros((num_states, num_actions), dtype=np.int64)
        self.total_steps = 0

        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.exploration: ExplorationMode = exploration
        self.ucb_c = float(ucb_c)
        self.temperature = float(temperature)
        self._rng = np.random.default_rng(seed)
        self.device = "cpu"

    def decay_epsilon(self) -> float:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def action_probs(self, obs: int) -> np.ndarray:
        """Return exact action probability distribution under the current policy."""
        q_row = self.q_table[obs]
        if self.exploration == "greedy":
            probs = np.zeros(self.num_actions, dtype=np.float64)
            max_val = np.max(q_row)
            ties = np.isclose(q_row, max_val, rtol=1e-12, atol=1e-12)
            probs[ties] = 1.0 / np.sum(ties)
            return probs

        if self.exploration == "softmax":
            logits = (q_row - np.max(q_row)) / max(self.temperature, 1e-8)
            exp_l = np.exp(logits)
            return exp_l / np.sum(exp_l)

        # Default ε-greedy (with uniform tie-splitting over optimal actions)
        probs = np.full(self.num_actions, self.epsilon / self.num_actions, dtype=np.float64)
        max_val = np.max(q_row)
        ties = np.isclose(q_row, max_val, rtol=1e-12, atol=1e-12)
        probs[ties] += (1.0 - self.epsilon) / np.sum(ties)
        return probs

    def act(
        self,
        obs: int,
        *,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> PolicyOutput[int]:
        state = int(obs)
        q_row = self.q_table[state]

        if deterministic or self.exploration == "greedy":
            action = random_argmax(q_row, self._rng)
            log_prob = 0.0
        elif self.exploration == "ucb":
            counts = self.action_counts[state]
            unvisited = np.flatnonzero(counts == 0)
            if len(unvisited) > 0:
                action = int(self._rng.choice(unvisited))
            else:
                t = max(1, int(np.sum(counts)))
                bonus = self.ucb_c * np.sqrt(np.log(t) / counts)
                action = random_argmax(q_row + bonus, self._rng)
            log_prob = 0.0
        elif self.exploration == "softmax":
            probs = self.action_probs(state)
            action = int(self._rng.choice(self.num_actions, p=probs))
            log_prob = float(np.log(max(probs[action], 1e-12)))
        else:
            probs = self.action_probs(state)
            if self._rng.random() < self.epsilon:
                action = int(self._rng.integers(self.num_actions))
            else:
                action = random_argmax(q_row, self._rng)
            log_prob = float(np.log(max(probs[action], 1e-12)))

        value = float(np.max(q_row))
        return PolicyOutput(action=action, log_prob=log_prob, value=value)

    def state_dict(self) -> dict[str, Any]:
        return {
            "q_table": self.q_table.copy(),
            "action_counts": self.action_counts.copy(),
            "total_steps": self.total_steps,
            "epsilon": self.epsilon,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.q_table = np.array(state["q_table"], dtype=np.float64, copy=True)
        self.action_counts = np.array(state["action_counts"], dtype=np.int64, copy=True)
        self.total_steps = int(state.get("total_steps", 0))
        self.epsilon = float(state.get("epsilon", self.epsilon))

    def to(self, device: str) -> QTableAgent:
        self.device = "cpu"  # Tabular NumPy float64 always stays on CPU
        return self
