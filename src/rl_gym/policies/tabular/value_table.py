"""Tabular state-value V(s) and explicit stochastic policy π(a|s) agent."""

from __future__ import annotations

from typing import Any

import numpy as np

from rl_gym.core.registry import AGENTS
from rl_gym.core.types import PolicyOutput
from rl_gym.policies.tabular.q_table import random_argmax


@AGENTS.register("tabular_value")
class TabularValueAgent:
    """Stores V(s) and explicit policy matrix π(a|s) for DP, MC prediction, and TD(0)."""

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        initial_value: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.num_states = num_states
        self.num_actions = num_actions
        self.v_table = np.full(num_states, float(initial_value), dtype=np.float64)
        self.policy = np.full((num_states, num_actions), 1.0 / num_actions, dtype=np.float64)
        self._rng = np.random.default_rng(seed)
        self.device = "cpu"

    def act(
        self,
        obs: int,
        *,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> PolicyOutput[int]:
        state = int(obs)
        probs = self.policy[state]
        if deterministic:
            action = random_argmax(probs, self._rng)
        else:
            action = int(self._rng.choice(self.num_actions, p=probs))
        return PolicyOutput(
            action=action,
            log_prob=float(np.log(max(probs[action], 1e-12))),
            value=float(self.v_table[state]),
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "v_table": self.v_table.copy(),
            "policy": self.policy.copy(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.v_table = np.array(state["v_table"], dtype=np.float64, copy=True)
        self.policy = np.array(state["policy"], dtype=np.float64, copy=True)

    def to(self, device: str) -> TabularValueAgent:
        self.device = "cpu"
        return self
