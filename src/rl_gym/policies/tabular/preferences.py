"""Tabular action-preference agent H(a) for Gradient Bandits."""

from __future__ import annotations

from typing import Any

import numpy as np

from rl_gym.core.registry import AGENTS
from rl_gym.core.types import PolicyOutput
from rl_gym.policies.tabular.q_table import random_argmax


@AGENTS.register("tabular_preference")
class TabularPreferenceAgent:
    """Softmax preference agent for multi-armed Gradient Bandits."""

    def __init__(
        self,
        num_states: int = 1,
        num_actions: int = 10,
        seed: int | None = None,
    ) -> None:
        self.num_states = num_states
        self.num_actions = num_actions
        self.preferences = np.zeros(num_actions, dtype=np.float64)
        self.baseline = 0.0
        self.total_steps = 0
        self._rng = np.random.default_rng(seed)
        self.device = "cpu"

    def action_probs(self) -> np.ndarray:
        shifted = self.preferences - np.max(self.preferences)
        exp_p = np.exp(shifted)
        return exp_p / np.sum(exp_p)

    def act(
        self,
        obs: int,
        *,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> PolicyOutput[int]:
        probs = self.action_probs()
        if deterministic:
            action = random_argmax(probs, self._rng)
        else:
            action = int(self._rng.choice(self.num_actions, p=probs))
        return PolicyOutput(
            action=action,
            log_prob=float(np.log(max(probs[action], 1e-12))),
            value=float(self.baseline),
            aux={"probs": probs},
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "preferences": self.preferences.copy(),
            "baseline": self.baseline,
            "total_steps": self.total_steps,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.preferences = np.array(state["preferences"], dtype=np.float64, copy=True)
        self.baseline = float(state.get("baseline", 0.0))
        self.total_steps = int(state.get("total_steps", 0))

    def to(self, device: str) -> TabularPreferenceAgent:
        self.device = "cpu"
        return self
