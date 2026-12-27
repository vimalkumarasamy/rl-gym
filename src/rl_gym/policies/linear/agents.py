"""Linear function approximation agents for value prediction and discrete Q-control."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from rl_gym.core.registry import AGENTS
from rl_gym.core.types import PolicyOutput
from rl_gym.policies.linear.features import IdentityFeatures, TileCoder
from rl_gym.policies.tabular.q_table import random_argmax


def _build_featurizer(
    obs_dim: int,
    feature_type: str,
    low: Sequence[float] | None,
    high: Sequence[float] | None,
    bins_per_dim: int | Sequence[int],
    num_tilings: int,
) -> IdentityFeatures | TileCoder:
    if feature_type == "tile":
        if low is None or high is None:
            raise ValueError("TileCoder requires `low` and `high` observation bounds.")
        return TileCoder(low=low, high=high, bins_per_dim=bins_per_dim, num_tilings=num_tilings)
    if feature_type == "identity":
        return IdentityFeatures(obs_dim=obs_dim, low=low, high=high, add_bias=True)
    raise ValueError(f"Unknown feature_type '{feature_type}'. Expected 'tile' or 'identity'.")


@AGENTS.register("linear_value")
class LinearValueAgent:
    """Linear state-value approximator V_hat(s; w) = w^T phi(s)."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int = 1,
        feature_type: str = "identity",
        low: Sequence[float] | None = None,
        high: Sequence[float] | None = None,
        bins_per_dim: int | Sequence[int] = 8,
        num_tilings: int = 8,
        seed: int | None = None,
    ) -> None:
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.featurizer = _build_featurizer(
            obs_dim, feature_type, low, high, bins_per_dim, num_tilings
        )
        self.weights = np.zeros(self.featurizer.feature_dim, dtype=np.float64)
        self._rng = np.random.default_rng(seed)
        self.device = "cpu"

    def features(self, obs: np.ndarray) -> np.ndarray:
        return self.featurizer(obs)

    def value(self, obs: np.ndarray) -> float:
        if isinstance(self.featurizer, TileCoder):
            return float(np.sum(self.weights[self.featurizer.active_indices(obs)]))
        return float(np.dot(self.weights, self.featurizer(obs)))

    def act(
        self,
        obs: np.ndarray,
        *,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> PolicyOutput[int]:
        return PolicyOutput(
            action=int(self._rng.integers(self.num_actions)),
            value=self.value(obs),
        )

    def state_dict(self) -> dict[str, Any]:
        return {"weights": self.weights.copy()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.weights = np.array(state["weights"], dtype=np.float64, copy=True)

    def to(self, device: str) -> LinearValueAgent:
        self.device = "cpu"
        return self


@AGENTS.register("linear_q")
class LinearQAgent:
    """Linear action-value approximator Q_hat(s, a; w) = w_a^T phi(s)."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        feature_type: str = "tile",
        low: Sequence[float] | None = None,
        high: Sequence[float] | None = None,
        bins_per_dim: int | Sequence[int] = 8,
        num_tilings: int = 8,
        epsilon: float = 0.1,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 1.0,
        seed: int | None = None,
    ) -> None:
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.featurizer = _build_featurizer(
            obs_dim, feature_type, low, high, bins_per_dim, num_tilings
        )
        self.weights = np.zeros((num_actions, self.featurizer.feature_dim), dtype=np.float64)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self._rng = np.random.default_rng(seed)
        self.device = "cpu"

    def decay_epsilon(self) -> float:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        if isinstance(self.featurizer, TileCoder):
            idx = self.featurizer.active_indices(obs)
            return np.sum(self.weights[:, idx], axis=1)
        phi = self.featurizer(obs)
        return self.weights @ phi

    def q_value(self, obs: np.ndarray, action: int) -> float:
        if isinstance(self.featurizer, TileCoder):
            idx = self.featurizer.active_indices(obs)
            return float(np.sum(self.weights[int(action), idx]))
        return float(np.dot(self.weights[int(action)], self.featurizer(obs)))

    def apply_update(self, obs: np.ndarray, action: int, step_size: float, td_error: float) -> None:
        """Apply semi-gradient step w_a <- w_a + alpha * delta * phi(s)."""
        a = int(action)
        if isinstance(self.featurizer, TileCoder):
            # Scale alpha by number of active tilings (Sutton & Barto Ch. 10).
            idx = self.featurizer.active_indices(obs)
            scaled = step_size / self.featurizer.num_tilings
            self.weights[a, idx] += scaled * td_error
        else:
            phi = self.featurizer(obs)
            self.weights[a] += step_size * td_error * phi

    def action_probs(self, obs: np.ndarray) -> np.ndarray:
        q = self.q_values(obs)
        probs = np.full(self.num_actions, self.epsilon / self.num_actions, dtype=np.float64)
        max_q = np.max(q)
        ties = np.isclose(q, max_q, rtol=1e-12, atol=1e-12)
        probs[ties] += (1.0 - self.epsilon) / np.sum(ties)
        return probs

    def act(
        self,
        obs: np.ndarray,
        *,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> PolicyOutput[int]:
        q = self.q_values(obs)
        if deterministic:
            action = random_argmax(q, self._rng)
            log_prob = 0.0
        elif self._rng.random() < self.epsilon:
            action = int(self._rng.integers(self.num_actions))
            log_prob = float(np.log(max(self.action_probs(obs)[action], 1e-12)))
        else:
            action = random_argmax(q, self._rng)
            log_prob = float(np.log(max(self.action_probs(obs)[action], 1e-12)))
        return PolicyOutput(action=action, log_prob=log_prob, value=float(np.max(q)))

    def state_dict(self) -> dict[str, Any]:
        return {"weights": self.weights.copy(), "epsilon": self.epsilon}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.weights = np.array(state["weights"], dtype=np.float64, copy=True)
        self.epsilon = float(state.get("epsilon", self.epsilon))

    def to(self, device: str) -> LinearQAgent:
        self.device = "cpu"
        return self
