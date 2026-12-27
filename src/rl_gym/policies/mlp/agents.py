"""PyTorch MLP agents: Value, Q (DQN), Policy (REINFORCE), and Actor-Critic."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from rl_gym.core.registry import AGENTS
from rl_gym.core.types import PolicyOutput
from rl_gym.policies.mlp.networks import GaussianPolicyNet, build_mlp


def _to_obs_tensor(obs: np.ndarray, device: str) -> torch.Tensor:
    arr = np.asarray(obs, dtype=np.float32)
    t = torch.from_numpy(arr).to(device=device)
    return t.unsqueeze(0) if t.ndim == 1 else t


@AGENTS.register("mlp_value")
class MLPValueAgent:
    """Neural state-value function approximator V_hat(s; w)."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int = 1,
        hidden_dims: Sequence[int] = (64, 64),
        activation: str = "tanh",
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            torch.manual_seed(seed)
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.device = "cpu"
        self.net = build_mlp(obs_dim, 1, hidden_dims=hidden_dims, activation=activation)
        self._rng = np.random.default_rng(seed)

    def value_tensor(self, obs_t: torch.Tensor) -> torch.Tensor:
        return self.net(obs_t).squeeze(-1)

    def act(
        self, obs: np.ndarray, *, deterministic: bool = False, **kwargs: Any
    ) -> PolicyOutput[int]:
        with torch.no_grad():
            val = float(self.value_tensor(_to_obs_tensor(obs, self.device)).item())
        return PolicyOutput(action=int(self._rng.integers(self.num_actions)), value=val)

    def state_dict(self) -> dict[str, Any]:
        return {"net": {k: v.cpu().clone() for k, v in self.net.state_dict().items()}}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.net.load_state_dict(state["net"])

    def to(self, device: str) -> MLPValueAgent:
        self.device = device
        self.net.to(device)
        return self


@AGENTS.register("mlp_q")
class MLPQAgent:
    """Deep Q-Network agent with online and target Q-networks."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden_dims: Sequence[int] = (128, 128),
        activation: str = "relu",
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.99,
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            torch.manual_seed(seed)
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.device = "cpu"
        self.q_net = build_mlp(obs_dim, num_actions, hidden_dims=hidden_dims, activation=activation)
        self.target_net = build_mlp(
            obs_dim, num_actions, hidden_dims=hidden_dims, activation=activation
        )
        self.sync_target()

        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self._rng = np.random.default_rng(seed)

    def sync_target(self) -> None:
        self.target_net.load_state_dict(self.q_net.state_dict())

    def decay_epsilon(self) -> float:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def q_values_tensor(self, obs_t: torch.Tensor) -> torch.Tensor:
        return self.q_net(obs_t)

    def act(
        self,
        obs: np.ndarray,
        *,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> PolicyOutput[int]:
        if (not deterministic) and (self._rng.random() < self.epsilon):
            return PolicyOutput(action=int(self._rng.integers(self.num_actions)))
        with torch.no_grad():
            q_vals = self.q_net(_to_obs_tensor(obs, self.device)).squeeze(0)
            action = int(torch.argmax(q_vals).item())
            value = float(torch.max(q_vals).item())
        return PolicyOutput(action=action, value=value)

    def state_dict(self) -> dict[str, Any]:
        return {
            "q_net": {k: v.cpu().clone() for k, v in self.q_net.state_dict().items()},
            "target_net": {k: v.cpu().clone() for k, v in self.target_net.state_dict().items()},
            "epsilon": self.epsilon,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.q_net.load_state_dict(state["q_net"])
        self.target_net.load_state_dict(state["target_net"])
        self.epsilon = float(state.get("epsilon", self.epsilon))

    def to(self, device: str) -> MLPQAgent:
        self.device = device
        self.q_net.to(device)
        self.target_net.to(device)
        return self


@AGENTS.register("mlp_policy")
class MLPPolicyAgent:
    """Stochastic MLP policy π_θ(a|s) (discrete Categorical or continuous Gaussian) + optional V."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        is_discrete: bool = True,
        hidden_dims: Sequence[int] = (64, 64),
        activation: str = "tanh",
        use_baseline: bool = True,
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            torch.manual_seed(seed)
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.is_discrete = is_discrete
        self.use_baseline = use_baseline
        self.device = "cpu"

        self.policy_net: nn.Module
        if is_discrete:
            self.policy_net = build_mlp(
                obs_dim, action_dim, hidden_dims=hidden_dims, activation=activation
            )
        else:
            self.policy_net = GaussianPolicyNet(
                obs_dim, action_dim, hidden_dims=hidden_dims, activation=activation
            )

        self.value_net: nn.Module | None = (
            build_mlp(obs_dim, 1, hidden_dims=hidden_dims, activation=activation)
            if use_baseline
            else None
        )

    def get_dist(self, obs_t: torch.Tensor) -> torch.distributions.Distribution:
        if self.is_discrete:
            return Categorical(logits=self.policy_net(obs_t))
        assert isinstance(self.policy_net, GaussianPolicyNet)
        return self.policy_net.distribution(obs_t)

    def log_prob_and_entropy(
        self,
        obs_t: torch.Tensor,
        actions_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dist = self.get_dist(obs_t)
        log_prob = dist.log_prob(actions_t)
        entropy = dist.entropy()
        if not self.is_discrete:
            log_prob = log_prob.sum(dim=-1)
            entropy = entropy.sum(dim=-1)
        return log_prob, entropy

    def value_tensor(self, obs_t: torch.Tensor) -> torch.Tensor | None:
        if self.value_net is None:
            return None
        return self.value_net(obs_t).squeeze(-1)

    def act(
        self,
        obs: np.ndarray,
        *,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> PolicyOutput[int | np.ndarray]:
        obs_t = _to_obs_tensor(obs, self.device)
        with torch.no_grad():
            dist = self.get_dist(obs_t)
            if self.is_discrete:
                assert isinstance(dist, Categorical)
                act_t = torch.argmax(dist.probs, dim=-1) if deterministic else dist.sample()
                log_p = float(dist.log_prob(act_t).item())
                action: int | np.ndarray = int(act_t.item())
            else:
                assert isinstance(dist, torch.distributions.Normal)
                act_t = dist.mean if deterministic else dist.sample()
                log_p = float(dist.log_prob(act_t).sum(dim=-1).item())
                action = act_t.squeeze(0).cpu().numpy().astype(np.float32)
            val_t = self.value_tensor(obs_t)
            val = None if val_t is None else float(val_t.item())
        return PolicyOutput(action=action, log_prob=log_p, value=val)

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "policy_net": {k: v.cpu().clone() for k, v in self.policy_net.state_dict().items()}
        }
        if self.value_net is not None:
            state["value_net"] = {
                k: v.cpu().clone() for k, v in self.value_net.state_dict().items()
            }
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.policy_net.load_state_dict(state["policy_net"])
        if self.value_net is not None and "value_net" in state:
            self.value_net.load_state_dict(state["value_net"])

    def to(self, device: str) -> MLPPolicyAgent:
        self.device = device
        self.policy_net.to(device)
        if self.value_net is not None:
            self.value_net.to(device)
        return self


@AGENTS.register("mlp_actor_critic")
class MLPActorCriticAgent(MLPPolicyAgent):
    """Separate-head Actor-Critic MLP agent (always includes V_w(s) critic)."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        is_discrete: bool = True,
        hidden_dims: Sequence[int] = (64, 64),
        activation: str = "tanh",
        seed: int | None = None,
    ) -> None:
        super().__init__(
            obs_dim=obs_dim,
            action_dim=action_dim,
            is_discrete=is_discrete,
            hidden_dims=hidden_dims,
            activation=activation,
            use_baseline=True,
            seed=seed,
        )
