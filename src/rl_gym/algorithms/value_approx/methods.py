"""Value function approximation: semi-gradient TD(0), SARSA, Q-learning, and DQN.

Mathematical derivations: docs/algorithms/value_approx.md
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.data.replay import ReplayBuffer
from rl_gym.policies.linear.agents import LinearQAgent, LinearValueAgent


@ALGORITHMS.register("semi_gradient_td0")
class SemiGradientTD0:
    """Linear semi-gradient TD(0) prediction: w <- w + alpha * delta * phi(s)."""

    def __init__(
        self,
        agent: LinearValueAgent,
        alpha: float = 0.05,
        gamma: float = 0.99,
    ) -> None:
        self.agent = agent
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def update(self, batch: Transition[np.ndarray, Any]) -> MetricsDict:
        v_s = self.agent.value(batch.obs)
        bootstrap = 0.0 if batch.terminated else self.gamma * self.agent.value(batch.next_obs)
        delta = float(batch.reward) + bootstrap - v_s

        from rl_gym.policies.linear.features import TileCoder

        if isinstance(self.agent.featurizer, TileCoder):
            idx = self.agent.featurizer.active_indices(batch.obs)
            step = self.alpha / self.agent.featurizer.num_tilings
            self.agent.weights[idx] += step * delta
        else:
            phi = self.agent.features(batch.obs)
            self.agent.weights += self.alpha * delta * phi

        return {"td_error": float(abs(delta)), "value": float(v_s)}


@ALGORITHMS.register("semi_gradient_sarsa")
class SemiGradientSARSA:
    """Linear episodic semi-gradient SARSA control (Sutton & Barto Ch. 10.1)."""

    def __init__(
        self,
        agent: LinearQAgent,
        alpha: float = 0.1,
        gamma: float = 1.0,
    ) -> None:
        self.agent = agent
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def update(self, batch: Transition[np.ndarray, int]) -> MetricsDict:
        q_sa = self.agent.q_value(batch.obs, int(batch.action))
        if batch.terminated:
            bootstrap = 0.0
        else:
            next_a = int(batch.info["next_action"])
            bootstrap = self.gamma * self.agent.q_value(batch.next_obs, next_a)

        delta = float(batch.reward) + bootstrap - q_sa
        self.agent.apply_update(batch.obs, int(batch.action), self.alpha, delta)
        return {"td_error": float(abs(delta)), "q_value": float(q_sa)}


@ALGORITHMS.register("semi_gradient_q_learning")
class SemiGradientQLearning:
    """Linear semi-gradient Q-learning control."""

    def __init__(
        self,
        agent: LinearQAgent,
        alpha: float = 0.1,
        gamma: float = 0.99,
    ) -> None:
        self.agent = agent
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def update(self, batch: Transition[np.ndarray, int]) -> MetricsDict:
        q_sa = self.agent.q_value(batch.obs, int(batch.action))
        if batch.terminated:
            bootstrap = 0.0
        else:
            bootstrap = self.gamma * float(np.max(self.agent.q_values(batch.next_obs)))

        delta = float(batch.reward) + bootstrap - q_sa
        self.agent.apply_update(batch.obs, int(batch.action), self.alpha, delta)
        return {"td_error": float(abs(delta)), "q_value": float(q_sa)}


@ALGORITHMS.register("dqn")
class DQN:
    """Deep Q-Network (Mnih et al., 2015) with replay buffer and target network."""

    def __init__(
        self,
        agent: Any,
        buffer: ReplayBuffer | None = None,
        gamma: float = 0.99,
        lr: float = 1e-3,
        batch_size: int = 64,
        min_buffer_size: int = 256,
        target_update_every: int = 200,
        max_grad_norm: float = 10.0,
    ) -> None:
        import torch

        self.agent = agent
        self.buffer = buffer if buffer is not None else ReplayBuffer(capacity=50_000)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.min_buffer_size = int(min_buffer_size)
        self.target_update_every = int(target_update_every)
        self.max_grad_norm = float(max_grad_norm)
        self.optimizer = torch.optim.Adam(self.agent.q_net.parameters(), lr=float(lr))
        self.update_steps = 0

    def update(
        self, batch: Transition[np.ndarray, int] | list[Transition[np.ndarray, int]]
    ) -> MetricsDict:
        import torch
        import torch.nn.functional as F

        if isinstance(batch, list):
            for tr in batch:
                self.buffer.add(tr)
            transitions = self.buffer.sample(self.batch_size)
        else:
            self.buffer.add(batch)
            if len(self.buffer) < self.min_buffer_size:
                return {"buffer_size": float(len(self.buffer)), "loss": 0.0}
            transitions = self.buffer.sample(self.batch_size)

        if not transitions:
            return {"buffer_size": float(len(self.buffer)), "loss": 0.0}

        device = self.agent.device
        obs = torch.as_tensor(
            np.stack([np.asarray(t.obs, dtype=np.float32) for t in transitions]),
            device=device,
        )
        actions = torch.as_tensor(
            [int(t.action) for t in transitions], dtype=torch.long, device=device
        )
        rewards = torch.as_tensor(
            [float(t.reward) for t in transitions], dtype=torch.float32, device=device
        )
        next_obs = torch.as_tensor(
            np.stack([np.asarray(t.next_obs, dtype=np.float32) for t in transitions]),
            device=device,
        )
        # Bootstrap on time-limit truncation, never on true MDP terminal states.
        terminated = torch.as_tensor(
            [float(bool(t.terminated)) for t in transitions], dtype=torch.float32, device=device
        )

        q_pred = self.agent.q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q_max = self.agent.target_net(next_obs).max(dim=1).values
            target = rewards + self.gamma * (1.0 - terminated) * next_q_max

        loss = F.smooth_l1_loss(q_pred, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.agent.q_net.parameters(), self.max_grad_norm)
        self.optimizer.step()

        self.update_steps += 1
        if self.update_steps % self.target_update_every == 0:
            self.agent.sync_target()

        return {
            "loss": float(loss.item()),
            "mean_q": float(q_pred.mean().item()),
            "buffer_size": float(len(self.buffer)),
        }
