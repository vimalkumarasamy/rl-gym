"""Deep Q-Network (DQN) — Mnih et al. (2015).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.data.replay import ReplayBuffer


@ALGORITHMS.register("dqn")
class DQN:
    """Deep Q-Network with Experience Replay and frozen Target Network.

    Pair with ``MLPQAgent`` and ``ReplayBuffer``.
    Example config: ``configs/value_approx/dqn_cartpole.yaml``.
    """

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

        # Step 1: Store new transition(s) in ReplayBuffer and sample an i.i.d. minibatch.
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

        # Step 2: Predicted Q(s_i, a_i; θ) for the taken actions.
        q_pred = self.agent.q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Step 3: Stop-gradient TD target y_i = r_i + γ (1 - term_i) max_{a'} Q(s'_i, a'; θ^-).
        with torch.no_grad():
            next_q_max = self.agent.target_net(next_obs).max(dim=1).values
            target = rewards + self.gamma * (1.0 - terminated) * next_q_max

        # Step 4: Smooth L1 (Huber) loss + clipped gradient step on online Q-network θ.
        loss = F.smooth_l1_loss(q_pred, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.agent.q_net.parameters(), self.max_grad_norm)
        self.optimizer.step()

        # Step 5: Periodically sync frozen target network θ^- <- θ.
        self.update_steps += 1
        if self.update_steps % self.target_update_every == 0:
            self.agent.sync_target()

        return {
            "loss": float(loss.item()),
            "mean_q": float(q_pred.mean().item()),
            "buffer_size": float(len(self.buffer)),
        }
