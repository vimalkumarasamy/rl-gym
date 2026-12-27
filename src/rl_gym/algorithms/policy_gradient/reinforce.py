"""Monte Carlo Policy Gradient: REINFORCE with optional baseline (Williams, 1992).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition


@ALGORITHMS.register("reinforce")
class REINFORCE:
    """Episodic REINFORCE (Sutton & Barto Ch. 13.3–13.4).

    Pair with ``MLPPolicyAgent`` (discrete ``Categorical`` or continuous diagonal ``Normal``).
    Example config: ``configs/policy_gradient/reinforce_cartpole.yaml``.
    """

    def __init__(
        self,
        agent: Any,
        gamma: float = 0.99,
        lr_policy: float = 1e-3,
        lr_value: float = 5e-3,
        normalize_returns: bool = False,
        entropy_coef: float = 0.0,
        max_grad_norm: float = 5.0,
    ) -> None:
        import torch

        self.agent = agent
        self.gamma = float(gamma)
        self.normalize_returns = bool(normalize_returns)
        self.entropy_coef = float(entropy_coef)
        self.max_grad_norm = float(max_grad_norm)

        self.policy_optimizer = torch.optim.Adam(
            self.agent.policy_net.parameters(), lr=float(lr_policy)
        )
        self.value_optimizer = (
            torch.optim.Adam(self.agent.value_net.parameters(), lr=float(lr_value))
            if self.agent.value_net is not None
            else None
        )

    def update(self, batch: list[Transition[np.ndarray, Any]]) -> MetricsDict:
        import torch
        import torch.nn.functional as F

        if not batch:
            return {"policy_loss": 0.0}

        # Step 1: Compute Monte Carlo discounted returns G_t = R_{t+1} + γ G_{t+1} backward.
        returns_np = np.zeros(len(batch), dtype=np.float32)
        g = 0.0
        for t in range(len(batch) - 1, -1, -1):
            g = float(batch[t].reward) + self.gamma * g
            returns_np[t] = g

        device = self.agent.device
        obs_t = torch.as_tensor(
            np.stack([np.asarray(t.obs, dtype=np.float32) for t in batch]), device=device
        )
        if self.agent.is_discrete:
            act_t = torch.as_tensor(
                [int(t.action) for t in batch], dtype=torch.long, device=device
            )
        else:
            act_t = torch.as_tensor(
                np.stack([np.asarray(t.action, dtype=np.float32) for t in batch]),
                dtype=torch.float32,
                device=device,
            )
        returns_t = torch.as_tensor(returns_np, dtype=torch.float32, device=device)

        # Step 2: Optional state-value baseline V_w(S_t) to reduce gradient variance.
        value_loss_val = 0.0
        values_t = self.agent.value_tensor(obs_t)
        if values_t is not None and self.value_optimizer is not None:
            advantages = (returns_t - values_t).detach()
            value_loss = F.mse_loss(values_t, returns_t)
            self.value_optimizer.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agent.value_net.parameters(), self.max_grad_norm)
            self.value_optimizer.step()
            value_loss_val = float(value_loss.item())
        else:
            advantages = returns_t

        # Step 3: Optional per-episode advantage standardization.
        if self.normalize_returns and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Step 4: Policy gradient ascent via minimizing negative objective (+ entropy bonus).
        # Note: in REINFORCE (Sutton & Barto Ch. 13.3), the discount factor γ^t is optional;
        # standard deep RL omits γ^t so later steps aren't starved of gradient signal.
        log_probs, entropy = self.agent.log_prob_and_entropy(obs_t, act_t)
        policy_loss = -(log_probs * advantages).mean() - self.entropy_coef * entropy.mean()

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.agent.policy_net.parameters(), self.max_grad_norm)
        self.policy_optimizer.step()

        return {
            "policy_loss": float(policy_loss.item()),
            "value_loss": value_loss_val,
            "entropy": float(entropy.mean().item()),
        }
