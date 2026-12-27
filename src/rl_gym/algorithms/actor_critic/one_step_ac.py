"""Episodic One-Step Actor-Critic (Sutton & Barto Section 13.5).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition


@ALGORITHMS.register("one_step_actor_critic")
class OneStepActorCritic:
    """Episodic One-Step Actor-Critic with semi-gradient TD(0) critic & policy gradient actor.

    Matches the U of A RL Specialization / Sutton & Barto Ch. 13.5 pattern using
    separate neural networks for actor π_θ(a|s) and critic V_w(s) (``MLPActorCriticAgent``).
    Example config: ``configs/actor_critic/one_step_ac_cartpole.yaml``.
    """

    def __init__(
        self,
        agent: Any,
        gamma: float = 0.99,
        lr_actor: float = 1e-3,
        lr_critic: float = 5e-3,
        entropy_coef: float = 0.0,
        use_discount_factor: bool = True,
        max_grad_norm: float = 5.0,
    ) -> None:
        import torch

        if agent.value_net is None:
            raise ValueError("OneStepActorCritic requires an agent with a value_net (critic).")
        self.agent = agent
        self.gamma = float(gamma)
        self.entropy_coef = float(entropy_coef)
        self.use_discount_factor = bool(use_discount_factor)
        self.max_grad_norm = float(max_grad_norm)

        self.actor_optimizer = torch.optim.Adam(
            self.agent.policy_net.parameters(), lr=float(lr_actor)
        )
        self.critic_optimizer = torch.optim.Adam(
            self.agent.value_net.parameters(), lr=float(lr_critic)
        )
        self._discount_i = 1.0

    def update(self, batch: Transition[np.ndarray, Any]) -> MetricsDict:
        import torch

        device = self.agent.device
        obs_t = torch.as_tensor(np.asarray(batch.obs, dtype=np.float32), device=device).unsqueeze(
            0
        )
        next_obs_t = torch.as_tensor(
            np.asarray(batch.next_obs, dtype=np.float32), device=device
        ).unsqueeze(0)

        if self.agent.is_discrete:
            act_t = torch.as_tensor([int(batch.action)], dtype=torch.long, device=device)
        else:
            act_t = torch.as_tensor(
                np.asarray(batch.action, dtype=np.float32), device=device
            ).unsqueeze(0)

        # Step 1: Compute stop-gradient TD(0) target y_t and error δ_t = y_t - V_w(S_t).
        v_s = self.agent.value_tensor(obs_t).squeeze(0)
        with torch.no_grad():
            if batch.terminated:
                td_target = torch.tensor(float(batch.reward), dtype=torch.float32, device=device)
            else:
                v_next = self.agent.value_tensor(next_obs_t).squeeze(0)
                td_target = float(batch.reward) + self.gamma * v_next
        delta = td_target - v_s

        # Step 2: Semi-gradient TD(0) critic update — minimize 0.5 * (stop_grad(y_t) - V_w(S_t))^2.
        critic_loss = 0.5 * (delta**2)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.agent.value_net.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()

        # Step 3: Policy gradient actor update — θ <- θ + α_θ · I_t · δ_t · ∇ ln π_θ(A_t | S_t).
        log_prob, entropy = self.agent.log_prob_and_entropy(obs_t, act_t)
        scale = self._discount_i if self.use_discount_factor else 1.0
        actor_loss = -(scale * delta.detach() * log_prob.squeeze(0)) - (
            self.entropy_coef * entropy.squeeze(0)
        )
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.agent.policy_net.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()

        # Step 4: Update episode discount tracker I_t = γ^t (reset at episode end).
        if batch.terminated or batch.truncated:
            self._discount_i = 1.0
        else:
            self._discount_i *= self.gamma

        return {
            "td_error": float(abs(delta.item())),
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
            "entropy": float(entropy.item()),
        }
