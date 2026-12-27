"""Advantage Actor-Critic (A2C) with GAE(λ) (Schulman et al., 2016).

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition


@ALGORITHMS.register("a2c")
class AdvantageActorCritic:
    """Episodic Advantage Actor-Critic (A2C) with Generalized Advantage Estimation GAE(λ).

    Pair with ``MLPActorCriticAgent`` (separate actor π_θ and critic V_w MLPs).
    Example config: ``configs/actor_critic/a2c_cartpole.yaml``.
    """

    def __init__(
        self,
        agent: Any,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        lr_actor: float = 1e-3,
        lr_critic: float = 3e-3,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        normalize_advantages: bool = True,
        max_grad_norm: float = 0.5,
    ) -> None:
        import torch

        if agent.value_net is None:
            raise ValueError("AdvantageActorCritic requires an agent with a value_net (critic).")
        self.agent = agent
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.value_coef = float(value_coef)
        self.entropy_coef = float(entropy_coef)
        self.normalize_advantages = bool(normalize_advantages)
        self.max_grad_norm = float(max_grad_norm)

        params = list(self.agent.policy_net.parameters()) + list(self.agent.value_net.parameters())
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.agent.policy_net.parameters(), "lr": float(lr_actor)},
                {"params": self.agent.value_net.parameters(), "lr": float(lr_critic)},
            ]
        )
        self._all_params = params

    def update(self, batch: list[Transition[np.ndarray, Any]]) -> MetricsDict:
        import torch
        import torch.nn.functional as F

        if not batch:
            return {"actor_loss": 0.0, "critic_loss": 0.0}

        device = self.agent.device
        obs_t = torch.as_tensor(
            np.stack([np.asarray(t.obs, dtype=np.float32) for t in batch]), device=device
        )
        last_next_obs_t = torch.as_tensor(
            np.asarray(batch[-1].next_obs, dtype=np.float32), device=device
        ).unsqueeze(0)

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

        # Step 1: Evaluate critic V_w(S_t) and compute GAE(γ, λ) backward over the batch.
        values_t = self.agent.value_tensor(obs_t)
        with torch.no_grad():
            last_v = (
                0.0
                if batch[-1].terminated
                else float(self.agent.value_tensor(last_next_obs_t).item())
            )
            values_np = values_t.detach().cpu().numpy()
            adv_np = np.zeros(len(batch), dtype=np.float32)
            gae = 0.0
            for t in range(len(batch) - 1, -1, -1):
                next_v = last_v if t == len(batch) - 1 else float(values_np[t + 1])
                non_terminal = 0.0 if batch[t].terminated else 1.0
                delta = float(batch[t].reward) + self.gamma * next_v * non_terminal - values_np[t]
                gae = delta + self.gamma * self.gae_lambda * non_terminal * gae
                adv_np[t] = gae
            # Critic targets reconstructed directly as R̂_t = Â_t + V_w(S_t).
            returns_np = adv_np + values_np

        # Step 2: Optional batch-level advantage standardization.
        advantages = torch.as_tensor(adv_np, dtype=torch.float32, device=device)
        returns_t = torch.as_tensor(returns_np, dtype=torch.float32, device=device)
        if self.normalize_advantages and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Step 3: Combined loss L_total = L_actor + c_v L_critic + c_e L_entropy.
        log_probs, entropy = self.agent.log_prob_and_entropy(obs_t, act_t)
        actor_loss = -(log_probs * advantages).mean()
        critic_loss = F.mse_loss(values_t, returns_t)
        entropy_loss = -entropy.mean()
        total_loss = actor_loss + self.value_coef * critic_loss + self.entropy_coef * entropy_loss

        # Step 4: Single clipped gradient step across actor and critic parameters.
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._all_params, self.max_grad_norm)
        self.optimizer.step()

        return {
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
            "entropy": float(entropy.mean().item()),
            "total_loss": float(total_loss.item()),
        }
