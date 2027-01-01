"""Proximal Policy Optimization — PPO-Clip (Schulman et al., 2017).

See ./README.md for GitHub- and VS Code-safe LaTeX derivations, diagnostics guide,
and how PPO connects Policy Gradient, Kakade & Langford (2002), DPO, and GRPO.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition


@ALGORITHMS.register("ppo")
class PPO:
    """PPO-Clip with GAE(λ), shuffled minibatch epochs, and RL diagnostics.

    Pair with ``MLPActorCriticAgent`` and ``rollout_loop`` (works for both discrete
    and continuous actions, including MuJoCo with ``normalize_obs=true``).
    Example configs:
        ``configs/ppo/ppo_inverted_pendulum.yaml``
        ``configs/ppo/ppo_hopper.yaml``
    """

    def __init__(
        self,
        agent: Any,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        n_epochs: int = 10,
        minibatch_size: int = 64,
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        value_coef: float = 0.5,
        entropy_coef: float = 0.0,
        clip_value: bool = True,
        normalize_advantages: bool = True,
        max_grad_norm: float = 0.5,
        target_kl: float | None = None,
        orthogonal_init: bool = False,
        anneal_lr: bool = False,
        total_updates: int | None = None,
        seed: int = 0,
    ) -> None:
        import torch

        if agent.value_net is None:
            raise ValueError("PPO requires an agent with a value_net (critic).")
        self.agent = agent
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_eps = float(clip_eps)
        self.n_epochs = int(n_epochs)
        self.minibatch_size = int(minibatch_size)
        self.value_coef = float(value_coef)
        self.entropy_coef = float(entropy_coef)
        self.clip_value = bool(clip_value)
        self.normalize_advantages = bool(normalize_advantages)
        self.max_grad_norm = float(max_grad_norm)
        self.target_kl = None if target_kl is None else float(target_kl)
        self.lr_actor_init = float(lr_actor)
        self.lr_critic_init = float(lr_critic)
        self.anneal_lr = bool(anneal_lr)
        self.total_updates = None if total_updates is None else max(1, int(total_updates))
        self._update_count = 0
        self._rng = np.random.default_rng(seed)

        if orthogonal_init:
            self._apply_orthogonal_init()

        self._all_params = list(self.agent.policy_net.parameters()) + list(
            self.agent.value_net.parameters()
        )
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.agent.policy_net.parameters(), "lr": self.lr_actor_init},
                {"params": self.agent.value_net.parameters(), "lr": self.lr_critic_init},
            ],
            eps=1e-5,
        )

    def _apply_orthogonal_init(self) -> None:
        """Apply CleanRL-style orthogonal init (hidden=sqrt(2), actor head=0.01, critic=1.0)."""
        import torch.nn as nn

        def _init_sequential(module: nn.Module, out_gain: float) -> None:
            linear_layers = [m for m in module.modules() if isinstance(m, nn.Linear)]
            for idx, layer in enumerate(linear_layers):
                gain = out_gain if idx == len(linear_layers) - 1 else float(np.sqrt(2.0))
                nn.init.orthogonal_(layer.weight, gain=gain)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0.0)

        policy_mod = getattr(self.agent.policy_net, "mean_net", self.agent.policy_net)
        _init_sequential(policy_mod, out_gain=0.01)
        _init_sequential(self.agent.value_net, out_gain=1.0)
        if hasattr(self.agent.policy_net, "log_std"):
            import torch

            torch.nn.init.constant_(self.agent.policy_net.log_std, 0.0)

    def _compute_gae(
        self, batch: list[Transition[np.ndarray, Any]]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute GAE(γ, λ) across multi-episode rollouts (bootstrapping on truncations)."""
        import torch

        device = self.agent.device
        n = len(batch)
        obs_t = torch.as_tensor(
            np.stack([np.asarray(t.obs, dtype=np.float32) for t in batch]), device=device
        )
        next_obs_t = torch.as_tensor(
            np.stack([np.asarray(t.next_obs, dtype=np.float32) for t in batch]), device=device
        )

        with torch.no_grad():
            values = self.agent.value_tensor(obs_t).cpu().numpy().astype(np.float32)
            # Needed for accurate bootstrapping on time-limit truncations and rollout boundary.
            next_values = self.agent.value_tensor(next_obs_t).cpu().numpy().astype(np.float32)

        advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in range(n - 1, -1, -1):
            tr = batch[t]
            non_terminal = 0.0 if tr.terminated else 1.0
            # Reset GAE chain whenever an episode ended (terminated OR truncated).
            gae_mask = 0.0 if (tr.terminated or tr.truncated) else 1.0
            delta = float(tr.reward) + self.gamma * next_values[t] * non_terminal - values[t]
            gae = delta + self.gamma * self.gae_lambda * gae_mask * gae
            advantages[t] = gae

        returns = advantages + values
        return advantages, returns, values

    def update(self, batch: list[Transition[np.ndarray, Any]]) -> MetricsDict:
        import torch
        import torch.nn.functional as F

        if not batch:
            return {"policy_loss": 0.0, "value_loss": 0.0}

        if self.anneal_lr and self.total_updates is not None:
            frac = max(0.0, 1.0 - (self._update_count / self.total_updates))
            self.optimizer.param_groups[0]["lr"] = max(1e-6, frac * self.lr_actor_init)
            self.optimizer.param_groups[1]["lr"] = max(1e-6, frac * self.lr_critic_init)
        self._update_count += 1

        device = self.agent.device
        n = len(batch)

        # Step 1: Pack rollout tensors and compute frozen old log-probs & GAE(γ, λ).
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

        if all(t.log_prob is not None for t in batch):
            old_log_probs_t = torch.as_tensor(
                [float(t.log_prob) for t in batch if t.log_prob is not None],
                dtype=torch.float32,
                device=device,
            )
        else:
            with torch.no_grad():
                old_log_probs_t, _ = self.agent.log_prob_and_entropy(obs_t, act_t)

        adv_np, ret_np, old_val_np = self._compute_gae(batch)
        adv_t = torch.as_tensor(adv_np, dtype=torch.float32, device=device)
        ret_t = torch.as_tensor(ret_np, dtype=torch.float32, device=device)
        old_val_t = torch.as_tensor(old_val_np, dtype=torch.float32, device=device)

        # Diagnostic: how much variance in actual returns the critic already explains (1 = perfect).
        ret_var = float(np.var(ret_np))
        explained_var = (
            0.0 if ret_var < 1e-8 else float(1.0 - np.var(ret_np - old_val_np) / ret_var)
        )

        # Step 2: Standardize advantages across the full rollout batch.
        if self.normalize_advantages and len(adv_t) > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        mb_size = max(1, min(self.minibatch_size, n))
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        approx_kls: list[float] = []
        clip_fracs: list[float] = []
        epochs_run = 0

        # Step 3: Optimize clipped surrogate objective over n_epochs of shuffled minibatches.
        for _ in range(self.n_epochs):
            epochs_run += 1
            perm = self._rng.permutation(n)
            stop_early = False

            for start in range(0, n, mb_size):
                idx_np = perm[start : start + mb_size]
                idx = torch.as_tensor(idx_np, dtype=torch.long, device=device)

                mb_obs = obs_t[idx]
                mb_act = act_t[idx]
                mb_adv = adv_t[idx]
                mb_ret = ret_t[idx]
                mb_old_logp = old_log_probs_t[idx]
                mb_old_val = old_val_t[idx]

                new_logp, entropy = self.agent.log_prob_and_entropy(mb_obs, mb_act)
                log_ratio = new_logp - mb_old_logp
                ratio = torch.exp(log_ratio)

                # PPO-Clip objective: pessimistic lower bound keeps π_new close to π_old.
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss with optional clipping around old value predictions.
                new_val = self.agent.value_tensor(mb_obs)
                if self.clip_value:
                    val_clipped = mb_old_val + torch.clamp(
                        new_val - mb_old_val, -self.clip_eps, self.clip_eps
                    )
                    v_loss_unclipped = (new_val - mb_ret) ** 2
                    v_loss_clipped = (val_clipped - mb_ret) ** 2
                    value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    value_loss = 0.5 * F.mse_loss(new_val, mb_ret)

                entropy_mean = entropy.mean()
                total_loss = (
                    policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_mean
                )

                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self._all_params, self.max_grad_norm)
                self.optimizer.step()

                # Step 4: Track Schulman's unbiased approx KL & fraction of clipped ratios.
                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    clip_frac = float(
                        ((torch.abs(ratio - 1.0) > self.clip_eps).float().mean()).item()
                    )

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy_mean.item()))
                approx_kls.append(approx_kl)
                clip_fracs.append(clip_frac)

                if self.target_kl is not None and approx_kl > 1.5 * self.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(approx_kls)),
            "clip_fraction": float(np.mean(clip_fracs)),
            "explained_variance": explained_var,
            "epochs_run": float(epochs_run),
            "lr_actor": float(self.optimizer.param_groups[0]["lr"]),
        }
