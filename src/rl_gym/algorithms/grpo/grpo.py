"""Group Relative Policy Optimization — GRPO (Shao et al., 2024).

See ./README.md for GitHub- and VS Code-safe LaTeX derivations, how GRPO removes
PPO's critic using group-normalized outcome rewards, and Panda Reach results.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict, Transition


@ALGORITHMS.register("grpo")
class GRPO:
    """Critic-free GRPO with PPO clipping and Schulman k3 KL penalty to π_ref.

    Pair with ``MLPPolicyAgent(use_baseline=False)`` and ``grpo_loop`` (works for
    both discrete and continuous actions, including MuJoCo robots with seeded resets).
    Example config: ``configs/grpo/grpo_panda_reach.yaml``.
    """

    def __init__(
        self,
        agent: Any,
        clip_eps: float = 0.2,
        kl_coef: float = 0.04,
        n_epochs: int = 4,
        minibatch_size: int = 64,
        lr: float = 3e-4,
        entropy_coef: float = 0.0,
        max_grad_norm: float = 0.5,
        normalize_std: bool = True,
        orthogonal_init: bool = False,
        anneal_lr: bool = False,
        total_updates: int | None = None,
        sync_ref_every: int = 0,
        seed: int = 0,
    ) -> None:
        import torch

        self.agent = agent
        self.clip_eps = float(clip_eps)
        self.kl_coef = float(kl_coef)
        self.n_epochs = int(n_epochs)
        self.minibatch_size = int(minibatch_size)
        self.lr_init = float(lr)
        self.entropy_coef = float(entropy_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.normalize_std = bool(normalize_std)
        self.anneal_lr = bool(anneal_lr)
        self.total_updates = None if total_updates is None else max(1, int(total_updates))
        self.sync_ref_every = int(sync_ref_every)
        self._update_count = 0
        self._rng = np.random.default_rng(seed)

        if orthogonal_init:
            self._apply_orthogonal_init()

        # Frozen reference policy π_ref for the k3 KL penalty (no critic network!).
        self.ref_policy_net = copy.deepcopy(self.agent.policy_net).to(self.agent.device)
        self.ref_policy_net.eval()
        for param in self.ref_policy_net.parameters():
            param.requires_grad_(False)

        self._policy_params = list(self.agent.policy_net.parameters())
        self.optimizer = torch.optim.Adam(self._policy_params, lr=self.lr_init, eps=1e-5)

    def _apply_orthogonal_init(self) -> None:
        """Apply CleanRL-style orthogonal init to actor only (no critic exists)."""
        import torch
        import torch.nn as nn

        policy_mod = getattr(self.agent.policy_net, "mean_net", self.agent.policy_net)
        linear_layers = [m for m in policy_mod.modules() if isinstance(m, nn.Linear)]
        for idx, layer in enumerate(linear_layers):
            gain = 0.01 if idx == len(linear_layers) - 1 else float(np.sqrt(2.0))
            nn.init.orthogonal_(layer.weight, gain=gain)
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0.0)
        if hasattr(self.agent.policy_net, "log_std"):
            torch.nn.init.constant_(self.agent.policy_net.log_std, 0.0)

    def sync_ref_policy(self) -> None:
        """Copy current π_θ weights into frozen π_ref."""
        self.ref_policy_net.load_state_dict(self.agent.policy_net.state_dict())
        self.ref_policy_net.to(self.agent.device)
        self.ref_policy_net.eval()

    def _ref_log_prob(self, obs_t: Any, act_t: Any) -> Any:
        """Compute log π_ref(a|s) without touching agent.policy_net."""
        import torch
        from torch.distributions import Categorical

        with torch.no_grad():
            if self.agent.is_discrete:
                dist = Categorical(logits=self.ref_policy_net(obs_t))
                return dist.log_prob(act_t)
            dist = self.ref_policy_net.distribution(obs_t)
            return dist.log_prob(act_t).sum(dim=-1)

    def _group_advantages(self, batch: list[Transition[np.ndarray, Any]]) -> np.ndarray:
        """Compute group-relative outcome advantages (replaces GAE + critic V_w)."""
        # Partition transitions into (group_id, episode_id) -> list of indices.
        episodes: dict[tuple[int, int], list[int]] = {}
        fallback_ep = 0
        has_ids = all("group_id" in tr.info and "episode_id" in tr.info for tr in batch)

        for idx, tr in enumerate(batch):
            if has_ids:
                key = (int(tr.info["group_id"]), int(tr.info["episode_id"]))
            else:
                key = (0, fallback_ep)
            episodes.setdefault(key, []).append(idx)
            if not has_ids and (tr.terminated or tr.truncated):
                fallback_ep += 1

        # Compute scalar outcome return R_i for each trajectory i inside each group g.
        group_returns: dict[int, list[tuple[tuple[int, int], float]]] = {}
        for key, indices in episodes.items():
            gid = key[0]
            ret = sum(float(batch[i].info.get("raw_reward", batch[i].reward)) for i in indices)
            group_returns.setdefault(gid, []).append((key, ret))

        adv = np.zeros(len(batch), dtype=np.float32)
        for items in group_returns.values():
            rets = np.asarray([r for _, r in items], dtype=np.float32)
            mean_r = float(rets.mean())
            std_r = float(rets.std())
            for key, r in items:
                if self.normalize_std:
                    a_i = 0.0 if std_r < 1e-8 else (r - mean_r) / (std_r + 1e-8)
                else:
                    # Dr. GRPO style: center by group mean without dividing by std.
                    a_i = r - mean_r
                for idx in episodes[key]:
                    adv[idx] = a_i
        return adv

    def update(self, batch: list[Transition[np.ndarray, Any]]) -> MetricsDict:
        import torch

        if not batch:
            return {"policy_loss": 0.0, "kl_ref": 0.0}

        if self.anneal_lr and self.total_updates is not None:
            frac = max(0.0, 1.0 - (self._update_count / self.total_updates))
            self.optimizer.param_groups[0]["lr"] = max(1e-6, frac * self.lr_init)
        self._update_count += 1

        device = self.agent.device
        n = len(batch)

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
            old_logp_t = torch.as_tensor(
                [float(t.log_prob) for t in batch if t.log_prob is not None],
                dtype=torch.float32,
                device=device,
            )
        else:
            with torch.no_grad():
                old_logp_t, _ = self.agent.log_prob_and_entropy(obs_t, act_t)

        # Step 1: Frozen reference log-probs & group-relative outcome advantages.
        ref_logp_t = self._ref_log_prob(obs_t, act_t)
        adv_np = self._group_advantages(batch)
        adv_std = float(np.std(adv_np))
        adv_t = torch.as_tensor(adv_np, dtype=torch.float32, device=device)

        mb_size = max(1, min(self.minibatch_size, n))
        policy_losses: list[float] = []
        kl_refs: list[float] = []
        approx_kls: list[float] = []
        clip_fracs: list[float] = []
        entropies: list[float] = []

        # Step 2: Optimize PPO-clipped objective + k3 KL penalty to π_ref (no value loss!).
        for _ in range(self.n_epochs):
            perm = self._rng.permutation(n)
            for start in range(0, n, mb_size):
                idx = torch.as_tensor(
                    perm[start : start + mb_size], dtype=torch.long, device=device
                )
                mb_obs = obs_t[idx]
                mb_act = act_t[idx]
                mb_adv = adv_t[idx]
                mb_old_logp = old_logp_t[idx]
                mb_ref_logp = ref_logp_t[idx]

                new_logp, entropy = self.agent.log_prob_and_entropy(mb_obs, mb_act)
                log_ratio = new_logp - mb_old_logp
                ratio = torch.exp(torch.clamp(log_ratio, -20.0, 20.0))

                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # Schulman's unbiased non-negative k3 KL estimator: π_ref/π_θ - log(π_ref/π_θ) - 1.
                ref_log_ratio = torch.clamp(mb_ref_logp - new_logp, -20.0, 20.0)
                kl_ref = (torch.exp(ref_log_ratio) - ref_log_ratio - 1.0).mean()
                entropy_mean = entropy.mean()

                total_loss = policy_loss + self.kl_coef * kl_ref - self.entropy_coef * entropy_mean

                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self._policy_params, self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    clip_frac = float(
                        ((torch.abs(ratio - 1.0) > self.clip_eps).float().mean()).item()
                    )

                policy_losses.append(float(policy_loss.item()))
                kl_refs.append(float(kl_ref.item()))
                approx_kls.append(approx_kl)
                clip_fracs.append(clip_frac)
                entropies.append(float(entropy_mean.item()))

        if self.sync_ref_every > 0 and self._update_count % self.sync_ref_every == 0:
            self.sync_ref_policy()

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "kl_ref": float(np.mean(kl_refs)),
            "approx_kl": float(np.mean(approx_kls)),
            "clip_fraction": float(np.mean(clip_fracs)),
            "entropy": float(np.mean(entropies)),
            "adv_std": adv_std,
            "lr": float(self.optimizer.param_groups[0]["lr"]),
        }
