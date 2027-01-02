"""Direct Preference Optimization — DPO (Rafailov et al., 2023).

See ./README.md for GitHub- and VS Code-safe LaTeX derivations showing how
KL-constrained RLHF collapses into a single BCE-like loss with zero critic and
zero reward model, plus an offline Panda Reach preference demo.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict


@dataclass(slots=True)
class PreferencePair:
    """Offline trajectory preference pair (y_w preferred over y_l from the same start state)."""

    chosen_obs: np.ndarray  # shape (T_w, obs_dim)
    chosen_act: np.ndarray  # shape (T_w, act_dim) or (T_w,) for discrete
    rejected_obs: np.ndarray  # shape (T_l, obs_dim)
    rejected_act: np.ndarray  # shape (T_l, act_dim) or (T_l,) for discrete


@ALGORITHMS.register("dpo")
class DPO:
    """Offline DPO over trajectory preference pairs (no critic, no reward model).

    Pair with ``MLPPolicyAgent(use_baseline=False)`` and ``experiments/run_dpo_panda.py``
    (or any custom preference dataset of ``PreferencePair`` objects).
    """

    def __init__(
        self,
        agent: Any,
        beta: float = 0.1,
        lr: float = 3e-4,
        label_smoothing: float = 0.0,
        normalize_by_length: bool = True,
        n_epochs: int = 1,
        minibatch_size: int = 16,
        max_grad_norm: float = 0.5,
        seed: int = 0,
    ) -> None:
        import torch

        self.agent = agent
        self.beta = float(beta)
        self.lr = float(lr)
        self.label_smoothing = float(label_smoothing)
        self.normalize_by_length = bool(normalize_by_length)
        self.n_epochs = int(n_epochs)
        self.minibatch_size = int(minibatch_size)
        self.max_grad_norm = float(max_grad_norm)
        self._rng = np.random.default_rng(seed)

        # Frozen reference policy π_ref defining the implicit KL anchor.
        self.ref_policy_net = copy.deepcopy(self.agent.policy_net).to(self.agent.device)
        self.ref_policy_net.eval()
        for param in self.ref_policy_net.parameters():
            param.requires_grad_(False)

        self._policy_params = list(self.agent.policy_net.parameters())
        self.optimizer = torch.optim.Adam(self._policy_params, lr=self.lr, eps=1e-5)

    def sync_ref_policy(self) -> None:
        """Copy current π_θ weights into frozen π_ref (for iterative DPO rounds)."""
        self.ref_policy_net.load_state_dict(self.agent.policy_net.state_dict())
        self.ref_policy_net.to(self.agent.device)
        self.ref_policy_net.eval()

    def _seq_log_prob(self, policy_net: Any, obs_arr: np.ndarray, act_arr: np.ndarray) -> Any:
        """Compute total (or length-normalized mean) log π(y | x) for one trajectory."""
        import torch
        from torch.distributions import Categorical

        device = self.agent.device
        obs_t = torch.as_tensor(np.asarray(obs_arr, dtype=np.float32), device=device)
        if self.agent.is_discrete:
            act_t = torch.as_tensor(np.asarray(act_arr, dtype=np.int64), device=device)
            dist = Categorical(logits=policy_net(obs_t))
            logp = dist.log_prob(act_t)
        else:
            act_t = torch.as_tensor(np.asarray(act_arr, dtype=np.float32), device=device)
            dist = policy_net.distribution(obs_t)
            logp = dist.log_prob(act_t).sum(dim=-1)
        return logp.mean() if self.normalize_by_length else logp.sum()

    def update(self, batch: list[PreferencePair]) -> MetricsDict:
        """Run offline DPO updates over a list of (chosen, rejected) trajectory pairs."""
        import torch
        import torch.nn.functional as F

        if not batch:
            return {"dpo_loss": 0.0, "reward_margin": 0.0, "reward_accuracy": 0.0}

        n = len(batch)
        mb_size = max(1, min(self.minibatch_size, n))

        # Precompute frozen π_ref log-probabilities once (never changes during this update).
        with torch.no_grad():
            ref_w_all = [
                self._seq_log_prob(self.ref_policy_net, p.chosen_obs, p.chosen_act) for p in batch
            ]
            ref_l_all = [
                self._seq_log_prob(self.ref_policy_net, p.rejected_obs, p.rejected_act)
                for p in batch
            ]

        losses: list[float] = []
        chosen_rewards: list[float] = []
        rejected_rewards: list[float] = []
        margins: list[float] = []
        accuracies: list[float] = []

        for _ in range(self.n_epochs):
            perm = self._rng.permutation(n)
            for start in range(0, n, mb_size):
                idxs = perm[start : start + mb_size]
                delta_ws = []
                delta_ls = []
                for idx in idxs:
                    pair = batch[int(idx)]
                    pi_w = self._seq_log_prob(
                        self.agent.policy_net, pair.chosen_obs, pair.chosen_act
                    )
                    pi_l = self._seq_log_prob(
                        self.agent.policy_net, pair.rejected_obs, pair.rejected_act
                    )
                    delta_ws.append(pi_w - ref_w_all[int(idx)])
                    delta_ls.append(pi_l - ref_l_all[int(idx)])

                # Implicit rewards: r_hat(y) = beta * (log π_θ(y) - log π_ref(y)).
                r_w = self.beta * torch.stack(delta_ws)
                r_l = self.beta * torch.stack(delta_ls)
                logits = r_w - r_l

                # cDPO / DPO logistic (BCE) loss.
                if self.label_smoothing > 0.0:
                    loss = (
                        -(1.0 - self.label_smoothing) * F.logsigmoid(logits)
                        - self.label_smoothing * F.logsigmoid(-logits)
                    ).mean()
                else:
                    loss = -F.logsigmoid(logits).mean()

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._policy_params, self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    losses.append(float(loss.item()))
                    chosen_rewards.append(float(r_w.mean().item()))
                    rejected_rewards.append(float(r_l.mean().item()))
                    margins.append(float(logits.mean().item()))
                    accuracies.append(float((logits > 0.0).float().mean().item()))

        return {
            "dpo_loss": float(np.mean(losses)),
            "chosen_reward": float(np.mean(chosen_rewards)),
            "rejected_reward": float(np.mean(rejected_rewards)),
            "reward_margin": float(np.mean(margins)),
            "reward_accuracy": float(np.mean(accuracies)),
        }
