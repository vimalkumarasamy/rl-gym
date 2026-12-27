"""Reusable PyTorch MLP building blocks for function approximation and Deep RL."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


def build_mlp(
    input_dim: int,
    output_dim: int,
    hidden_dims: Sequence[int] = (64, 64),
    activation: str = "tanh",
) -> nn.Sequential:
    """Construct a standard feedforward MLP returning raw linear outputs."""
    act_cls: type[nn.Module]
    if activation == "relu":
        act_cls = nn.ReLU
    elif activation == "tanh":
        act_cls = nn.Tanh
    elif activation == "gelu":
        act_cls = nn.GELU
    else:
        raise ValueError(f"Unknown activation '{activation}'. Expected 'relu', 'tanh', or 'gelu'.")

    layers: list[nn.Module] = []
    prev_dim = input_dim
    for hidden in hidden_dims:
        layers.append(nn.Linear(prev_dim, int(hidden)))
        layers.append(act_cls())
        prev_dim = int(hidden)
    layers.append(nn.Linear(prev_dim, output_dim))
    return nn.Sequential(*layers)


class GaussianPolicyNet(nn.Module):
    """Diagonal Gaussian policy head for continuous action spaces."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int] = (64, 64),
        activation: str = "tanh",
        log_std_init: float = -0.5,
    ) -> None:
        super().__init__()
        self.mean_net = build_mlp(
            obs_dim, action_dim, hidden_dims=hidden_dims, activation=activation
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), float(log_std_init)))

    def distribution(self, obs_t: torch.Tensor) -> torch.distributions.Normal:
        mean = self.mean_net(obs_t)
        std = torch.exp(torch.clamp(self.log_std, min=-5.0, max=2.0)).expand_as(mean)
        return torch.distributions.Normal(mean, std)
