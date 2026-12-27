"""Policies and backbones package (auto-registers tabular, linear, and optional MLP agents)."""

from rl_gym.policies.linear import IdentityFeatures, LinearQAgent, LinearValueAgent, TileCoder
from rl_gym.policies.tabular import QTableAgent, TabularPreferenceAgent, TabularValueAgent

__all__ = [
    "IdentityFeatures",
    "LinearQAgent",
    "LinearValueAgent",
    "QTableAgent",
    "TabularPreferenceAgent",
    "TabularValueAgent",
    "TileCoder",
]

try:
    from rl_gym.policies.mlp import (
        MLPActorCriticAgent as MLPActorCriticAgent,
    )
    from rl_gym.policies.mlp import (
        MLPPolicyAgent as MLPPolicyAgent,
    )
    from rl_gym.policies.mlp import (
        MLPQAgent as MLPQAgent,
    )
    from rl_gym.policies.mlp import (
        MLPValueAgent as MLPValueAgent,
    )

    __all__.extend(
        ["MLPActorCriticAgent", "MLPPolicyAgent", "MLPQAgent", "MLPValueAgent"]
    )
except ImportError:
    pass
