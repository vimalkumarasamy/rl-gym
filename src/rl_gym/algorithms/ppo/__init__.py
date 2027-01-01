"""Proximal Policy Optimization (PPO) algorithms.

Math notations, unifying family tree (PG -> PPO -> DPO -> GRPO) & diagnostics:
see ``README.md`` in this directory.
"""

from rl_gym.algorithms.ppo.ppo import PPO

__all__ = ["PPO"]
