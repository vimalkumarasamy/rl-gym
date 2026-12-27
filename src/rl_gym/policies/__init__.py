"""Policies and backbones package (auto-registers Phase 1 tabular agents)."""

from rl_gym.policies.tabular import QTableAgent, TabularPreferenceAgent, TabularValueAgent

__all__ = ["QTableAgent", "TabularPreferenceAgent", "TabularValueAgent"]
