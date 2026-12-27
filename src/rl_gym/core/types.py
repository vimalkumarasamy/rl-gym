"""Shared typed containers for environments, agents, buffers, and algorithms."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

ObsT = TypeVar("ObsT")
ActT = TypeVar("ActT")

MetricsDict = dict[str, float]


@dataclass(slots=True)
class StepResult(Generic[ObsT]):
    """Single step outcome from an interactive environment (scalar or vectorized)."""

    obs: ObsT
    reward: float | Any
    terminated: bool | Any  # true MDP terminal — do NOT bootstrap value
    truncated: bool | Any  # time-limit cutoff — DO bootstrap value
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def done(self) -> bool | Any:
        return self.terminated | self.truncated if not isinstance(
            self.terminated, bool
        ) else (self.terminated or self.truncated)


@dataclass(slots=True)
class Transition(Generic[ObsT, ActT]):
    """One transition tuple used by replay/episodic/planning buffers."""

    obs: ObsT
    action: ActT
    reward: float | Any
    next_obs: ObsT
    terminated: bool | Any
    truncated: bool | Any
    log_prob: float | Any | None = None
    value: float | Any | None = None
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PolicyOutput(Generic[ActT]):
    """Structured output returned by any Agent.act() call."""

    action: ActT
    log_prob: float | Any | None = None
    value: float | Any | None = None
    aux: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GroupRolloutBatch:
    """Phase 3 (GRPO): prompts paired with G sampled completions and verifier rewards."""

    prompts: list[str]
    completions: list[list[str]]
    rewards: Any
    advantages: Any | None = None
    ref_log_probs: Any | None = None
    token_ids: Any | None = None
    attention_mask: Any | None = None


@dataclass(slots=True)
class PreferenceBatch:
    """Phase 3 (DPO): offline (prompt, chosen, rejected) preference pairs."""

    prompts: list[str]
    chosen: list[str]
    rejected: list[str]
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TrajectoryBatch:
    """Phases 4–5 (VLA / AV): multimodal observations, instruction/route, and action horizon."""

    obs: dict[str, Any]
    actions: Any
    instruction: list[str] | None = None
    mask: Any | None = None
