"""Orthogonal typing.Protocol contracts shared across Phases 1–5."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Protocol, TypeVar, runtime_checkable

from rl_gym.core.types import MetricsDict, PolicyOutput, StepResult

ObsT = TypeVar("ObsT")
ActT = TypeVar("ActT")
EnvActT = TypeVar("EnvActT", contravariant=True)

# Transition tuples matching Gymnasium's P[s][a] format: (prob, next_state, reward, terminated)
TransitionModel = dict[int, dict[int, list[tuple[float, int, float, bool]]]]


# ── 1. Environment Adapters ─────────────────────────────────────────────────


@runtime_checkable
class EnvAdapter(Protocol[ObsT, EnvActT]):
    """Minimal step/reset contract for single or batched interactive environments."""

    observation_space: Any
    action_space: Any
    num_envs: int

    def reset(self, *, seed: int | None = None) -> tuple[ObsT, dict[str, Any]]: ...
    def step(self, action: EnvActT) -> StepResult[ObsT]: ...
    def close(self) -> None: ...


@runtime_checkable
class DiscreteMDPAdapter(EnvAdapter[int, int], Protocol):
    """Phase 1 (DP): extends EnvAdapter with exact transition model P(s', r | s, a)."""

    num_states: int
    num_actions: int
    transitions: TransitionModel


@runtime_checkable
class PromptVerifierEnv(Protocol):
    """Phase 3 (GRPO): prompt sampling and programmatic/reward-model scoring."""

    def sample_prompts(self, batch_size: int) -> list[dict[str, Any]]: ...
    def score(self, prompts: list[dict[str, Any]], completions: list[list[str]]) -> Any: ...


# ── 2. Agent / Policy Contract ──────────────────────────────────────────────


@runtime_checkable
class Agent(Protocol[ObsT, ActT]):
    """Owns parameter state and action selection; decoupled from update rules and loops."""

    def act(
        self,
        obs: ObsT,
        *,
        deterministic: bool = False,
        **kwargs: Any,
    ) -> PolicyOutput[ActT]: ...

    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(self, state: dict[str, Any]) -> None: ...
    def to(self, device: str) -> Agent[ObsT, ActT]: ...


# ── 3. Algorithm Contracts ──────────────────────────────────────────────────


@runtime_checkable
class Algorithm(Protocol):
    """Pure update rule operating on an Agent and a typed batch/transition."""

    def update(self, batch: Any) -> MetricsDict: ...


@runtime_checkable
class PlanningAlgorithm(Protocol):
    """Phase 1 (DP): solves an exact DiscreteMDPAdapter without sampled transitions."""

    def solve(self, env: DiscreteMDPAdapter) -> MetricsDict: ...


# ── 4. Buffers & Datasets ───────────────────────────────────────────────────


@runtime_checkable
class RolloutBuffer(Protocol):
    """Online experience container (MC episodic, replay, PPO GAE, GRPO groups)."""

    def add(self, item: Any) -> None: ...
    def sample(self, batch_size: int | None = None) -> Any: ...
    def reset(self) -> None: ...
    def __len__(self) -> int: ...


@runtime_checkable
class OfflineDataset(Protocol):
    """Static or streaming dataset (DPO pairs, Open X-Embodiment / LeRobot, Waymo / nuPlan)."""

    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> Any: ...
    def iter_batches(self, batch_size: int, *, shuffle: bool = True) -> Iterator[Any]: ...


# ── 5. Hardware / Deployment Bridge (Phases 4–5 extension point) ────────────


@runtime_checkable
class HardwareBridge(Protocol):
    """Real-world deployment contract reserved for Phases 4–5."""

    def reset(self) -> dict[str, Any]: ...
    def read_sensors(self) -> dict[str, Any]: ...
    def send_action(self, action: Any) -> None: ...
    def estop(self) -> None: ...


# ── 6. Logging Contract ─────────────────────────────────────────────────────


@runtime_checkable
class Logger(Protocol):
    """Unified structured experiment logger backend."""

    def log(self, metrics: MetricsDict, step: int) -> None: ...
    def close(self) -> None: ...
