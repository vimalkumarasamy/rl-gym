"""Core abstractions, contracts, config, logging, and registries for rl-gym."""

from rl_gym.core.checkpoint import load_checkpoint, save_checkpoint
from rl_gym.core.config import ExperimentConfig, load_config
from rl_gym.core.device import resolve_device
from rl_gym.core.logging import CompositeLogger, build_logger
from rl_gym.core.protocols import (
    Agent,
    Algorithm,
    DiscreteMDPAdapter,
    EnvAdapter,
    HardwareBridge,
    Logger,
    OfflineDataset,
    PlanningAlgorithm,
    PromptVerifierEnv,
    RolloutBuffer,
)
from rl_gym.core.registry import AGENTS, ALGORITHMS, BUFFERS, ENVS, RUNNERS, Registry
from rl_gym.core.seed import seed_everything
from rl_gym.core.types import (
    GroupRolloutBatch,
    MetricsDict,
    PolicyOutput,
    PreferenceBatch,
    StepResult,
    TrajectoryBatch,
    Transition,
)

__all__ = [
    "AGENTS",
    "ALGORITHMS",
    "BUFFERS",
    "ENVS",
    "RUNNERS",
    "Agent",
    "Algorithm",
    "CompositeLogger",
    "DiscreteMDPAdapter",
    "EnvAdapter",
    "ExperimentConfig",
    "GroupRolloutBatch",
    "HardwareBridge",
    "Logger",
    "MetricsDict",
    "OfflineDataset",
    "PlanningAlgorithm",
    "PolicyOutput",
    "PreferenceBatch",
    "PromptVerifierEnv",
    "Registry",
    "RolloutBuffer",
    "StepResult",
    "TrajectoryBatch",
    "Transition",
    "build_logger",
    "load_checkpoint",
    "load_config",
    "resolve_device",
    "save_checkpoint",
    "seed_everything",
]
