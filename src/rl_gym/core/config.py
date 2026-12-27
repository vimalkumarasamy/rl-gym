"""Pydantic v2 experiment configuration schemas, YAML loading, and CLI overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ComponentConfig(BaseModel):
    """Generic registry-addressed component block."""

    model_config = ConfigDict(extra="forbid")

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


LogBackend = Literal["console", "jsonl", "tensorboard", "wandb"]


def _default_backends() -> list[LogBackend]:
    return ["console", "jsonl"]


class LoggingConfig(BaseModel):
    """Experiment logging configuration."""

    model_config = ConfigDict(extra="forbid")

    backends: list[LogBackend] = Field(default_factory=_default_backends)
    output_dir: str = "outputs"
    log_every: int = 1
    checkpoint_every: int = 0
    wandb_project: str | None = None


class RunnerConfig(BaseModel):
    """Runner loop parameters."""

    model_config = ConfigDict(extra="forbid")

    name: str = "episode_loop"
    num_episodes: int = 500
    max_steps_per_episode: int = 1000
    eval_every: int = 0
    eval_episodes: int = 20
    params: dict[str, Any] = Field(default_factory=dict)


class ExperimentConfig(BaseModel):
    """Top-level experiment specification shared across Phases 1–5."""

    model_config = ConfigDict(extra="forbid")

    run_name: str = "experiment"
    seed: int = 42
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"

    env: ComponentConfig
    agent: ComponentConfig
    algorithm: ComponentConfig
    buffer: ComponentConfig | None = None
    runner: RunnerConfig = Field(default_factory=RunnerConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def _parse_scalar(raw: str) -> Any:
    """Parse CLI override value using YAML typing (int, float, bool, None, list, str)."""
    return yaml.safe_load(raw)


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply dot-path CLI overrides like ``algorithm.params.alpha=0.1``."""
    updated = dict(data)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected format 'dotted.key=value'.")
        key_path, raw_val = item.split("=", 1)
        keys = key_path.strip().split(".")
        cursor = updated
        for key in keys[:-1]:
            if key not in cursor or not isinstance(cursor[key], dict):
                cursor[key] = {}
            else:
                cursor[key] = dict(cursor[key])
            cursor = cursor[key]
        cursor[keys[-1]] = _parse_scalar(raw_val.strip())
    return updated


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file with optional dot overrides."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file '{config_path}' must contain a YAML mapping at top level.")
    if overrides:
        raw = apply_overrides(raw, overrides)
    return ExperimentConfig.model_validate(raw)
