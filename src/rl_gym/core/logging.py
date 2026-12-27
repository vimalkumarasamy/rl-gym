"""Unified structured experiment logger supporting console, JSONL, TensorBoard, and W&B."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from rl_gym.core.config import LoggingConfig
from rl_gym.core.protocols import Logger
from rl_gym.core.types import MetricsDict


class ConsoleLogger:
    """Human-readable terminal metrics logger."""

    def log(self, metrics: MetricsDict, step: int) -> None:
        formatted = " | ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()
        )
        print(f"[step {step:>6d}] {formatted}")

    def close(self) -> None:
        pass


class JsonlLogger:
    """Zero-dependency structured JSONL metrics writer."""

    def __init__(self, run_dir: Path) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        self.path = run_dir / "metrics.jsonl"
        self._file = self.path.open("a", encoding="utf-8")

    def log(self, metrics: MetricsDict, step: int) -> None:
        record = {"step": step, "time": time.time(), **metrics}
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


class TensorBoardLogger:
    """Optional TensorBoard scalar writer (requires `viz` extra)."""

    def __init__(self, run_dir: Path) -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as exc:
            raise RuntimeError(
                "TensorBoard logging requires `tensorboard` (and `torch`). "
                "Install with `pip install -e '.[viz,torch]'`."
            ) from exc
        self._writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    def log(self, metrics: MetricsDict, step: int) -> None:
        for key, value in metrics.items():
            self._writer.add_scalar(key, value, global_step=step)

    def close(self) -> None:
        self._writer.close()


class WandbLogger:
    """Optional Weights & Biases logger (requires `wandb` extra)."""

    def __init__(self, project: str, run_name: str, config: dict[str, Any] | None = None) -> None:
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError(
                "W&B logging requires `wandb`. Install with `pip install -e '.[wandb]'`."
            ) from exc
        self._run = wandb.init(project=project, name=run_name, config=config)

    def log(self, metrics: MetricsDict, step: int) -> None:
        self._run.log(metrics, step=step)

    def close(self) -> None:
        self._run.finish()


class CompositeLogger:
    """Fans metrics out to one or more Logger backends."""

    def __init__(self, loggers: list[Logger], log_every: int = 1) -> None:
        self.loggers = loggers
        self.log_every = max(1, log_every)

    def log(self, metrics: MetricsDict, step: int, *, force: bool = False) -> None:
        if not force and (step % self.log_every != 0):
            return
        for logger in self.loggers:
            logger.log(metrics, step)

    def close(self) -> None:
        for logger in self.loggers:
            logger.close()


def build_logger(
    cfg: LoggingConfig,
    run_dir: Path,
    run_name: str,
    full_config: dict[str, Any] | None = None,
) -> CompositeLogger:
    """Instantiate configured logger backends."""
    backends: list[Logger] = []
    for name in cfg.backends:
        if name == "console":
            backends.append(ConsoleLogger())
        elif name == "jsonl":
            backends.append(JsonlLogger(run_dir))
        elif name == "tensorboard":
            backends.append(TensorBoardLogger(run_dir))
        elif name == "wandb":
            project = cfg.wandb_project or "rl-gym"
            backends.append(WandbLogger(project=project, run_name=run_name, config=full_config))
        else:
            raise ValueError(f"Unknown logger backend: {name}")
    return CompositeLogger(backends, log_every=cfg.log_every)
