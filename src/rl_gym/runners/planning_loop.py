"""Iterative planning loop for exact-model Dynamic Programming algorithms."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from rl_gym.core.checkpoint import save_checkpoint
from rl_gym.core.config import ExperimentConfig
from rl_gym.core.logging import CompositeLogger
from rl_gym.core.protocols import Agent, DiscreteMDPAdapter, PlanningAlgorithm
from rl_gym.core.registry import RUNNERS
from rl_gym.core.types import MetricsDict


def evaluate_agent(
    env: Any,
    agent: Agent[Any, Any],
    num_episodes: int = 20,
    max_steps: int = 1000,
    seed: int = 0,
) -> MetricsDict:
    """Run deterministic evaluation episodes and return summary metrics."""
    has_eval_mode = hasattr(env, "set_eval_mode")
    if has_eval_mode:
        env.set_eval_mode(True)
    returns: list[float] = []
    lengths: list[int] = []
    try:
        for ep in range(num_episodes):
            obs, _ = env.reset(seed=seed + ep)
            ep_return = 0.0
            steps = 0
            for _ in range(max_steps):
                action = agent.act(obs, deterministic=True).action
                result = env.step(action)
                ep_return += float(result.reward)
                steps += 1
                obs = result.obs
                if result.done:
                    break
            returns.append(ep_return)
            lengths.append(steps)
    finally:
        if has_eval_mode:
            env.set_eval_mode(False)
    return {
        "eval_mean_return": float(np.mean(returns)),
        "eval_std_return": float(np.std(returns)),
        "eval_mean_length": float(np.mean(lengths)),
    }


@RUNNERS.register("planning_loop")
def run_planning_loop(
    cfg: ExperimentConfig,
    env: DiscreteMDPAdapter,
    agent: Agent[int, int],
    algorithm: PlanningAlgorithm,
    buffer: Any | None,
    logger: CompositeLogger,
    run_dir: Path,
) -> MetricsDict:
    """Execute a PlanningAlgorithm against a DiscreteMDPAdapter and optionally evaluate."""
    metrics = algorithm.solve(env)

    if cfg.runner.eval_episodes > 0:
        eval_metrics = evaluate_agent(
            env=env,
            agent=agent,
            num_episodes=cfg.runner.eval_episodes,
            max_steps=cfg.runner.max_steps_per_episode,
            seed=cfg.seed + 10_000,
        )
        metrics.update(eval_metrics)

    logger.log(metrics, step=1, force=True)
    save_checkpoint(
        agent,
        run_dir / "checkpoint_final.pkl",
        metadata={"run_name": cfg.run_name, "metrics": metrics},
    )
    return metrics
