"""Fixed-horizon on-policy rollout runner loop for PPO (and future on-policy methods)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from rl_gym.core.checkpoint import save_checkpoint
from rl_gym.core.config import ExperimentConfig
from rl_gym.core.logging import CompositeLogger
from rl_gym.core.protocols import Agent, Algorithm, EnvAdapter
from rl_gym.core.registry import RUNNERS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.runners.planning_loop import evaluate_agent


@RUNNERS.register("rollout_loop")
def run_rollout_loop(
    cfg: ExperimentConfig,
    env: EnvAdapter[Any, Any],
    agent: Agent[Any, Any],
    algorithm: Algorithm,
    buffer: Any | None,
    logger: CompositeLogger,
    run_dir: Path,
) -> MetricsDict:
    """Collect fixed-length multi-episode rollouts and run on-policy updates (e.g. PPO).

    Runner ``params``:
        rollout_steps: Transitions collected per update (default: 2048).
        total_timesteps: Total env steps across all updates (default: 100_000).
        eval_every_updates: Run deterministic evaluation every N updates (0 = off).
    """
    rollout_steps = int(cfg.runner.params.get("rollout_steps", 2048))
    total_timesteps = int(cfg.runner.params.get("total_timesteps", 100_000))
    eval_every_updates = int(cfg.runner.params.get("eval_every_updates", cfg.runner.eval_every))
    num_updates = max(1, total_timesteps // rollout_steps)

    obs, _ = env.reset(seed=cfg.seed)
    ep_return = 0.0
    ep_len = 0
    recent_returns: list[float] = []
    last_metrics: MetricsDict = {}
    global_step = 0

    for update_idx in range(1, num_updates + 1):
        batch: list[Transition[Any, Any]] = []
        for _ in range(rollout_steps):
            out = agent.act(obs)
            step_res = env.step(out.action)
            global_step += 1
            ep_return += float(step_res.info.get("raw_reward", step_res.reward))
            ep_len += 1

            batch.append(
                Transition(
                    obs=obs,
                    action=out.action,
                    reward=step_res.reward,
                    next_obs=step_res.obs,
                    terminated=step_res.terminated,
                    truncated=step_res.truncated,
                    log_prob=out.log_prob,
                    value=out.value,
                    info=dict(step_res.info),
                )
            )

            if step_res.done:
                recent_returns.append(ep_return)
                ep_return = 0.0
                ep_len = 0
                obs, _ = env.reset()
            else:
                obs = step_res.obs

        algo_metrics = algorithm.update(batch)
        window = min(len(recent_returns), 50)
        summary: MetricsDict = {
            "global_step": float(global_step),
            "episodes_done": float(len(recent_returns)),
            "mean_return_50": float(np.mean(recent_returns[-window:])) if window else 0.0,
            **algo_metrics,
        }

        if eval_every_updates > 0 and update_idx % eval_every_updates == 0:
            summary.update(
                evaluate_agent(
                    env=env,
                    agent=agent,
                    num_episodes=cfg.runner.eval_episodes,
                    max_steps=cfg.runner.max_steps_per_episode,
                    seed=cfg.seed + 10_000,
                )
            )
            # Re-sync live rollout cursor after evaluate_agent reset the environment.
            obs, _ = env.reset()
            ep_return = 0.0
            ep_len = 0

        logger.log(summary, step=update_idx, force=(update_idx == num_updates))
        last_metrics = summary

        if cfg.logging.checkpoint_every > 0 and update_idx % cfg.logging.checkpoint_every == 0:
            save_checkpoint(
                agent,
                run_dir / f"checkpoint_u{update_idx}.pkl",
                env=env,
                metadata={"run_name": cfg.run_name, "update": update_idx, "metrics": summary},
            )

    save_checkpoint(
        agent,
        run_dir / "checkpoint_final.pkl",
        env=env,
        metadata={
            "run_name": cfg.run_name,
            "updates": num_updates,
            "global_step": global_step,
            "metrics": last_metrics,
        },
    )
    return last_metrics
