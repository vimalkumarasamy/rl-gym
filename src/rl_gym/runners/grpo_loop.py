"""Group-rollout runner for critic-free GRPO (same seeded start state per group)."""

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


@RUNNERS.register("grpo_loop")
def run_grpo_loop(
    cfg: ExperimentConfig,
    env: EnvAdapter[Any, Any],
    agent: Agent[Any, Any],
    algorithm: Algorithm,
    buffer: Any | None,
    logger: CompositeLogger,
    run_dir: Path,
) -> MetricsDict:
    """Sample groups of G rollouts from identical reset seeds and run GRPO updates.

    Runner ``params``:
        groups_per_update: Distinct start seeds sampled per update (default: 4).
        group_size: Number of rollouts G sampled per start seed (default: 8).
        total_updates: Total GRPO updates to run (default: 100).
        eval_every_updates: Run deterministic evaluation every N updates (0 = off).
    """
    groups_per_update = int(cfg.runner.params.get("groups_per_update", 4))
    group_size = int(cfg.runner.params.get("group_size", 8))
    total_updates = int(cfg.runner.params.get("total_updates", 100))
    eval_every_updates = int(cfg.runner.params.get("eval_every_updates", cfg.runner.eval_every))
    max_steps = int(cfg.runner.max_steps_per_episode)

    rng = np.random.default_rng(cfg.seed)
    recent_returns: list[float] = []
    last_metrics: MetricsDict = {}
    global_step = 0

    for update_idx in range(1, total_updates + 1):
        batch: list[Transition[Any, Any]] = []
        for g_idx in range(groups_per_update):
            group_seed = int(rng.integers(0, 1_000_000))
            for ep_idx in range(group_size):
                obs, _ = env.reset(seed=group_seed)
                ep_return = 0.0
                for _ in range(max_steps):
                    out = agent.act(obs)
                    step_res = env.step(out.action)
                    global_step += 1
                    ep_return += float(step_res.info.get("raw_reward", step_res.reward))

                    info = dict(step_res.info)
                    info["group_id"] = g_idx
                    info["episode_id"] = ep_idx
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
                            info=info,
                        )
                    )
                    if step_res.done:
                        break
                    obs = step_res.obs
                recent_returns.append(ep_return)

        algo_metrics = algorithm.update(batch)
        window = min(len(recent_returns), groups_per_update * group_size * 2)
        summary: MetricsDict = {
            "global_step": float(global_step),
            "episodes_done": float(len(recent_returns)),
            "mean_return_recent": float(np.mean(recent_returns[-window:])) if window else 0.0,
            **algo_metrics,
        }

        if eval_every_updates > 0 and update_idx % eval_every_updates == 0:
            summary.update(
                evaluate_agent(
                    env=env,
                    agent=agent,
                    num_episodes=cfg.runner.eval_episodes,
                    max_steps=max_steps,
                    seed=cfg.seed + 10_000,
                )
            )

        logger.log(summary, step=update_idx, force=(update_idx == total_updates))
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
            "updates": total_updates,
            "global_step": global_step,
            "metrics": last_metrics,
        },
    )
    return last_metrics
