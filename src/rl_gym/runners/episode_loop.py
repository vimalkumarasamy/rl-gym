"""Single-environment episodic/step runner loop (Bandits, MC, TD, n-step, Dyna-Q)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from rl_gym.core.checkpoint import save_checkpoint
from rl_gym.core.config import ExperimentConfig
from rl_gym.core.logging import CompositeLogger
from rl_gym.core.protocols import Agent, Algorithm, EnvAdapter
from rl_gym.core.registry import RUNNERS
from rl_gym.core.types import MetricsDict, Transition
from rl_gym.data.episodic import EpisodicBuffer
from rl_gym.runners.planning_loop import evaluate_agent


@RUNNERS.register("episode_loop")
def run_episode_loop(
    cfg: ExperimentConfig,
    env: EnvAdapter[Any, Any],
    agent: Agent[Any, Any],
    algorithm: Algorithm,
    buffer: Any | None,
    logger: CompositeLogger,
    run_dir: Path,
) -> MetricsDict:
    """Run step-wise or episodic online RL training with unified logging and checkpointing."""
    update_mode: Literal["step", "episode"] = cfg.runner.params.get("update_mode", "step")
    if update_mode == "episode" and buffer is None:
        buffer = EpisodicBuffer()

    recent_returns: list[float] = []
    recent_lengths: list[int] = []
    recent_optimal: list[float] = []
    last_metrics: MetricsDict = {}
    global_step = 0

    for episode in range(1, cfg.runner.num_episodes + 1):
        obs, _ = env.reset(seed=cfg.seed + episode if episode == 1 else None)
        out = agent.act(obs)
        action = out.action
        log_prob = out.log_prob

        ep_return = 0.0
        ep_len = 0
        ep_metrics: MetricsDict = {}
        if update_mode == "episode" and buffer is not None:
            buffer.reset()

        for _ in range(cfg.runner.max_steps_per_episode):
            step_res = env.step(action)
            global_step += 1
            ep_len += 1
            ep_return += float(step_res.reward)
            if "is_optimal" in step_res.info:
                recent_optimal.append(float(step_res.info["is_optimal"]))

            info = dict(step_res.info)
            if not step_res.terminated:
                next_out = agent.act(step_res.obs)
                next_action = next_out.action
                next_log_prob = next_out.log_prob
                info["next_action"] = next_action
            else:
                next_action = None
                next_log_prob = None

            tr = Transition(
                obs=obs,
                action=action,
                reward=step_res.reward,
                next_obs=step_res.obs,
                terminated=step_res.terminated,
                truncated=step_res.truncated,
                log_prob=log_prob,
                value=out.value,
                info=info,
            )

            if update_mode == "step":
                ep_metrics = algorithm.update(tr)
            elif buffer is not None:
                buffer.add(tr)

            obs = step_res.obs
            if step_res.done:
                break
            action = next_action
            log_prob = next_log_prob
            out = next_out

        if update_mode == "episode" and buffer is not None:
            ep_metrics = algorithm.update(buffer.sample())

        if hasattr(agent, "decay_epsilon"):
            agent.decay_epsilon()

        recent_returns.append(ep_return)
        recent_lengths.append(ep_len)
        window = min(len(recent_returns), 50)
        summary: MetricsDict = {
            "episode_return": ep_return,
            "mean_return_50": float(np.mean(recent_returns[-window:])),
            "episode_length": float(ep_len),
            "global_step": float(global_step),
            **ep_metrics,
        }
        if hasattr(agent, "epsilon"):
            summary["epsilon"] = float(agent.epsilon)
        if recent_optimal:
            summary["optimal_action_rate"] = float(np.mean(recent_optimal[-window:]))

        if cfg.runner.eval_every > 0 and episode % cfg.runner.eval_every == 0:
            summary.update(
                evaluate_agent(
                    env=env,
                    agent=agent,
                    num_episodes=cfg.runner.eval_episodes,
                    max_steps=cfg.runner.max_steps_per_episode,
                    seed=cfg.seed + 10_000,
                )
            )

        logger.log(summary, step=episode, force=(episode == cfg.runner.num_episodes))
        last_metrics = summary

        if cfg.logging.checkpoint_every > 0 and episode % cfg.logging.checkpoint_every == 0:
            save_checkpoint(
                agent,
                run_dir / f"checkpoint_ep{episode}.pkl",
                env=env,
                metadata={"run_name": cfg.run_name, "episode": episode, "metrics": summary},
            )

    save_checkpoint(
        agent,
        run_dir / "checkpoint_final.pkl",
        env=env,
        metadata={
            "run_name": cfg.run_name,
            "episode": cfg.runner.num_episodes,
            "metrics": last_metrics,
        },
    )
    return last_metrics
