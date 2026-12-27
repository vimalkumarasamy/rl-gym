"""Config-driven training launcher shared across Phases 1–5."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

# Side-effect imports register all Phase 1 components.
import rl_gym.algorithms  # noqa: F401
import rl_gym.envs  # noqa: F401
import rl_gym.policies  # noqa: F401
import rl_gym.runners  # noqa: F401
from rl_gym.core import (
    AGENTS,
    ALGORITHMS,
    BUFFERS,
    ENVS,
    RUNNERS,
    build_logger,
    load_config,
    resolve_device,
    seed_everything,
)
from rl_gym.data import EpisodicBuffer, TabularModelBuffer  # noqa: F401


def _build_agent(agent_name: str, agent_params: dict[str, Any], env: Any, seed: int) -> Any:
    params = dict(agent_params)
    if agent_name in {"q_table", "tabular_value", "tabular_preference"}:
        if hasattr(env, "num_states"):
            params.setdefault("num_states", env.num_states)
        if hasattr(env, "num_actions"):
            params.setdefault("num_actions", env.num_actions)
    elif agent_name in {"linear_value", "linear_q"}:
        if hasattr(env, "obs_dim"):
            params.setdefault("obs_dim", env.obs_dim)
        if hasattr(env, "num_actions") and env.num_actions > 0:
            params.setdefault("num_actions", env.num_actions)
        if params.get("feature_type", "tile") == "tile":
            if "low" not in params and hasattr(env.observation_space, "low"):
                params["low"] = env.observation_space.low.tolist()
            if "high" not in params and hasattr(env.observation_space, "high"):
                params["high"] = env.observation_space.high.tolist()
    elif agent_name in {"mlp_value", "mlp_q"}:
        if hasattr(env, "obs_dim"):
            params.setdefault("obs_dim", env.obs_dim)
        if hasattr(env, "num_actions") and env.num_actions > 0:
            params.setdefault("num_actions", env.num_actions)
    elif agent_name in {"mlp_policy", "mlp_actor_critic"}:
        if hasattr(env, "obs_dim"):
            params.setdefault("obs_dim", env.obs_dim)
        if hasattr(env, "action_dim"):
            params.setdefault("action_dim", env.action_dim)
        if hasattr(env, "is_discrete_action"):
            params.setdefault("is_discrete", env.is_discrete_action)
    params.setdefault("seed", seed)
    return AGENTS.build(agent_name, **params)


def _build_algorithm(
    algo_name: str,
    algo_params: dict[str, Any],
    agent: Any,
    buffer: Any | None,
) -> Any:
    params = dict(algo_params)
    if buffer is not None and algo_name in {"dyna_q", "dqn"}:
        params["buffer"] = buffer
    return ALGORITHMS.build(algo_name, agent=agent, **params)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an rl-gym experiment from YAML config.")
    parser.add_argument("--config", required=True, help="Path to YAML experiment config.")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dot-path config override (e.g. --override algorithm.params.alpha=0.1).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, overrides=args.override)
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg.logging.output_dir) / f"{cfg.run_name}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = build_logger(cfg.logging, run_dir, cfg.run_name, full_config=cfg.model_dump())

    env = ENVS.build(cfg.env.name, **cfg.env.params)
    try:
        agent = _build_agent(cfg.agent.name, cfg.agent.params, env, cfg.seed).to(device)
        buffer = None
        if cfg.buffer is not None:
            buf_params = dict(cfg.buffer.params)
            if cfg.buffer.name in {"tabular_model", "replay"}:
                buf_params.setdefault("seed", cfg.seed)
            buffer = BUFFERS.build(cfg.buffer.name, **buf_params)

        algorithm = _build_algorithm(cfg.algorithm.name, cfg.algorithm.params, agent, buffer)
        runner = RUNNERS.get(cfg.runner.name)
        print(f"Starting '{cfg.run_name}' | device={device} | output={run_dir}")
        metrics = runner(cfg, env, agent, algorithm, buffer, logger, run_dir)
        print(f"Finished '{cfg.run_name}' | final_metrics={metrics}")
    finally:
        logger.close()
        env.close()


if __name__ == "__main__":
    main()
