"""Evaluate a saved rl-gym checkpoint using its experiment YAML config."""

from __future__ import annotations

import argparse
from typing import Any

import rl_gym.envs  # noqa: F401
import rl_gym.policies  # noqa: F401
from rl_gym.core import AGENTS, ENVS, load_checkpoint, load_config, resolve_device, seed_everything
from rl_gym.runners.planning_loop import evaluate_agent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved rl-gym checkpoint.")
    parser.add_argument("--config", required=True, help="Path to YAML experiment config.")
    parser.add_argument("--checkpoint", required=True, help="Path to .pkl checkpoint file.")
    parser.add_argument("--episodes", type=int, default=50, help="Number of eval episodes.")
    return parser.parse_args()


def _build_agent(agent_name: str, params: dict[str, Any], env: Any, seed: int) -> Any:
    full = dict(params)
    if hasattr(env, "num_states"):
        full.setdefault("num_states", env.num_states)
    if hasattr(env, "num_actions"):
        full.setdefault("num_actions", env.num_actions)
    full.setdefault("seed", seed)
    return AGENTS.build(agent_name, **full)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)

    env = ENVS.build(cfg.env.name, **cfg.env.params)
    try:
        agent = _build_agent(cfg.agent.name, cfg.agent.params, env, cfg.seed).to(device)
        meta = load_checkpoint(agent, args.checkpoint)
        metrics = evaluate_agent(
            env=env,
            agent=agent,
            num_episodes=args.episodes,
            max_steps=cfg.runner.max_steps_per_episode,
            seed=cfg.seed + 10_000,
        )
        print(f"Checkpoint metadata: {meta}")
        print(f"Eval metrics ({args.episodes} episodes): {metrics}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
