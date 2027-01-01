"""View or record a trained MuJoCo checkpoint (supports obs_rms normalization).

Record headless GIF (or MP4 when ffmpeg / imageio-ffmpeg is installed):
    .venv/bin/python experiments/record_mujoco.py \
        --config configs/ppo/ppo_hopper_1m.yaml \
        --checkpoint outputs/<run_dir>/checkpoint_final.pkl \
        --output outputs/<run_dir>/hopper_rollout.gif

Open interactive 3D viewer on macOS (requires mjpython):
    .venv/bin/mjpython experiments/record_mujoco.py \
        --mode view \
        --config configs/ppo/ppo_hopper_1m.yaml \
        --checkpoint outputs/<run_dir>/checkpoint_final.pkl
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

import rl_gym.envs  # noqa: F401
import rl_gym.policies  # noqa: F401
from rl_gym.core import AGENTS, ENVS, load_checkpoint, load_config, resolve_device, seed_everything


def _build_agent(agent_name: str, params: dict[str, Any], env: Any, seed: int) -> Any:
    full = dict(params)
    if agent_name in {"mlp_value", "mlp_q"}:
        if hasattr(env, "obs_dim"):
            full.setdefault("obs_dim", env.obs_dim)
        if hasattr(env, "num_actions") and env.num_actions > 0:
            full.setdefault("num_actions", env.num_actions)
    elif agent_name in {"mlp_policy", "mlp_actor_critic"}:
        if hasattr(env, "obs_dim"):
            full.setdefault("obs_dim", env.obs_dim)
        if hasattr(env, "action_dim"):
            full.setdefault("action_dim", env.action_dim)
        if hasattr(env, "is_discrete_action"):
            full.setdefault("is_discrete", env.is_discrete_action)
    full.setdefault("seed", seed)
    return AGENTS.build(agent_name, **full)


def _save_frames(frames: list[np.ndarray], output_path: Path, fps: int) -> Path:
    import imageio.v2 as imageio

    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()

    if suffix == ".mp4":
        try:
            imageio.mimsave(str(output_path), frames, fps=fps)
            return output_path
        except Exception as exc:
            fallback = output_path.with_suffix(".gif")
            print(
                f"MP4 encoding unavailable ({exc}). "
                f"Install `imageio-ffmpeg` or `ffmpeg` for MP4. Falling back to {fallback}."
            )
            output_path = fallback

    # Downsample slightly for crisp, reasonably sized GIFs if very long.
    gif_frames = frames[::2] if len(frames) > 400 else frames
    gif_fps = max(1, fps // 2) if len(frames) > 400 else fps
    imageio.mimsave(str(output_path), gif_frames, fps=gif_fps, loop=0)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="View or record a trained MuJoCo policy.")
    parser.add_argument("--config", required=True, help="Path to YAML experiment config.")
    parser.add_argument("--checkpoint", required=True, help="Path to .pkl checkpoint file.")
    parser.add_argument("--mode", choices=("record", "view"), default="record")
    parser.add_argument("--episodes", type=int, default=2, help="Episodes to play/record.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max episode steps.")
    parser.add_argument("--output", default=None, help="Output .gif/.mp4 path (record mode).")
    parser.add_argument("--fps", type=int, default=30, help="Frame rate for recorded video.")
    parser.add_argument("--frame-skip", type=int, default=2, help="Save 1 of every N env frames.")
    parser.add_argument("--seed", type=int, default=123, help="Starting rollout seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed_everything(args.seed)
    device = resolve_device(cfg.device)

    env_params = dict(cfg.env.params)
    env_params["render_mode"] = "human" if args.mode == "view" else "rgb_array"
    env = ENVS.build(cfg.env.name, **env_params)
    try:
        agent = _build_agent(cfg.agent.name, cfg.agent.params, env, cfg.seed).to(device)
        meta = load_checkpoint(agent, args.checkpoint, env=env)
        has_obs_rms = bool(meta.get("has_obs_rms", False))
        if getattr(env, "normalize_obs", False) and not has_obs_rms:
            print(
                "WARNING: Config enables normalize_obs=true, but this checkpoint has no saved "
                "obs_rms statistics (pre-upgrade checkpoint). Re-train to save obs_rms."
            )
        if hasattr(env, "set_eval_mode"):
            env.set_eval_mode(True)

        max_steps = args.max_steps or cfg.runner.max_steps_per_episode
        frames: list[np.ndarray] = []
        render_fn = getattr(env, "render", None) or env._env.render

        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            ep_ret = 0.0
            steps = 0
            last_info: dict[str, Any] = {}
            for step in range(max_steps):
                if args.mode == "record" and (step % max(1, args.frame_skip) == 0):
                    frame = render_fn()
                    if frame is not None:
                        frames.append(np.asarray(frame))
                action = agent.act(obs, deterministic=True).action
                res = env.step(action)
                ep_ret += float(res.info.get("raw_reward", res.reward))
                last_info = res.info
                steps += 1
                obs = res.obs
                if res.done:
                    break
            extra = ""
            if "distance" in last_info:
                extra += f" | final_dist={last_info['distance']:.3f}m"
            if "is_success" in last_info:
                extra += f" | success={last_info['is_success']}"
            print(f"Episode {ep + 1}: return={ep_ret:.2f} | length={steps}{extra}")

        if args.mode == "record":
            if not frames:
                raise RuntimeError("No frames were captured from the environment renderer.")
            ckpt_path = Path(args.checkpoint)
            out_path = (
                Path(args.output)
                if args.output
                else ckpt_path.with_name(f"{ckpt_path.stem}_rollout.gif")
            )
            saved = _save_frames(frames, out_path, fps=args.fps)
            print(f"Saved {len(frames)} captured frames -> {saved}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
