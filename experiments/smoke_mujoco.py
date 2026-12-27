"""Milestone 1 smoke test for headless MuJoCo + PyTorch MPS on Apple Silicon."""

from __future__ import annotations

import argparse

import numpy as np

from rl_gym.core.device import resolve_device
from rl_gym.envs.mujoco import MuJoCoEnvAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test MuJoCo and PyTorch device backend.")
    parser.add_argument("--env-id", default="InvertedPendulum-v5")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=200)
    args = parser.parse_args()

    # 1. PyTorch / MPS check
    device = resolve_device("auto")
    try:
        import torch

        mps_available = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        cuda_available = bool(torch.cuda.is_available())
        print(
            f"PyTorch {torch.__version__} | resolved_device={device} | "
            f"mps={mps_available} | cuda={cuda_available}"
        )
        if mps_available:
            x = torch.randn(4, 4, device="mps", dtype=torch.float32)
            y = x @ x.T
            print(f"MPS matmul OK | shape={tuple(y.shape)} | dtype={y.dtype}")
    except ImportError:
        print("PyTorch not installed — install `.[torch]` or `.[mujoco]` to test MPS.")

    # 2. Headless MuJoCo stepping check
    import mujoco

    print(f"MuJoCo {mujoco.__version__} | env_id={args.env_id}")
    env = MuJoCoEnvAdapter(env_id=args.env_id)
    try:
        returns: list[float] = []
        lengths: list[int] = []
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=42 + ep)
            ep_ret = 0.0
            steps = 0
            for _ in range(args.max_steps):
                action = env.action_space.sample()
                res = env.step(action)
                ep_ret += float(res.reward)
                steps += 1
                obs = res.obs
                if res.done:
                    break
            returns.append(ep_ret)
            lengths.append(steps)
            print(f"  ep {ep + 1}: obs_shape={obs.shape} | return={ep_ret:.2f} | steps={steps}")
        print(
            f"MuJoCo smoke test PASSED | mean_return={np.mean(returns):.2f} | "
            f"mean_length={np.mean(lengths):.1f}"
        )
        print("Note: on macOS, use `mjpython` only when opening interactive viewer windows.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
