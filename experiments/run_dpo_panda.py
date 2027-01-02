"""Offline DPO demo on Franka Emika Panda 3D Reaching (zero critic, zero reward in loss).

Workflow:
  1. Build a critic-free MLPPolicyAgent (use_baseline=False) as reference policy π_ref.
  2. Collect matched trajectory pairs from the SAME reset seed (simulating a human
     or judge choosing which rollout ended closer to the target red sphere).
  3. Optimize DPO strictly offline on those PreferencePairs (no live simulator loop).
  4. Compare π_ref vs. π_DPO deterministically on held-out seeds.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np

import rl_gym.algorithms  # noqa: F401
import rl_gym.envs  # noqa: F401
import rl_gym.policies  # noqa: F401
from rl_gym.algorithms.dpo import DPO, PreferencePair
from rl_gym.core import ENVS, seed_everything
from rl_gym.policies.mlp import MLPPolicyAgent


def _collect_trajectory(
    env: Any,
    agent: MLPPolicyAgent,
    seed: int,
    max_steps: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    obs, info = env.reset(seed=seed)
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    total_return = 0.0
    final_dist = float(info["distance"])
    for _ in range(max_steps):
        out = agent.act(obs)
        res = env.step(out.action)
        obs_list.append(np.asarray(obs, dtype=np.float32))
        act_list.append(np.asarray(out.action, dtype=np.float32))
        total_return += float(res.info.get("raw_reward", res.reward))
        final_dist = float(res.info["distance"])
        if res.done:
            break
        obs = res.obs
    return np.stack(obs_list), np.stack(act_list), final_dist, total_return


def _eval_policy(
    env: Any,
    agent: MLPPolicyAgent,
    seeds: list[int],
    max_steps: int,
) -> tuple[float, float, float]:
    env.set_eval_mode(True)
    dists: list[float] = []
    rets: list[float] = []
    succs: list[float] = []
    for s in seeds:
        obs, info = env.reset(seed=s)
        ep_ret = 0.0
        final_dist = float(info["distance"])
        is_success = False
        for _ in range(max_steps):
            out = agent.act(obs, deterministic=True)
            res = env.step(out.action)
            ep_ret += float(res.info.get("raw_reward", res.reward))
            final_dist = float(res.info["distance"])
            is_success = bool(res.info.get("is_success", False))
            if res.done:
                break
            obs = res.obs
        dists.append(final_dist)
        rets.append(ep_ret)
        succs.append(float(is_success))
    env.set_eval_mode(False)
    return float(np.mean(rets)), float(np.mean(dists)), 100.0 * float(np.mean(succs))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline DPO on Panda 3D Reaching.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--min-gap", type=float, default=0.02)
    args = parser.parse_args()

    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    env = ENVS.build(
        "panda_reach",
        frame_skip=20,
        max_episode_steps=args.max_steps,
        action_scale=0.08,
        normalize_obs=True,
        normalize_reward=False,
    )
    try:
        agent = MLPPolicyAgent(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            is_discrete=False,
            hidden_dims=(128, 128),
            activation="tanh",
            use_baseline=False,
            seed=args.seed,
        )
        # Collect offline preference dataset: sample 2 rollouts from the SAME seed,
        # prefer the trajectory that ended closer to the target sphere (no reward scalar in DPO!).
        pairs: list[PreferencePair] = []
        attempts = 0
        while len(pairs) < args.pairs and attempts < args.pairs * 5:
            attempts += 1
            ep_seed = int(rng.integers(0, 100_000))
            obs_a, act_a, dist_a, _ = _collect_trajectory(env, agent, ep_seed, args.max_steps)
            obs_b, act_b, dist_b, _ = _collect_trajectory(env, agent, ep_seed, args.max_steps)
            if abs(dist_a - dist_b) < args.min_gap:
                continue
            if dist_a < dist_b:
                pairs.append(
                    PreferencePair(
                        chosen_obs=obs_a, chosen_act=act_a, rejected_obs=obs_b, rejected_act=act_b
                    )
                )
            else:
                pairs.append(
                    PreferencePair(
                        chosen_obs=obs_b, chosen_act=act_b, rejected_obs=obs_a, rejected_act=act_a
                    )
                )

        eval_seeds = list(range(123, 143))
        ret_before, dist_before, succ_before = _eval_policy(env, agent, eval_seeds, args.max_steps)
        print(
            f"Before DPO (π_ref) | pairs={len(pairs)} (attempts={attempts}) | "
            f"mean_return={ret_before:.2f} | final_dist={dist_before:.3f}m | "
            f"success={succ_before:.1f}%"
        )

        # Offline DPO optimization — never touches env during update!
        dpo = DPO(
            agent=agent,
            beta=args.beta,
            lr=args.lr,
            normalize_by_length=True,
            n_epochs=args.epochs,
            minibatch_size=args.batch_size,
            seed=args.seed,
        )
        metrics = dpo.update(pairs)
        ret_after, dist_after, succ_after = _eval_policy(env, agent, eval_seeds, args.max_steps)
        print(
            f"After  DPO (π_θ)   | dpo_loss={metrics['dpo_loss']:.4f} | "
            f"margin={metrics['reward_margin']:.4f} | acc={metrics['reward_accuracy']:.3f}"
        )
        print(
            f"Eval   DPO (π_θ)   | mean_return={ret_after:.2f} | "
            f"final_dist={dist_after:.3f}m | success={succ_after:.1f}%"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
