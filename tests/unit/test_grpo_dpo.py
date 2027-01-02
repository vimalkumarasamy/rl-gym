"""Unit & contract tests for critic-free GRPO and offline DPO."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rl_gym.algorithms import DPO, GRPO, PreferencePair
from rl_gym.core.protocols import Algorithm
from rl_gym.core.types import Transition
from rl_gym.envs import GymBoxAdapter


@pytest.mark.parametrize("env_id", ["CartPole-v1", "Pendulum-v1"])
def test_grpo_update_discrete_and_continuous_no_critic(env_id: str) -> None:
    torch = pytest.importorskip("torch")
    from rl_gym.policies.mlp import MLPPolicyAgent

    env = GymBoxAdapter(env_id)
    try:
        agent = MLPPolicyAgent(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            is_discrete=env.is_discrete_action,
            hidden_dims=(32,),
            use_baseline=False,
            seed=7,
        )
        assert agent.value_net is None
        algo = GRPO(
            agent=agent,
            clip_eps=0.2,
            kl_coef=0.04,
            n_epochs=2,
            minibatch_size=16,
            lr=1e-3,
            seed=7,
        )
        assert isinstance(algo, Algorithm)

        batch: list[Transition] = []
        for ep_idx in range(4):
            obs, _ = env.reset(seed=0)
            for _ in range(10):
                out = agent.act(obs)
                res = env.step(out.action)
                batch.append(
                    Transition(
                        obs=obs,
                        action=out.action,
                        reward=res.reward + ep_idx * 0.5,
                        next_obs=res.obs,
                        terminated=res.terminated,
                        truncated=res.truncated,
                        log_prob=out.log_prob,
                        info={"group_id": 0, "episode_id": ep_idx},
                    )
                )
                if res.done:
                    break
                obs = res.obs

        w_before = next(agent.policy_net.parameters()).detach().clone()
        metrics = algo.update(batch)
        w_after = next(agent.policy_net.parameters()).detach().clone()

        assert not torch.allclose(w_before, w_after)
        for key in ("policy_loss", "kl_ref", "approx_kl", "clip_fraction", "entropy", "adv_std"):
            assert key in metrics
            assert math.isfinite(metrics[key])
        assert metrics["kl_ref"] >= -1e-6
        assert 0.0 <= metrics["clip_fraction"] <= 1.0
    finally:
        env.close()


def test_grpo_zero_advantage_when_group_rewards_identical() -> None:
    pytest.importorskip("torch")
    from rl_gym.policies.mlp import MLPPolicyAgent

    agent = MLPPolicyAgent(obs_dim=2, action_dim=2, is_discrete=True, use_baseline=False, seed=0)
    algo = GRPO(agent=agent, kl_coef=0.0, n_epochs=1, minibatch_size=4)
    obs = np.zeros(2, dtype=np.float32)
    batch = [
        Transition(
            obs=obs,
            action=0,
            reward=1.0,
            next_obs=obs,
            terminated=True,
            truncated=False,
            log_prob=-0.7,
            info={"group_id": 0, "episode_id": ep},
        )
        for ep in range(4)
    ]
    adv = algo._group_advantages(batch)
    assert np.allclose(adv, 0.0)


@pytest.mark.parametrize("is_discrete", [True, False])
def test_dpo_increases_preference_margin_offline(is_discrete: bool) -> None:
    torch = pytest.importorskip("torch")
    from rl_gym.policies.mlp import MLPPolicyAgent

    obs_dim = 4
    action_dim = 3 if is_discrete else 2
    agent = MLPPolicyAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        is_discrete=is_discrete,
        hidden_dims=(32,),
        use_baseline=False,
        seed=11,
    )
    assert agent.value_net is None

    rng = np.random.default_rng(11)
    pairs: list[PreferencePair] = []
    for _ in range(16):
        obs = rng.normal(size=(8, obs_dim)).astype(np.float32)
        if is_discrete:
            act_w = np.zeros(8, dtype=np.int64)
            act_l = np.ones(8, dtype=np.int64)
        else:
            act_w = np.full((8, action_dim), 0.8, dtype=np.float32)
            act_l = np.full((8, action_dim), -0.8, dtype=np.float32)
        pairs.append(
            PreferencePair(chosen_obs=obs, chosen_act=act_w, rejected_obs=obs, rejected_act=act_l)
        )

    algo = DPO(agent=agent, beta=0.5, lr=1e-2, n_epochs=6, minibatch_size=8, seed=11)
    w_before = next(agent.policy_net.parameters()).detach().clone()
    metrics = algo.update(pairs)
    w_after = next(agent.policy_net.parameters()).detach().clone()

    assert not torch.allclose(w_before, w_after)
    for key in ("dpo_loss", "chosen_reward", "rejected_reward", "reward_margin", "reward_accuracy"):
        assert key in metrics
        assert math.isfinite(metrics[key])
    assert metrics["reward_margin"] > 0.0
    assert metrics["reward_accuracy"] > 0.8
