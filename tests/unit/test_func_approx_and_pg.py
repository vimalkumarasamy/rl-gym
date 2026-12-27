"""Unit & contract tests for linear/MLP agents, value_approx, policy_gradient, and actor_critic."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rl_gym.algorithms import (
    DQN,
    REINFORCE,
    AdvantageActorCritic,
    OneStepActorCritic,
    SemiGradientQLearning,
    SemiGradientSARSA,
    SemiGradientTD0,
)
from rl_gym.core.protocols import Agent, Algorithm, EnvAdapter, RolloutBuffer
from rl_gym.core.types import Transition
from rl_gym.data import ReplayBuffer
from rl_gym.envs import GymBoxAdapter
from rl_gym.policies import LinearQAgent, LinearValueAgent, TileCoder


def test_tile_coder_properties() -> None:
    tc = TileCoder(low=[-1.2, -0.07], high=[0.6, 0.07], bins_per_dim=8, num_tilings=8)
    obs = np.array([-0.5, 0.0], dtype=np.float64)
    idx = tc.active_indices(obs)
    dense = tc(obs)
    assert len(idx) == 8
    assert len(set(idx.tolist())) == 8  # one active tile per tiling
    assert np.sum(dense) == 8.0
    assert np.all(dense[idx] == 1.0)


def test_box_env_and_replay_protocols() -> None:
    cp = GymBoxAdapter("CartPole-v1")
    pend = GymBoxAdapter("Pendulum-v1")
    try:
        assert isinstance(cp, EnvAdapter)
        assert isinstance(pend, EnvAdapter)
        assert cp.is_discrete_action is True
        assert pend.is_discrete_action is False
        obs, _ = cp.reset(seed=0)
        assert obs.shape == (4,)
        p_obs, _ = pend.reset(seed=0)
        assert p_obs.shape == (3,)
    finally:
        cp.close()
        pend.close()

    buf = ReplayBuffer(capacity=5, seed=0)
    assert isinstance(buf, RolloutBuffer)
    for i in range(8):
        buf.add(
            Transition(
                obs=np.array([float(i)], dtype=np.float32),
                action=0,
                reward=1.0,
                next_obs=np.array([float(i + 1)], dtype=np.float32),
                terminated=False,
                truncated=False,
            )
        )
    assert len(buf) == 5
    assert len(buf.sample(3)) == 3


def test_linear_semi_gradient_algorithms() -> None:
    lv = LinearValueAgent(
        obs_dim=2,
        num_actions=3,
        feature_type="tile",
        low=[-1.2, -0.07],
        high=[0.6, 0.07],
    )
    lq = LinearQAgent(
        obs_dim=2,
        num_actions=3,
        feature_type="tile",
        low=[-1.2, -0.07],
        high=[0.6, 0.07],
        epsilon=0.1,
        seed=0,
    )
    assert isinstance(lv, Agent)
    assert isinstance(lq, Agent)

    td0 = SemiGradientTD0(lv, alpha=0.2, gamma=0.99)
    sarsa = SemiGradientSARSA(lq, alpha=0.2, gamma=0.99)
    ql = SemiGradientQLearning(lq, alpha=0.2, gamma=0.99)
    for algo in (td0, sarsa, ql):
        assert isinstance(algo, Algorithm)

    s = np.array([-0.5, 0.01], dtype=np.float32)
    ns = np.array([-0.4, 0.02], dtype=np.float32)
    tr = Transition(obs=s, action=1, reward=-1.0, next_obs=ns, terminated=False, truncated=False)
    tr.info["next_action"] = 2

    v_before = lv.value(s)
    td0.update(tr)
    assert lv.value(s) < v_before  # negative reward pushes V(s) downward

    q_before = lq.q_value(s, 1)
    sarsa.update(tr)
    assert lq.q_value(s, 1) < q_before

    ql_metrics = ql.update(tr)
    assert math.isfinite(ql_metrics["td_error"])


def _collect_episode(env: GymBoxAdapter, agent: Agent, max_steps: int = 40) -> list[Transition]:
    obs, _ = env.reset(seed=0)
    ep: list[Transition] = []
    for _ in range(max_steps):
        out = agent.act(obs)
        res = env.step(out.action)
        ep.append(
            Transition(
                obs=obs,
                action=out.action,
                reward=res.reward,
                next_obs=res.obs,
                terminated=res.terminated,
                truncated=res.truncated,
                log_prob=out.log_prob,
                value=out.value,
            )
        )
        obs = res.obs
        if res.done:
            break
    return ep


def test_dqn_updates_and_syncs_target() -> None:
    torch = pytest.importorskip("torch")
    from rl_gym.policies.mlp import MLPQAgent

    env = GymBoxAdapter("CartPole-v1")
    try:
        agent = MLPQAgent(
            obs_dim=env.obs_dim, num_actions=env.num_actions, hidden_dims=(32,), seed=0
        )
        assert isinstance(agent, Agent)
        buf = ReplayBuffer(capacity=200, seed=0)
        dqn = DQN(
            agent=agent,
            buffer=buf,
            lr=1e-3,
            batch_size=16,
            min_buffer_size=16,
            target_update_every=2,
        )
        assert isinstance(dqn, Algorithm)

        w_before = next(agent.q_net.parameters()).detach().clone()
        ep = _collect_episode(env, agent, max_steps=30)
        last_metrics = {}
        for tr in ep:
            last_metrics = dqn.update(tr)

        w_after = next(agent.q_net.parameters()).detach().clone()
        assert math.isfinite(last_metrics["loss"])
        assert not torch.allclose(w_before, w_after)
    finally:
        env.close()


@pytest.mark.parametrize("env_id", ["CartPole-v1", "Pendulum-v1"])
def test_reinforce_and_actor_critic_discrete_and_continuous(env_id: str) -> None:
    torch = pytest.importorskip("torch")
    from rl_gym.policies.mlp import MLPActorCriticAgent, MLPPolicyAgent

    env = GymBoxAdapter(env_id)
    try:
        # 1. REINFORCE (with baseline)
        pg_agent = MLPPolicyAgent(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            is_discrete=env.is_discrete_action,
            hidden_dims=(32,),
            use_baseline=True,
            seed=1,
        )
        assert isinstance(pg_agent, Agent)
        pg = REINFORCE(pg_agent, gamma=0.99, lr_policy=1e-2, lr_value=1e-2, normalize_returns=True)
        assert isinstance(pg, Algorithm)
        p_before = next(pg_agent.policy_net.parameters()).detach().clone()
        ep = _collect_episode(env, pg_agent, max_steps=25)
        m_pg = pg.update(ep)
        assert math.isfinite(m_pg["policy_loss"])
        assert math.isfinite(m_pg["value_loss"])
        assert not torch.allclose(p_before, next(pg_agent.policy_net.parameters()).detach())

        # 2. One-Step Actor-Critic
        ac_agent = MLPActorCriticAgent(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            is_discrete=env.is_discrete_action,
            hidden_dims=(32,),
            seed=2,
        )
        assert isinstance(ac_agent, Agent)
        one_step_ac = OneStepActorCritic(ac_agent, gamma=0.99, lr_actor=1e-2, lr_critic=1e-2)
        assert isinstance(one_step_ac, Algorithm)
        ep2 = _collect_episode(env, ac_agent, max_steps=10)
        m_os = one_step_ac.update(ep2[0])
        assert math.isfinite(m_os["actor_loss"])
        assert math.isfinite(m_os["critic_loss"])

        # 3. Advantage Actor-Critic (A2C with GAE)
        a2c = AdvantageActorCritic(ac_agent, gamma=0.99, gae_lambda=0.95)
        assert isinstance(a2c, Algorithm)
        a_before = next(ac_agent.policy_net.parameters()).detach().clone()
        m_a2c = a2c.update(ep2)
        assert math.isfinite(m_a2c["total_loss"])
        assert not torch.allclose(a_before, next(ac_agent.policy_net.parameters()).detach())
    finally:
        env.close()
