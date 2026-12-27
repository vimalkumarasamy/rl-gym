"""Textbook sanity tests for U of A Course 1 (Bandits, DP) and Course 2 (MC, TD, Dyna-Q)."""

from __future__ import annotations

import numpy as np

from rl_gym.algorithms import (
    SARSA,
    TD0,
    DynaQ,
    EpsilonGreedyBandit,
    ExpectedSARSA,
    FirstVisitMCPrediction,
    GradientBandit,
    IterativePolicyEvaluation,
    MCControl,
    NStepSARSA,
    OffPolicyMC,
    PolicyIteration,
    QLearning,
    UCBBandit,
    ValueIteration,
)
from rl_gym.core.types import Transition
from rl_gym.data import EpisodicBuffer, TabularModelBuffer
from rl_gym.envs import (
    BanditEnvAdapter,
    DynaMazeEnvAdapter,
    GridworldEnvAdapter,
    GymDiscreteAdapter,
)
from rl_gym.policies import QTableAgent, TabularPreferenceAgent, TabularValueAgent
from rl_gym.runners.planning_loop import evaluate_agent


def _run_step_episode(env, agent, algo, max_steps: int = 500) -> tuple[float, int]:
    obs, _ = env.reset()
    out = agent.act(obs)
    action = out.action
    total_r = 0.0
    steps = 0
    for _ in range(max_steps):
        res = env.step(action)
        total_r += float(res.reward)
        steps += 1
        info = dict(res.info)
        if not res.done:
            next_out = agent.act(res.obs)
            info["next_action"] = next_out.action
        algo.update(
            Transition(
                obs=obs,
                action=action,
                reward=res.reward,
                next_obs=res.obs,
                terminated=res.terminated,
                truncated=res.truncated,
                log_prob=out.log_prob,
                info=info,
            )
        )
        obs = res.obs
        if res.done:
            break
        action = info["next_action"]
        out = next_out
    return total_r, steps


def _run_episodic(env, agent, algo, max_steps: int = 200) -> float:
    buf = EpisodicBuffer()
    obs, _ = env.reset()
    total_r = 0.0
    for _ in range(max_steps):
        out = agent.act(obs)
        res = env.step(out.action)
        total_r += float(res.reward)
        buf.add(
            Transition(
                obs=obs,
                action=out.action,
                reward=res.reward,
                next_obs=res.obs,
                terminated=res.terminated,
                truncated=res.truncated,
                log_prob=out.log_prob,
            )
        )
        obs = res.obs
        if res.done:
            break
    algo.update(buf.sample())
    return total_r


def test_bandits_identify_best_arm() -> None:
    for mode, agent_cls, algo_fn in [
        (
            "eps",
            lambda: QTableAgent(1, 5, epsilon=0.1, exploration="epsilon_greedy", seed=1),
            lambda a: EpsilonGreedyBandit(a),
        ),
        (
            "ucb",
            lambda: QTableAgent(1, 5, exploration="ucb", ucb_c=1.5, seed=2),
            lambda a: UCBBandit(a),
        ),
        (
            "grad",
            lambda: TabularPreferenceAgent(1, 5, seed=3),
            lambda a: GradientBandit(a, alpha=0.2, use_baseline=True),
        ),
    ]:
        env = BanditEnvAdapter(k=5, reward_std=0.2, seed=0)
        env.true_values = np.array([-1.0, 0.0, 3.0, 0.5, -0.5], dtype=np.float64)
        agent = agent_cls()
        algo = algo_fn(agent)
        for _ in range(250):
            _run_step_episode(env, agent, algo, max_steps=1)
        chosen = agent.act(0, deterministic=True).action
        assert chosen == 2, f"{mode} bandit picked arm {chosen} instead of optimal arm 2"


def test_dp_policy_and_value_iteration_match_frozenlake() -> None:
    env = GymDiscreteAdapter("FrozenLake-v1", is_slippery=True)
    try:
        pi_agent = TabularValueAgent(env.num_states, env.num_actions)
        vi_agent = TabularValueAgent(env.num_states, env.num_actions)

        PolicyIteration(pi_agent, gamma=0.99, theta=1e-10).solve(env)
        ValueIteration(vi_agent, gamma=0.99, theta=1e-10).solve(env)

        assert np.allclose(pi_agent.v_table, vi_agent.v_table, atol=1e-6)
        assert np.mean(vi_agent.v_table) > 0.3

        # Re-evaluating optimal policy should recover the same value function.
        eval_agent = TabularValueAgent(env.num_states, env.num_actions)
        eval_agent.policy = vi_agent.policy.copy()
        IterativePolicyEvaluation(eval_agent, gamma=0.99, theta=1e-10).solve(env)
        assert np.allclose(eval_agent.v_table, vi_agent.v_table, atol=1e-6)
    finally:
        env.close()


def test_mc_and_td0_prediction_converge_near_dp() -> None:
    env = GridworldEnvAdapter(height=3, width=3, step_reward=-1.0, goal_reward=0.0, seed=42)
    dp_agent = TabularValueAgent(env.num_states, env.num_actions)
    IterativePolicyEvaluation(dp_agent, gamma=0.95, theta=1e-10).solve(env)

    mc_agent = TabularValueAgent(env.num_states, env.num_actions, seed=1)
    mc_algo = FirstVisitMCPrediction(mc_agent, gamma=0.95)
    for _ in range(400):
        _run_episodic(env, mc_agent, mc_algo, max_steps=100)

    td_agent = TabularValueAgent(env.num_states, env.num_actions, seed=2)
    td_algo = TD0(td_agent, alpha=0.05, gamma=0.95)
    for _ in range(400):
        _run_step_episode(env, td_agent, td_algo, max_steps=100)

    start_true = dp_agent.v_table[0]
    assert abs(mc_agent.v_table[0] - start_true) < 2.5
    assert abs(td_agent.v_table[0] - start_true) < 2.5


def test_mc_control_and_off_policy_mc_solve_gridworld() -> None:
    env = GridworldEnvAdapter(height=3, width=3, step_reward=-1.0, goal_reward=0.0, seed=0)

    on_agent = QTableAgent(env.num_states, env.num_actions, epsilon=0.2, seed=10)
    on_algo = MCControl(on_agent, gamma=0.95)
    for _ in range(300):
        _run_episodic(env, on_agent, on_algo, max_steps=60)
    on_eval = evaluate_agent(env, on_agent, num_episodes=5, max_steps=20, seed=1)
    assert on_eval["eval_mean_return"] == -3.0  # optimal Manhattan distance 4 steps -> 3x(-1)+0

    # Initialize pessimistically so unvisited actions do not dominate the greedy target policy.
    off_agent = QTableAgent(
        env.num_states, env.num_actions, initial_value=-10.0, epsilon=0.5, seed=11
    )
    off_algo = OffPolicyMC(off_agent, gamma=0.95)
    for _ in range(500):
        _run_episodic(env, off_agent, off_algo, max_steps=60)
    off_eval = evaluate_agent(env, off_agent, num_episodes=5, max_steps=20, seed=1)
    assert off_eval["eval_mean_return"] == -3.0


def test_cliffwalking_sarsa_vs_qlearning_and_expected_sarsa() -> None:
    env = GymDiscreteAdapter("CliffWalking-v1")
    try:
        sarsa_agent = QTableAgent(env.num_states, env.num_actions, epsilon=0.1, seed=0)
        ql_agent = QTableAgent(env.num_states, env.num_actions, epsilon=0.1, seed=0)
        es_agent = QTableAgent(env.num_states, env.num_actions, epsilon=0.1, seed=0)

        sarsa = SARSA(sarsa_agent, alpha=0.5, gamma=1.0)
        ql = QLearning(ql_agent, alpha=0.5, gamma=1.0)
        es = ExpectedSARSA(es_agent, alpha=0.5, gamma=1.0)

        sarsa_rets, ql_rets, es_rets = [], [], []
        for _ in range(500):
            sarsa_rets.append(_run_step_episode(env, sarsa_agent, sarsa, max_steps=500)[0])
            ql_rets.append(_run_step_episode(env, ql_agent, ql, max_steps=500)[0])
            es_rets.append(_run_step_episode(env, es_agent, es, max_steps=500)[0])

        # Textbook result: under ε=0.1 online control, SARSA & Expected SARSA earn higher
        # online return (safe path) than Q-learning (which hugs the cliff edge).
        assert np.mean(sarsa_rets[-200:]) > np.mean(ql_rets[-200:])
        assert np.mean(es_rets[-200:]) > np.mean(ql_rets[-200:])

        # Greedy evaluation of Q-learning achieves the optimal cliff-edge return (-13).
        ql_eval = evaluate_agent(env, ql_agent, num_episodes=5, max_steps=100, seed=0)
        assert ql_eval["eval_mean_return"] == -13.0
    finally:
        env.close()


def test_n_step_sarsa_learns_gridworld() -> None:
    env = GridworldEnvAdapter(height=4, width=4, step_reward=-1.0, goal_reward=0.0, seed=0)
    agent = QTableAgent(env.num_states, env.num_actions, epsilon=0.15, seed=7)
    algo = NStepSARSA(agent, n=4, alpha=0.2, gamma=0.99)
    for _ in range(250):
        _run_episodic(env, agent, algo, max_steps=100)
    eval_res = evaluate_agent(env, agent, num_episodes=5, max_steps=30, seed=0)
    assert eval_res["eval_mean_return"] == -5.0  # optimal 6 steps on 4x4 grid


def test_dyna_q_planning_beats_model_free_q_learning() -> None:
    env0 = DynaMazeEnvAdapter(max_steps=500, seed=42)
    env50 = DynaMazeEnvAdapter(max_steps=500, seed=42)

    q_only_agent = QTableAgent(env0.num_states, env0.num_actions, epsilon=0.1, seed=42)
    dyna_agent = QTableAgent(env50.num_states, env50.num_actions, epsilon=0.1, seed=42)

    q_only = DynaQ(
        q_only_agent,
        buffer=TabularModelBuffer(seed=42),
        alpha=0.1,
        gamma=0.95,
        planning_steps=0,
    )
    dyna50 = DynaQ(
        dyna_agent,
        buffer=TabularModelBuffer(seed=42),
        alpha=0.1,
        gamma=0.95,
        planning_steps=50,
    )

    q_only_lens, dyna_lens = [], []
    for _ in range(25):
        q_only_lens.append(_run_step_episode(env0, q_only_agent, q_only, max_steps=500)[1])
        dyna_lens.append(_run_step_episode(env50, dyna_agent, dyna50, max_steps=500)[1])

    # Textbook result (Sutton & Barto Fig. 8.2): Dyna-Q solves the maze in far fewer steps.
    assert np.mean(dyna_lens) < np.mean(q_only_lens)
    eval_dyna = evaluate_agent(env50, dyna_agent, num_episodes=5, max_steps=100, seed=0)
    assert eval_dyna["eval_mean_return"] == 1.0
    assert eval_dyna["eval_mean_length"] <= 16.0
