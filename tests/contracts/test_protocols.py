"""Protocol conformance tests for all Milestone 1 components."""

from __future__ import annotations

from pathlib import Path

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
from rl_gym.core.logging import ConsoleLogger, JsonlLogger
from rl_gym.core.protocols import (
    Agent,
    Algorithm,
    DiscreteMDPAdapter,
    EnvAdapter,
    Logger,
    PlanningAlgorithm,
    RolloutBuffer,
)
from rl_gym.data import EpisodicBuffer, TabularModelBuffer
from rl_gym.envs import (
    BanditEnvAdapter,
    DynaMazeEnvAdapter,
    GridworldEnvAdapter,
    GymDiscreteAdapter,
)
from rl_gym.policies import QTableAgent, TabularPreferenceAgent, TabularValueAgent


def test_env_protocols() -> None:
    bandit = BanditEnvAdapter(k=5, seed=0)
    grid = GridworldEnvAdapter(height=3, width=3)
    maze = DynaMazeEnvAdapter()
    gym_env = GymDiscreteAdapter("FrozenLake-v1", is_slippery=False)
    try:
        assert isinstance(bandit, EnvAdapter)
        assert isinstance(grid, EnvAdapter)
        assert isinstance(grid, DiscreteMDPAdapter)
        assert isinstance(maze, DiscreteMDPAdapter)
        assert isinstance(gym_env, EnvAdapter)
        assert isinstance(gym_env, DiscreteMDPAdapter)
    finally:
        bandit.close()
        grid.close()
        maze.close()
        gym_env.close()


def test_agent_and_buffer_protocols() -> None:
    assert isinstance(QTableAgent(4, 2), Agent)
    assert isinstance(TabularValueAgent(4, 2), Agent)
    assert isinstance(TabularPreferenceAgent(1, 4), Agent)
    assert isinstance(EpisodicBuffer(), RolloutBuffer)
    assert isinstance(TabularModelBuffer(), RolloutBuffer)


def test_algorithm_protocols() -> None:
    q_agent = QTableAgent(4, 2)
    v_agent = TabularValueAgent(4, 2)
    p_agent = TabularPreferenceAgent(1, 2)

    for algo in [
        EpsilonGreedyBandit(q_agent),
        UCBBandit(q_agent),
        GradientBandit(p_agent),
        FirstVisitMCPrediction(v_agent),
        MCControl(q_agent),
        OffPolicyMC(q_agent),
        TD0(v_agent),
        SARSA(q_agent),
        QLearning(q_agent),
        ExpectedSARSA(q_agent),
        NStepSARSA(q_agent, n=3),
        DynaQ(q_agent, planning_steps=5),
    ]:
        assert isinstance(algo, Algorithm)

    for planner in [
        IterativePolicyEvaluation(v_agent),
        PolicyIteration(v_agent),
        ValueIteration(v_agent),
    ]:
        assert isinstance(planner, PlanningAlgorithm)


def test_logger_protocols(tmp_path: Path) -> None:
    console = ConsoleLogger()
    jsonl = JsonlLogger(tmp_path)
    try:
        assert isinstance(console, Logger)
        assert isinstance(jsonl, Logger)
    finally:
        console.close()
        jsonl.close()
