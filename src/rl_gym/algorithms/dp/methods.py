"""Dynamic Programming algorithms: Policy Evaluation, Policy Iteration, Value Iteration."""

from __future__ import annotations

import numpy as np

from rl_gym.core.protocols import DiscreteMDPAdapter, TransitionModel
from rl_gym.core.registry import ALGORITHMS
from rl_gym.core.types import MetricsDict
from rl_gym.policies.tabular.value_table import TabularValueAgent


def _action_value(
    transitions: TransitionModel,
    v_table: np.ndarray,
    state: int,
    action: int,
    gamma: float,
) -> float:
    total = 0.0
    for prob, next_state, reward, terminated in transitions[state][action]:
        bootstrap = 0.0 if terminated else gamma * float(v_table[next_state])
        total += prob * (reward + bootstrap)
    return total


def _greedy_policy_from_v(
    transitions: TransitionModel,
    v_table: np.ndarray,
    num_states: int,
    num_actions: int,
    gamma: float,
) -> np.ndarray:
    policy = np.zeros((num_states, num_actions), dtype=np.float64)
    for s in range(num_states):
        q_vals = np.array(
            [_action_value(transitions, v_table, s, a, gamma) for a in range(num_actions)],
            dtype=np.float64,
        )
        max_q = np.max(q_vals)
        ties = np.isclose(q_vals, max_q, rtol=1e-12, atol=1e-12)
        policy[s, ties] = 1.0 / np.sum(ties)
    return policy


def _evaluate_policy(
    transitions: TransitionModel,
    policy: np.ndarray,
    v_table: np.ndarray,
    gamma: float,
    theta: float,
    max_sweeps: int,
) -> tuple[int, float]:
    num_states, num_actions = policy.shape
    sweeps = 0
    delta = 0.0
    for step in range(1, max_sweeps + 1):
        sweeps = step
        delta = 0.0
        for s in range(num_states):
            old_v = float(v_table[s])
            new_v = 0.0
            for a in range(num_actions):
                pi_sa = float(policy[s, a])
                if pi_sa > 0.0:
                    new_v += pi_sa * _action_value(transitions, v_table, s, a, gamma)
            v_table[s] = new_v
            delta = max(delta, abs(old_v - new_v))
        if delta < theta:
            break
    return sweeps, delta


@ALGORITHMS.register("policy_evaluation")
class IterativePolicyEvaluation:
    """Iterative Policy Evaluation (Sutton & Barto Section 4.1)."""

    def __init__(
        self,
        agent: TabularValueAgent,
        gamma: float = 0.99,
        theta: float = 1e-8,
        max_sweeps: int = 10_000,
    ) -> None:
        self.agent = agent
        self.gamma = float(gamma)
        self.theta = float(theta)
        self.max_sweeps = max_sweeps

    def solve(self, env: DiscreteMDPAdapter) -> MetricsDict:
        if env.transitions is None:
            raise ValueError("IterativePolicyEvaluation requires an env with exact `transitions`.")
        sweeps, delta = _evaluate_policy(
            env.transitions,
            self.agent.policy,
            self.agent.v_table,
            self.gamma,
            self.theta,
            self.max_sweeps,
        )
        return {
            "sweeps": float(sweeps),
            "max_delta": float(delta),
            "mean_value": float(np.mean(self.agent.v_table)),
        }


@ALGORITHMS.register("policy_iteration")
class PolicyIteration:
    """Generalized Policy Iteration alternating full evaluation and greedy improvement."""

    def __init__(
        self,
        agent: TabularValueAgent,
        gamma: float = 0.99,
        theta: float = 1e-8,
        max_iterations: int = 1000,
        max_eval_sweeps: int = 10_000,
    ) -> None:
        self.agent = agent
        self.gamma = float(gamma)
        self.theta = float(theta)
        self.max_iterations = max_iterations
        self.max_eval_sweeps = max_eval_sweeps

    def solve(self, env: DiscreteMDPAdapter) -> MetricsDict:
        if env.transitions is None:
            raise ValueError("PolicyIteration requires an env with exact `transitions`.")

        total_sweeps = 0
        iters = 0
        for step in range(1, self.max_iterations + 1):
            iters = step
            sweeps, delta = _evaluate_policy(
                env.transitions,
                self.agent.policy,
                self.agent.v_table,
                self.gamma,
                self.theta,
                self.max_eval_sweeps,
            )
            total_sweeps += sweeps
            new_policy = _greedy_policy_from_v(
                env.transitions,
                self.agent.v_table,
                env.num_states,
                env.num_actions,
                self.gamma,
            )
            if np.allclose(new_policy, self.agent.policy, atol=1e-12):
                self.agent.policy = new_policy
                break
            self.agent.policy = new_policy

        return {
            "iterations": float(iters),
            "total_eval_sweeps": float(total_sweeps),
            "max_delta": float(delta),
            "mean_value": float(np.mean(self.agent.v_table)),
        }


@ALGORITHMS.register("value_iteration")
class ValueIteration:
    """Value Iteration (Sutton & Barto Section 4.4)."""

    def __init__(
        self,
        agent: TabularValueAgent,
        gamma: float = 0.99,
        theta: float = 1e-8,
        max_sweeps: int = 10_000,
    ) -> None:
        self.agent = agent
        self.gamma = float(gamma)
        self.theta = float(theta)
        self.max_sweeps = max_sweeps

    def solve(self, env: DiscreteMDPAdapter) -> MetricsDict:
        if env.transitions is None:
            raise ValueError("ValueIteration requires an env with exact `transitions`.")

        sweeps = 0
        delta = 0.0
        for step in range(1, self.max_sweeps + 1):
            sweeps = step
            delta = 0.0
            for s in range(env.num_states):
                old_v = float(self.agent.v_table[s])
                best_q = max(
                    _action_value(env.transitions, self.agent.v_table, s, a, self.gamma)
                    for a in range(env.num_actions)
                )
                self.agent.v_table[s] = best_q
                delta = max(delta, abs(old_v - best_q))
            if delta < self.theta:
                break

        self.agent.policy = _greedy_policy_from_v(
            env.transitions,
            self.agent.v_table,
            env.num_states,
            env.num_actions,
            self.gamma,
        )
        return {
            "sweeps": float(sweeps),
            "max_delta": float(delta),
            "mean_value": float(np.mean(self.agent.v_table)),
        }
