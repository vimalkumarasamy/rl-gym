"""Shared exact-model Bellman backup helpers for Dynamic Programming algorithms.

See ./README.md for LaTeX derivations, notation, and pseudocode.
"""

from __future__ import annotations

import numpy as np

from rl_gym.core.protocols import TransitionModel


def action_value(
    transitions: TransitionModel,
    v_table: np.ndarray,
    state: int,
    action: int,
    gamma: float,
) -> float:
    """One-step lookahead q_V(s, a) = sum_{s', r} p(s', r | s, a) [r + γ · I[¬term] · V(s')]."""
    total = 0.0
    for prob, next_state, reward, terminated in transitions[state][action]:
        bootstrap = 0.0 if terminated else gamma * float(v_table[next_state])
        total += prob * (reward + bootstrap)
    return total


def greedy_policy_from_v(
    transitions: TransitionModel,
    v_table: np.ndarray,
    num_states: int,
    num_actions: int,
    gamma: float,
) -> np.ndarray:
    """Build greedy policy π'(s) = argmax_a q_V(s, a), splitting ties uniformly."""
    policy = np.zeros((num_states, num_actions), dtype=np.float64)
    for s in range(num_states):
        q_vals = np.array(
            [action_value(transitions, v_table, s, a, gamma) for a in range(num_actions)],
            dtype=np.float64,
        )
        max_q = np.max(q_vals)
        ties = np.isclose(q_vals, max_q, rtol=1e-12, atol=1e-12)
        policy[s, ties] = 1.0 / np.sum(ties)
    return policy


def evaluate_policy(
    transitions: TransitionModel,
    policy: np.ndarray,
    v_table: np.ndarray,
    gamma: float,
    theta: float,
    max_sweeps: int,
) -> tuple[int, float]:
    """In-place (Gauss–Seidel) iterative Bellman expectation sweeps until max Δ < θ."""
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
                    new_v += pi_sa * action_value(transitions, v_table, s, a, gamma)
            v_table[s] = new_v
            delta = max(delta, abs(old_v - new_v))
        if delta < theta:
            break
    return sweeps, delta
