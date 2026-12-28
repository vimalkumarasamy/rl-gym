# Dynamic Programming (Exact-Model Planning)

## Scope & Files
- **Shared Bellman helpers:** [bellman.py](bellman.py)
- **Algorithms:** [policy_evaluation.py](policy_evaluation.py) (`IterativePolicyEvaluation`), [policy_iteration.py](policy_iteration.py) (`PolicyIteration`), [value_iteration.py](value_iteration.py) (`ValueIteration`)
- **Agent:** `TabularValueAgent`
- **Environment Protocol:** `DiscreteMDPAdapter` (requires exact transition table $P(s', r \mid s, a)$)
- **Config:** `configs/phase1/dp_frozenlake.yaml`
- **Reference:** Sutton & Barto Chapter 4 (U of A RL Specialization, Course 1)

Dynamic Programming computes value functions and optimal policies by sweeping the known MDP dynamics using the **Bellman equations**.

### One-Step Lookahead Action Value (`bellman.action_value`)

For any state-value estimate $V$:

$$
q_V(s, a) = \sum_{s', r} p(s', r \mid s, a) \Big[ r + \gamma \cdot \mathbb{I}[\neg\text{terminated}] \cdot V(s') \Big]
$$

---

## 1. Iterative Policy Evaluation ([policy_evaluation.py](policy_evaluation.py))

Solves the **Bellman expectation equation** for a fixed policy $\pi(a \mid s)$:

$$
V_{k+1}(s) \leftarrow \sum_a \pi(a \mid s) \, q_{V_k}(s, a)
$$

Our implementation performs in-place (Gauss–Seidel) sweeps and tracks the maximum change:

$$
\Delta \leftarrow \max_s \big| V_{\text{new}}(s) - V_{\text{old}}(s) \big|
$$

Stops when $\Delta < \theta$ (`theta`) or after `max_sweeps`.

---

## 2. Policy Iteration ([policy_iteration.py](policy_iteration.py))

Alternates two steps (Generalized Policy Iteration):

1. **Policy Evaluation:** Run Iterative Policy Evaluation until $\Delta < \theta$ to compute $V \approx v_\pi$.
2. **Policy Improvement:** Make $\pi$ greedy with respect to $V$ (splitting probability uniformly across ties):

   $$
   \pi'(s) = \arg\max_a q_V(s, a)
   $$

3. **Stability Check:** Stop when $\pi' = \pi$ across all states ($\pi^*$ guaranteed by the **Policy Improvement Theorem**, $v_{\pi'}(s) \ge v_\pi(s)$).

---

## 3. Value Iteration ([value_iteration.py](value_iteration.py))

Truncates policy evaluation to a **single sweep** and applies the **Bellman optimality operator** directly:

1. Repeat until $\Delta < \theta$:

   $$
   V_{k+1}(s) \leftarrow \max_a q_{V_k}(s, a)
   $$

2. Extract the greedy optimal policy:

   $$
   \pi^*(s) = \arg\max_a q_V(s, a)
   $$

### Tradeoffs vs. Sample-Based RL

- **Exact & low variance:** Uses true expectation over $p(s', r \mid s, a)$ (no sampling noise).
- **Limitation:** Requires a known transition model and scales poorly with state space size ($O(|S|^2 |A|)$ per sweep), motivating Monte Carlo, TD, and function approximation.
