# Temporal-Difference Learning & Dyna-Q

**Code:** `src/rl_gym/algorithms/td/methods.py`  
**Agents:** `TabularValueAgent` (`TD0`), `QTableAgent` (control & `DynaQ`)  
**Buffers:** `EpisodicBuffer` (`NStepSARSA`), `TabularModelBuffer` (`DynaQ`)

Temporal-Difference (TD) methods combine Monte Carlo's model-free sampling with Dynamic Programming's **bootstrapping** — updating estimates after a single step (or $n$ steps) rather than waiting for episode termination.

---

## 1. TD(0) Prediction (`TD0`)

Updates state value $V(S_t)$ toward the one-step bootstrapped target:
$$
\delta_t = R_{t+1} + \gamma \cdot \mathbb{I}[\neg\text{terminated}] \cdot V(S_{t+1}) - V(S_t)
$$
$$
V(S_t) \leftarrow V(S_t) + \alpha \, \delta_t
$$
- $\delta_t$ is the **TD error**.
- Biased (uses current $V(S_{t+1})$) but typically **lower variance** and faster convergence than MC.

---

## 2. SARSA (`SARSA`) — On-Policy TD Control

Uses the actual next action $A_{t+1}$ chosen by the behavior policy (State–Action–Reward–State–Action):
$$
\delta_t = R_{t+1} + \gamma \cdot \mathbb{I}[\neg\text{terminated}] \cdot Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)
$$
$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \, \delta_t
$$
Because it backs up $Q(S_{t+1}, A_{t+1})$ under its own exploratory actions, SARSA learns **safer online policies** (e.g., staying away from the cliff edge in `CliffWalking-v1` under $\varepsilon$-greedy exploration).

---

## 3. Q-Learning (`QLearning`) — Off-Policy TD Control

Directly approximates the optimal action-value function $q_*$ independent of the behavior policy:
$$
\delta_t = R_{t+1} + \gamma \cdot \mathbb{I}[\neg\text{terminated}] \cdot \max_a Q(S_{t+1}, a) - Q(S_t, A_t)
$$
$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \, \delta_t
$$
Learns the optimal greedy policy (e.g., the $-13$ cliff-edge path in `CliffWalking-v1`), though exploratory $\varepsilon$ steps can incur larger online penalties near hazards.

---

## 4. Expected SARSA (`ExpectedSARSA`)

Replaces the sampled $Q(S_{t+1}, A_{t+1})$ with its exact expectation under the current policy $\pi$:
$$
\bar{Q}(S_{t+1}) = \sum_a \pi(a \mid S_{t+1}) \, Q(S_{t+1}, a)
$$
$$
\delta_t = R_{t+1} + \gamma \cdot \mathbb{I}[\neg\text{terminated}] \cdot \bar{Q}(S_{t+1}) - Q(S_t, A_t)
$$
$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \, \delta_t
$$
Eliminates the sampling variance over $A_{t+1}$ — often allows larger step sizes $\alpha$ and smoother convergence than SARSA.

---

## 5. $n$-Step SARSA (`NStepSARSA`)

Interpolates smoothly between 1-step SARSA ($n=1$) and Monte Carlo ($n \to \infty$) using the **$n$-step return**:
$$
G_{t:t+n} = \sum_{k=0}^{\min(n, T-t)-1} \gamma^k R_{t+k+1} + \mathbb{I}[t+n < T] \, \gamma^n Q(S_{t+n}, A_{t+n})
$$
*(If the episode ends due to time-limit truncation rather than true termination, we bootstrap $\gamma^{T-t} \max_a Q(S_T, a)$ at the horizon.)*
$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \big[ G_{t:t+n} - Q(S_t, A_t) \big]
$$

---

## 6. Dyna-Q (`DynaQ`) — Integrating Learning & Planning

Combines direct model-free RL with simulated experience from a learned tabular model $\hat{M}(s, a) = (r, s', \text{terminated})$:

1. **Direct RL:** Perform one Q-learning update on real transition $(S_t, A_t, R_{t+1}, S_{t+1})$.
2. **Model Learning:** Store $(S_t, A_t) \mapsto (R_{t+1}, S_{t+1}, \text{terminated})$ in `TabularModelBuffer`.
3. **Planning ($n$ steps):** Repeat `planning_steps` times:
   - Sample a previously visited $(S, A)$ uniformly at random from the model.
   - Retrieve $(R, S', \text{terminated}) = \hat{M}(S, A)$.
   - Apply one Q-learning update to $(S, A, R, S')$.

Each real interaction triggers $1 + n$ value updates, dramatically reducing the number of real episodes needed to solve tasks like `DynaMaze` (Sutton & Barto Fig. 8.2).
