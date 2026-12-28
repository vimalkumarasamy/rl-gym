# Monte Carlo Methods

## Scope & Files
- **Algorithms:** [first_visit_prediction.py](first_visit_prediction.py) (`FirstVisitMCPrediction`), [epsilon_soft_control.py](epsilon_soft_control.py) (`MCControl`), [off_policy_wis.py](off_policy_wis.py) (`OffPolicyMC`)
- **Agents:** `TabularValueAgent` (prediction), `QTableAgent` (control)
- **Buffer:** `EpisodicBuffer`
- **Reference:** Sutton & Barto Chapter 5 (U of A RL Specialization, Course 2)

Monte Carlo (MC) methods learn directly from **complete sampled episodes** with no transition model and no bootstrapping. Every estimate updates toward the actual discounted return:

$$
G_t = R_{t+1} + \gamma G_{t+1} = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}
$$

computed backward from $t = T-1$ down to $0$ (with $G_T = 0$).

---

## 1. First-Visit MC Prediction ([first_visit_prediction.py](first_visit_prediction.py))

1. Record the first index where each state $s$ occurs in the episode.
2. Walk backward accumulating $G_t$.
3. On each state's **first visit** at step $t$:

   $$
   N(s) \leftarrow N(s) + 1, \qquad V(s) \leftarrow V(s) + \frac{1}{N(s)} \big[ G_t - V(s) \big]
   $$

- **Unbiased** estimator of $v_\pi(s)$.
- **Higher variance** than TD because $G_t$ sums all future random rewards/transitions until termination.

---

## 2. On-Policy First-Visit $\varepsilon$-Soft MC Control ([epsilon_soft_control.py](epsilon_soft_control.py))

Learns $Q(s, a)$ while acting with an $\varepsilon$-greedy policy over $Q$:

1. Record the first visit index for each $(s, a)$ pair.
2. Walk backward accumulating $G_t$.
3. On each $(s, a)$ pair's **first visit** at step $t$:

   $$
   N(s, a) \leftarrow N(s, a) + 1, \qquad Q(s, a) \leftarrow Q(s, a) + \eta \big[ G_t - Q(s, a) \big]
   $$

   where $\eta = \frac{1}{N(s, a)}$ when `alpha=None`, or constant $\eta = \alpha$.

Because `QTableAgent.act()` always evaluates the current $Q$, the $\varepsilon$-greedy policy implicitly improves after every episode.

---

## 3. Off-Policy MC Control with Weighted IS ([off_policy_wis.py](off_policy_wis.py))

Uses a stochastic **behavior policy** $b(a \mid s)$ ($\varepsilon$-greedy) to gather data while optimizing a deterministic greedy **target policy** $\pi(s) = \arg\max_a Q(s, a)$.

### Importance Sampling Ratio

From step $t$ to termination, the trajectory weight is:

$$
W_t = \prod_{k=t}^{T-1} \frac{\pi(A_k \mid S_k)}{b(A_k \mid S_k)}
$$

Since $\pi$ is deterministic greedy, $\pi(A_k \mid S_k) \in \{0, 1\}$. Stepping backward from $t = T-1$:

1. Accumulate cumulative weight: $C(S_t, A_t) \leftarrow C(S_t, A_t) + W$
2. Weighted importance sampling update:

   $$
   Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \frac{W}{C(S_t, A_t)} \big[ G_t - Q(S_t, A_t) \big]
   $$

3. **Early exit:** If $A_t \neq \arg\max_a Q(S_t, a)$, then $\pi(A_t \mid S_t) = 0 \implies W = 0$, so stop backtracking.
4. Scale weight: $W \leftarrow W \cdot \dfrac{1}{b(A_t \mid S_t)}$

> **Initialization tip:** On negative-reward tasks (e.g., step reward $-1$), initialize $Q$ pessimistically so unvisited actions do not outrank visited ones under the greedy target policy $\pi$.

### Properties

- **Weighted IS** is biased in finite samples (bias $\to 0$ asymptotically) but has dramatically lower variance than ordinary importance sampling.
