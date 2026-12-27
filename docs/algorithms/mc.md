# Monte Carlo Methods

**Code:** `src/rl_gym/algorithms/mc/methods.py`  
**Agents:** `TabularValueAgent` (prediction), `QTableAgent` (control)  
**Buffer:** `EpisodicBuffer`

Monte Carlo (MC) methods learn directly from **complete sampled episodes** with no transition model and no bootstrapping. Every estimate updates toward the actual discounted return:
$$
G_t = R_{t+1} + \gamma G_{t+1} = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}
$$
computed backward from $t = T-1$ down to $0$ (with $G_T = 0$).

---

## 1. First-Visit MC Prediction (`FirstVisitMCPrediction`)

For each state $s$ whose **first visit** in the episode occurs at time step $t$:
$$
N(s) \leftarrow N(s) + 1
$$
$$
V(s) \leftarrow V(s) + \frac{1}{N(s)} \big[ G_t - V(s) \big]
$$
- **Unbiased** estimator of $v_\pi(s)$.
- **Higher variance** than TD because $G_t$ sums all future random rewards/transitions until termination.

---

## 2. On-Policy First-Visit $\varepsilon$-Soft MC Control (`MCControl`)

Learns $Q(s, a)$ while acting with an $\varepsilon$-greedy policy over $Q$:
For each $(s, a)$ whose **first visit** in the episode occurs at step $t$:
$$
N(s, a) \leftarrow N(s, a) + 1
$$
$$
Q(s, a) \leftarrow Q(s, a) + \eta \big[ G_t - Q(s, a) \big]
$$
where $\eta = \frac{1}{N(s, a)}$ when `alpha=None`, or constant $\eta = \alpha$.

Because `QTableAgent.act()` always evaluates the current $Q$, the $\varepsilon$-greedy policy implicitly improves after every episode.

---

## 3. Off-Policy MC Control with Weighted Importance Sampling (`OffPolicyMC`)

Uses a stochastic **behavior policy** $b(a \mid s)$ ($\varepsilon$-greedy) to gather data while optimizing a deterministic greedy **target policy** $\pi(s) = \arg\max_a Q(s, a)$.

### Importance Sampling Ratio
From step $t$ to termination, the trajectory weight is:
$$
W_t = \prod_{k=t}^{T-1} \frac{\pi(A_k \mid S_k)}{b(A_k \mid S_k)}
$$
Since $\pi$ is deterministic greedy, $\pi(A_k \mid S_k) \in \{0, 1\}$. Stepping backward from $t = T-1$:
1. Accumulate cumulative weight:
$$
C(S_t, A_t) \leftarrow C(S_t, A_t) + W
$$
2. Weighted importance sampling update:
$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \frac{W}{C(S_t, A_t)} \big[ G_t - Q(S_t, A_t) \big]
$$
3. **Early exit:** If $A_t \neq \arg\max_a Q(S_t, a)$, then $\pi(A_t \mid S_t) = 0 \implies W = 0$, so stop backtracking.
4. Otherwise update weight:
$$
W \leftarrow W \cdot \frac{1}{b(A_t \mid S_t)}
$$

> **Initialization tip:** On negative-reward tasks (e.g., step reward $-1$), initialize $Q$ pessimistically so unvisited actions do not outrank visited ones under the greedy target policy $\pi$.

### Properties
- **Weighted IS** is biased in finite samples (bias $\to 0$ asymptotically) but has dramatically lower variance than ordinary importance sampling.
