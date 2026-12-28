# Multi-Armed Bandits

## Scope & Files
- **Algorithms:** [epsilon_greedy.py](epsilon_greedy.py) (`EpsilonGreedyBandit`), [ucb.py](ucb.py) (`UCBBandit`), [gradient_bandit.py](gradient_bandit.py) (`GradientBandit`)
- **Agents:** `QTableAgent`, `TabularPreferenceAgent` (`num_states=1`)
- **Environment:** `BanditEnvAdapter` (`src/rl_gym/envs/tabular/bandit.py`)
- **Config:** `configs/phase1/bandit_10arm.yaml`
- **Reference:** Sutton & Barto Chapter 2 (U of A RL Specialization, Course 1)

A $k$-armed bandit is a single-state decision problem where pulling arm $a \in \{0, \dots, k-1\}$ yields reward $R_t$ with unknown true mean $q_*(a) = \mathbb{E}[R_t \mid A_t = a]$.

---

## 1. $\varepsilon$-Greedy Action-Value Method ([epsilon_greedy.py](epsilon_greedy.py))

### Action Selection

$$
A_t = \begin{cases}
\arg\max_a Q_t(a) & \text{with probability } 1 - \varepsilon \\
\text{Uniform}(\{0, \dots, k-1\}) & \text{with probability } \varepsilon
\end{cases}
$$

Ties in $\arg\max_a Q_t(a)$ are broken uniformly at random (`random_argmax`).

### Incremental Value Update

For the pulled arm $A_t$ after receiving reward $R_t$:

1. $N_t(A_t) \leftarrow N_{t-1}(A_t) + 1$
2. Choose step size $\eta_t$:
   - **Sample-average mode** (`alpha=None`, stationary bandits): $\eta_t = \dfrac{1}{N_t(A_t)}$.
   - **Constant step-size mode** (`alpha` $\in (0, 1]$, non-stationary bandits): $\eta_t = \alpha$ (exponentially recency-weighted average).
3. Update estimate:

   $$
   Q_{t+1}(A_t) \leftarrow Q_t(A_t) + \eta_t \big[ R_t - Q_t(A_t) \big]
   $$

---

## 2. Upper-Confidence-Bound ([ucb.py](ucb.py))

Rather than exploring blindly, UCB adds an uncertainty bonus that shrinks as an arm is sampled more often.

### Action Selection

Unvisited arms ($N_t(a) = 0$) are chosen first. Otherwise:

$$
A_t = \arg\max_a \left[ Q_t(a) + c \sqrt{\frac{\ln t}{N_t(a)}} \right]
$$

- $c > 0$ (`ucb_c`): controls the degree of exploration.
- $t = \sum_a N_t(a)$: total arm pulls so far.

### Value Update

Identical to the $\varepsilon$-greedy incremental update:

$$
Q_{t+1}(A_t) \leftarrow Q_t(A_t) + \eta_t \big[ R_t - Q_t(A_t) \big]
$$

---

## 3. Gradient Bandit ([gradient_bandit.py](gradient_bandit.py))

Learns numerical **preferences** $H_t(a) \in \mathbb{R}$ rather than reward estimates, inducing a softmax policy:

$$
\pi_t(a) = \Pr(A_t = a) = \frac{e^{H_t(a)}}{\sum_{b=0}^{k-1} e^{H_t(b)}}
$$

(For numerical stability, the implementation subtracts $\max_b H_t(b)$ before exponentiating.)

### Stochastic Gradient Ascent Update

Using average reward baseline $\bar{R}_t$ (set to $0$ when `use_baseline=False`):

1. Compute $\pi_t(\cdot)$ from $H_t(\cdot)$.
2. Compute centered reward $R_t - \bar{R}_t$.
3. Update preferences:

   $$
   \begin{aligned}
   H_{t+1}(A_t) &\leftarrow H_t(A_t) + \alpha (R_t - \bar{R}_t)\big(1 - \pi_t(A_t)\big) \\
   H_{t+1}(a)   &\leftarrow H_t(a) - \alpha (R_t - \bar{R}_t)\pi_t(a) \quad \forall a \neq A_t
   \end{aligned}
   $$

4. Update running baseline:

   $$
   \bar{R}_{t+1} \leftarrow \bar{R}_t + \frac{1}{t}(R_t - \bar{R}_t)
   $$

### Why This Works

The expected update equals $\alpha \nabla_H \mathbb{E}[R_t]$ because any constant baseline $B$ satisfies $\sum_a B \nabla_H \pi_t(a) = B \nabla_H (1) = 0$. The baseline leaves the update **unbiased** while substantially reducing variance.
