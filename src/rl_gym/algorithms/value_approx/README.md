# Value Function Approximation (Linear, Tile Coding & DQN)

## Scope & Files
- **Algorithms:**
  - Linear / Tile Coding (NumPy-only): [semi_grad_td0.py](semi_grad_td0.py) (`SemiGradientTD0`), [semi_grad_sarsa.py](semi_grad_sarsa.py) (`SemiGradientSARSA`), [semi_grad_q_learning.py](semi_grad_q_learning.py) (`SemiGradientQLearning`)
  - Deep RL (PyTorch): [dqn.py](dqn.py) (`DQN`)
- **Agents:** `LinearValueAgent`, `LinearQAgent` (`policies/linear/`), `MLPQAgent` (`policies/mlp/`)
- **Buffers:** `ReplayBuffer` (`data/replay.py`)
- **Configs:** `configs/value_approx/semi_grad_sarsa_mountaincar.yaml`, `configs/value_approx/dqn_cartpole.yaml`
- **Reference:** Sutton & Barto Chapters 9–11 (U of A RL Specialization, Course 3); Mnih et al. (2015)

When state spaces are continuous or enormous, tabular arrays cannot store one entry per state. We instead parameterize values as $\hat{v}(s, \mathbf{w})$ or $\hat{q}(s, a, \mathbf{w})$ and minimize the **Mean Squared Value Error** via stochastic **semi-gradient** descent:

$$
\overline{\text{VE}}(\mathbf{w}) = \sum_s \mu(s) \big[ v_\pi(s) - \hat{v}(s, \mathbf{w}) \big]^2
$$

It is called **semi-gradient** because the target $U_t$ (which depends on $\mathbf{w}$ when bootstrapping) is treated as a **constant** with respect to $\nabla_\mathbf{w}$:

$$
\mathbf{w}_{t+1} \leftarrow \mathbf{w}_t + \alpha \big[ U_t - \hat{v}(S_t, \mathbf{w}_t) \big] \nabla_\mathbf{w} \hat{v}(S_t, \mathbf{w}_t)
$$

---

## 1. Linear Features & Tile Coding (`TileCoder`)

For linear approximators:

$$
\hat{v}(s, \mathbf{w}) = \mathbf{w}^\top \boldsymbol{\phi}(s), \qquad \nabla_\mathbf{w} \hat{v}(s, \mathbf{w}) = \boldsymbol{\phi}(s)
$$

**Tile Coding** overlaps $m$ offset coarse grids ("tilings") over a continuous state space. For any state $s$, exactly $m$ binary entries of $\boldsymbol{\phi}(s)$ are $1$ and the rest are $0$.

- Provides **local generalization** (nearby states share tiles).
- Because $\|\boldsymbol{\phi}(s)\|_2^2 = m$, the step size is scaled by the number of active tilings:

  $$
  \alpha_{\text{effective}} = \frac{\alpha}{m}
  $$

---

## 2. Linear Semi-Gradient TD(0) ([semi_grad_td0.py](semi_grad_td0.py))

1. $\delta_t = R_{t+1} + \gamma \cdot \mathbb{I}[\neg\text{terminated}] \cdot \mathbf{w}_t^\top \boldsymbol{\phi}(S_{t+1}) - \mathbf{w}_t^\top \boldsymbol{\phi}(S_t)$
2. $\mathbf{w}_{t+1} \leftarrow \mathbf{w}_t + \alpha_{\text{effective}} \, \delta_t \, \boldsymbol{\phi}(S_t)$

---

## 3. Linear Semi-Gradient SARSA ([semi_grad_sarsa.py](semi_grad_sarsa.py))

Action-value parameterization: $\hat{q}(s, a, \mathbf{w}) = \mathbf{w}_a^\top \boldsymbol{\phi}(s)$.

1. $\delta_t = R_{t+1} + \gamma \cdot \mathbb{I}[\neg\text{terminated}] \cdot \hat{q}(S_{t+1}, A_{t+1}, \mathbf{w}_t) - \hat{q}(S_t, A_t, \mathbf{w}_t)$
2. $\mathbf{w}_{A_t} \leftarrow \mathbf{w}_{A_t} + \alpha_{\text{effective}} \, \delta_t \, \boldsymbol{\phi}(S_t)$

With tile coding (`8` tilings of `8x8`), solves classic `MountainCar-v0` smoothly.

---

## 4. Linear Semi-Gradient Q-Learning ([semi_grad_q_learning.py](semi_grad_q_learning.py))

Replaces $\hat{q}(S_{t+1}, A_{t+1}, \mathbf{w})$ with $\max_a \hat{q}(S_{t+1}, a, \mathbf{w})$:

1. $\delta_t = R_{t+1} + \gamma \cdot \mathbb{I}[\neg\text{terminated}] \cdot \max_a \hat{q}(S_{t+1}, a, \mathbf{w}_t) - \hat{q}(S_t, A_t, \mathbf{w}_t)$
2. $\mathbf{w}_{A_t} \leftarrow \mathbf{w}_{A_t} + \alpha_{\text{effective}} \, \delta_t \, \boldsymbol{\phi}(S_t)$

> **The Deadly Triad:** Combining (1) **function approximation**, (2) **bootstrapping**, and (3) **off-policy** updates can diverge without stabilization. DQN addresses this with Experience Replay and a Target Network.

---

## 5. Deep Q-Network ([dqn.py](dqn.py))

Approximates $Q(s, a; \theta)$ with a PyTorch MLP (`MLPQAgent`) and stabilizes training with two mechanisms:

1. **Experience Replay (`ReplayBuffer`):** Stores transitions $(s, a, r, s', \text{terminated})$ and samples uniform random minibatches $B$ to break temporal correlations.
2. **Target Network ($\theta^-$):** Frozen copy of $\theta$ synced every `target_update_every` gradient steps to prevent moving-target instability.

### TD Target (Stop-Gradient)

$$
y_i = r_i + \gamma \cdot (1 - \text{terminated}_i) \cdot \max_{a'} Q(s'_i, a'; \theta^-)
$$

### Loss Function (Huber / Smooth L1)

Instead of raw squared error, `DQN` minimizes Smooth L1 loss for robustness to large TD errors:

$$
\mathcal{L}(\theta) = \frac{1}{|B|} \sum_{i \in B} \text{SmoothL1}\!\Big(Q(s_i, a_i; \theta), \, y_i\Big)
$$

where:

$$
\text{SmoothL1}(u) = \begin{cases}
\frac{1}{2} u^2 & \text{if } |u| < 1 \\
|u| - \frac{1}{2} & \text{otherwise}
\end{cases}
$$

Gradients flow only through $Q(s_i, a_i; \theta)$ (with `torch.no_grad()` on $y_i$) and are clipped to `max_grad_norm` before the Adam step.
