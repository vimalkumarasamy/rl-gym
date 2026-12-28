# Actor-Critic Methods

## Scope & Files
- **Algorithms:** [one_step_ac.py](one_step_ac.py) (`OneStepActorCritic`), [a2c.py](a2c.py) (`AdvantageActorCritic`)
- **Agent:** `MLPActorCriticAgent` (separate actor $\pi_\theta$ and critic $V_{\mathbf{w}}$ MLPs)
- **Configs:** `configs/actor_critic/one_step_ac_cartpole.yaml`, `configs/actor_critic/a2c_cartpole.yaml`, `configs/actor_critic/a2c_inverted_pendulum.yaml`
- **Reference:** Sutton & Barto Chapter 13.5 (U of A RL Specialization, Course 3); Schulman et al. (2016) GAE

Actor-Critic combines **policy gradients** (the **actor** $\pi_\theta(a \mid s)$) with **semi-gradient TD bootstrapping** (the **critic** $V_{\mathbf{w}}(s)$). Unlike REINFORCE with baseline (which uses the critic *only* as a baseline on top of full MC return $G_t$), Actor-Critic uses the critic to **bootstrap future returns**, cutting variance and enabling online updates.

---

## 1. One-Step Actor-Critic ([one_step_ac.py](one_step_ac.py))

Follows **Sutton & Barto Chapter 13.5** (as taught in the U of A RL Specialization), updating both neural networks at **every environment step**:

1. **One-Step TD Target & Error (stop-gradient through target):**

   $$
   y_t = R_{t+1} + \gamma \cdot \mathbb{I}[\neg\text{terminated}] \cdot V_{\mathbf{w}}(S_{t+1}), \qquad \delta_t = y_t - V_{\mathbf{w}}(S_t)
   $$

   Notice $\mathbb{E}[\delta_t \mid S_t, A_t] = q_\pi(S_t, A_t) - v_\pi(S_t) = A_\pi(S_t, A_t)$, making $\delta_t$ a one-step estimate of the advantage.

2. **Semi-Gradient TD(0) Critic Update:**

   $$
   \mathcal{L}_V(\mathbf{w}) = \frac{1}{2} \big(\operatorname{stop-grad}(y_t) - V_{\mathbf{w}}(S_t)\big)^2 \quad\Longrightarrow\quad \mathbf{w} \leftarrow \mathbf{w} + \alpha_{\mathbf{w}} \, \delta_t \, \nabla_{\mathbf{w}} V_{\mathbf{w}}(S_t)
   $$

3. **Policy Gradient Actor Update:**

   $$
   \theta \leftarrow \theta + \alpha_\theta \, I_t \, \operatorname{stop-grad}(\delta_t) \, \nabla_\theta \ln \pi_\theta(A_t \mid S_t)
   $$

   (Implemented via `actor_loss = -(scale * delta.detach() * log_prob) - entropy_coef * entropy`.)

4. **Discount Tracker:** $I_t = \gamma^t$ (toggled via `use_discount_factor`; omitted in many modern deep RL implementations so late steps maintain gradient magnitude). Reset $I \leftarrow 1$ when `terminated` or `truncated`.

---

## 2. Advantage Actor-Critic / A2C with GAE($\lambda$) ([a2c.py](a2c.py))

Instead of noisy single-step updates, A2C collects a trajectory batch and computes **Generalized Advantage Estimation — GAE($\lambda$)** (Schulman et al., 2016) to balance bias and variance smoothly between TD(0) ($\lambda = 0$) and Monte Carlo ($\lambda = 1$).

### 1. GAE($\lambda$) Recursion

For $t = T-1$ down to $0$ (with `non_terminal` $= m_t = 1 - \text{terminated}_t$):

$$
\begin{aligned}
\delta_t &= R_{t+1} + \gamma \, m_t \, V_{\mathbf{w}}(S_{t+1}) - V_{\mathbf{w}}(S_t) \\
\hat{A}_t^{\text{GAE}(\gamma, \lambda)} &= \delta_t + \gamma \lambda \, m_t \, \hat{A}_{t+1}^{\text{GAE}(\gamma, \lambda)}
\end{aligned}
$$

Critic targets are reconstructed directly from GAE:

$$
\hat{R}_t = \hat{A}_t + V_{\mathbf{w}}(S_t)
$$

### 2. Advantage Standardization

$$
\tilde{A}_t = \frac{\hat{A}_t - \mu_{\hat{A}}}{\sigma_{\hat{A}} + 10^{-8}}
$$

### 3. Combined A2C Objective

$$
\begin{aligned}
\mathcal{L}_{\text{actor}}(\theta) &= -\frac{1}{T} \sum_{t=0}^{T-1} \operatorname{stop-grad}(\tilde{A}_t) \ln \pi_\theta(A_t \mid S_t) \\
\mathcal{L}_{\text{critic}}(\mathbf{w}) &= \frac{1}{T} \sum_{t=0}^{T-1} \Big( V_{\mathbf{w}}(S_t) - \hat{R}_t \Big)^2 \\
\mathcal{L}_{\text{entropy}}(\theta) &= -\frac{1}{T} \sum_{t=0}^{T-1} \mathcal{H}\big(\pi_\theta(\cdot \mid S_t)\big) \\
\mathcal{L}_{\text{total}} &= \mathcal{L}_{\text{actor}} + c_v \, \mathcal{L}_{\text{critic}} + c_e \, \mathcal{L}_{\text{entropy}}
\end{aligned}
$$

where $c_v$ is `value_coef` and $c_e$ is `entropy_coef`.

### 4. Optimization

Gradients are clipped to `max_grad_norm` across actor and critic parameters before a single Adam step (with separate per-group learning rates `lr_actor` and `lr_critic`).

### Bridge to Later Phases

- **PPO (Phase 2):** Takes this exact A2C + GAE($\lambda$) formulation and adds a clipped importance-sampling ratio $\frac{\pi_\theta(a \mid s)}{\pi_{\theta_{\text{old}}}(a \mid s)}$ so each batch can be reused safely across multiple gradient epochs.
- **GRPO (Phase 3):** Drops the learned critic $V_{\mathbf{w}}$ altogether, replacing $\hat{A}_t$ with **group-normalized rewards** across $G$ sampled LLM completions for the same prompt.
