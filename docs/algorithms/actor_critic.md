# Actor-Critic Methods

**Code:** `src/rl_gym/algorithms/actor_critic/methods.py`  
**Agent:** `MLPActorCriticAgent` (separate actor $\pi_\theta$ and critic $V_{\mathbf{w}}$ MLPs)  
**Configs:** `configs/actor_critic/one_step_ac_cartpole.yaml`, `configs/actor_critic/a2c_cartpole.yaml`

Actor-Critic combines **policy gradients** (the **actor** $\pi_\theta(a \mid s)$) with **TD bootstrapping** (the **critic** $V_{\mathbf{w}}(s)$). Unlike REINFORCE with baseline (which uses the critic *only* as a baseline on top of full MC return $G_t$), Actor-Critic uses the critic to **bootstrap future returns**, cutting variance and enabling online updates.

---

## 1. One-Step Actor-Critic (`OneStepActorCritic`)

Follows Sutton & Barto Chapter 13.5, updating both actor and critic at **every environment step**.

### One-Step TD Error (Critic Advantage Estimate)
$$
y_t = R_{t+1} + \gamma \cdot \mathbb{I}[\neg\text{terminated}] \cdot V_{\mathbf{w}}(S_{t+1})
$$
$$
\delta_t = y_t - V_{\mathbf{w}}(S_t)
$$
Notice $\mathbb{E}[\delta_t \mid S_t, A_t] = q_\pi(S_t, A_t) - v_\pi(S_t) = A_\pi(S_t, A_t)$, making $\delta_t$ a one-step estimate of the advantage.

### Critic Update
$$
\mathcal{L}_V(\mathbf{w}) = \frac{1}{2} \big(\text{stop\_grad}(y_t) - V_{\mathbf{w}}(S_t)\big)^2
$$
$$
\mathbf{w} \leftarrow \mathbf{w} + \alpha_{\mathbf{w}} \, \delta_t \, \nabla_{\mathbf{w}} V_{\mathbf{w}}(S_t)
$$

### Actor Update
$$
\theta \leftarrow \theta + \alpha_\theta \, I_t \, \text{stop\_grad}(\delta_t) \, \nabla_\theta \ln \pi_\theta(A_t \mid S_t)
$$
where $I_t = \gamma^t$ (toggled via `use_discount_factor`; omitted in many modern deep RL implementations so late steps maintain gradient magnitude).

---

## 2. Advantage Actor-Critic (`AdvantageActorCritic` / A2C)

Instead of noisy single-step updates, A2C collects a trajectory batch and computes **Generalized Advantage Estimation — GAE($\lambda$)** (Schulman et al., 2016) to balance bias and variance smoothly between TD(0) ($\lambda = 0$) and Monte Carlo ($\lambda = 1$).

### GAE($\lambda$) Recursion
For $t = T-1$ down to $0$ (with `non_terminal` $= m_t = 1 - \text{terminated}_t$):
$$
\delta_t = R_{t+1} + \gamma \, m_t \, V_{\mathbf{w}}(S_{t+1}) - V_{\mathbf{w}}(S_t)
$$
$$
\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \delta_t + \gamma \lambda \, m_t \, \hat{A}_{t+1}^{\text{GAE}(\gamma, \lambda)}
$$
Critic targets are reconstructed directly from GAE:
$$
\hat{R}_t = \hat{A}_t + V_{\mathbf{w}}(S_t)
$$
Advantages are typically standardized across the batch:
$$
\tilde{A}_t = \frac{\hat{A}_t - \mu_{\hat{A}}}{\sigma_{\hat{A}} + 10^{-8}}
$$

### Combined A2C Objective
$$
\mathcal{L}_{\text{actor}}(\theta) = -\frac{1}{T} \sum_{t=0}^{T-1} \text{stop\_grad}(\tilde{A}_t) \ln \pi_\theta(A_t \mid S_t)
$$
$$
\mathcal{L}_{\text{critic}}(\mathbf{w}) = \frac{1}{T} \sum_{t=0}^{T-1} \Big( V_{\mathbf{w}}(S_t) - \hat{R}_t \Big)^2
$$
$$
\mathcal{L}_{\text{entropy}}(\theta) = -\frac{1}{T} \sum_{t=0}^{T-1} \mathcal{H}\big(\pi_\theta(\cdot \mid S_t)\big)
$$
$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{actor}} + c_v \, \mathcal{L}_{\text{critic}} + c_e \, \mathcal{L}_{\text{entropy}}
$$
where $c_v$ is `value_coef` and $c_e$ is `entropy_coef`. Gradients are clipped to `max_grad_norm` before optimizing with Adam.

### Bridge to Phase 2 (PPO) & Phase 3 (GRPO)
- **PPO** takes this exact A2C + GAE($\lambda$) formulation and adds a clipped importance-sampling ratio $\frac{\pi_\theta(a \mid s)}{\pi_{\theta_{\text{old}}}(a \mid s)}$ so each batch can be reused safely across multiple gradient epochs.
- **GRPO** (Phase 3) drops the learned critic $V_{\mathbf{w}}$ altogether, replacing $\hat{A}_t$ with **group-normalized rewards** across $G$ sampled LLM completions for the same prompt.
