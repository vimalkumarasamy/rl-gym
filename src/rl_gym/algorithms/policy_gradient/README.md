# Policy Gradient Methods (REINFORCE)

## Scope & Files
- **Algorithm:** [reinforce.py](reinforce.py) (`REINFORCE`)
- **Visuals script:** [make_visuals.py](make_visuals.py) (regenerates `assets/*.png` from real `CartPole-v1` runs)
- **Agent:** `MLPPolicyAgent` (discrete `Categorical` or continuous diagonal `Normal`)
- **Config:** `configs/policy_gradient/reinforce_cartpole.yaml`
- **Reference:** Williams (1992); Sutton & Barto Sections 13.1–13.4

Instead of learning action values and deriving an $\varepsilon$-greedy policy, policy gradient methods directly parameterize a differentiable stochastic policy $\pi_\theta(a \mid s)$ and maximize expected return:

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[ \sum_{t=0}^{T-1} \gamma^t R_{t+1} \right]
$$

---

## 1. The Policy Gradient Theorem

Differentiating through environment transition dynamics $p(s' \mid s, a)$ is intractable because the dynamics are unknown. Using the **log-derivative trick** $\nabla_\theta \pi_\theta(a \mid s) = \pi_\theta(a \mid s) \nabla_\theta \ln \pi_\theta(a \mid s)$, the dynamics drop out completely:

$$
\nabla_\theta J(\theta) \propto \sum_s \mu_\pi(s) \sum_a q_\pi(s, a) \nabla_\theta \pi_\theta(a \mid s) = \mathbb{E}_\pi\!\Big[ q_\pi(S_t, A_t) \, \nabla_\theta \ln \pi_\theta(A_t \mid S_t) \Big]
$$

- **Discrete actions:** $\pi_\theta(\cdot \mid s) = \text{Categorical}(\text{logits}=f_\theta(s))$.
- **Continuous actions:** $\pi_\theta(\cdot \mid s) = \mathcal{N}\!\big(\mu_\theta(s), \, \text{diag}(\sigma_\theta^2)\big)$, where $\ln \pi_\theta(a \mid s) = \sum_j \ln \mathcal{N}(a_j; \mu_j(s), \sigma_j^2)$.

![Policy gradient intuition for discrete softmax and continuous Gaussian policies](assets/pg_intuition.png)

*Reading the figure:* Multiplying $\nabla_\theta \ln \pi_\theta(a \mid s)$ by a positive advantage pulls probability mass (or the Gaussian mean $\mu$) toward the sampled action; a negative advantage pushes it away.

---

## 2. REINFORCE Algorithm ([reinforce.py](reinforce.py))

Replaces the unknown $q_\pi(S_t, A_t)$ with an unbiased **Monte Carlo return** $G_t$ from a completed episode:

1. Compute returns backward from $t = T-1$ down to $0$:

   $$
   G_t = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}
   $$

2. *(Optional baseline `use_baseline=True`)* Estimate advantage with learned $V_{\mathbf{w}}(s)$ and update the baseline network:

   $$
   \hat{A}_t = \operatorname{stop-grad}\big( G_t - V_{\mathbf{w}}(S_t) \big), \qquad \mathcal{L}_V(\mathbf{w}) = \frac{1}{T} \sum_{t=0}^{T-1} \Big( V_{\mathbf{w}}(S_t) - G_t \Big)^2
   $$

   Because $\sum_a b(s) \nabla_\theta \pi_\theta(a \mid s) = b(s) \nabla_\theta (1) = 0$, subtracting any state-dependent baseline leaves the expected gradient **unbiased** while lowering variance.

3. *(Optional `normalize_returns=True`)* Standardize per episode:

   $$
   \hat{A}_t \leftarrow \frac{\hat{A}_t - \bar{A}}{\text{std}(A) + 10^{-8}}
   $$

4. Minimize negative policy objective (+ optional entropy bonus $\beta_{\text{ent}}$ = `entropy_coef`):

   $$
   \mathcal{L}_{\pi}(\theta) = -\frac{1}{T} \sum_{t=0}^{T-1} \hat{A}_t \ln \pi_\theta(A_t \mid S_t) - \beta_{\text{ent}} \cdot \frac{1}{T} \sum_{t=0}^{T-1} \mathcal{H}\big(\pi_\theta(\cdot \mid S_t)\big)
   $$

   where $\mathcal{H}(\pi) = -\mathbb{E}[\ln \pi(a \mid s)]$.

### Why Subtract a Baseline? (Visual Proof + Real `CartPole-v1` Ablation)

![Why subtracting a baseline slashes policy gradient variance](assets/pg_why_baseline.png)

*Left:* Both estimators target the exact same true gradient $\nabla_\mu J(\mu) = 2.0$, yet subtracting $b=100$ cuts the standard deviation by ~35× (`std=99.2` → `2.8`). Even with 4,000 samples, the raw estimator's sample mean drifted to `0.21` purely from variance ($\text{SE} \approx 99.2/\sqrt{4000} \approx 1.57$).  
*Right:* Real 3-seed `CartPole-v1` run from [reinforce.py](reinforce.py) — without a baseline, positive-only returns stall around ~25 return, while adding a learned baseline $V_{\mathbf{w}}(s)$ solves CartPole rapidly.

### Bridge to Actor-Critic (Credit Assignment & GAE($\lambda$))

![Credit assignment weights across One-Step AC, A2C with GAE, and REINFORCE](assets/pg_variance_bridge.png)

*Reading the figure:* REINFORCE ($\lambda = 1.0$) waits for the entire episode and weights distant noisy rewards heavily. Actor-Critic methods ([../actor_critic/README.md](../actor_critic/README.md)) cut that tail via bootstrapping — either immediately ($\lambda = 0$, One-Step AC) or smoothly ($\lambda = 0.95$, A2C + GAE).

### Key Tradeoffs

- **Pros:** Naturally handles continuous actions and stochastic optimal policies; guaranteed local ascent in expectation.
- **Cons:** High variance because $G_t$ waits until episode end and sums every future reward — motivating **Actor-Critic** methods that bootstrap with a critic.

*To regenerate these figures:* `.venv/bin/python src/rl_gym/algorithms/policy_gradient/make_visuals.py`
