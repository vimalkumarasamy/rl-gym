# Policy Gradient Methods (REINFORCE)

## Scope & Files
- **Algorithm:** [reinforce.py](reinforce.py) (`REINFORCE`)
- **Visuals script:** [make_visuals.py](make_visuals.py) (regenerates `assets/*.png` from real `CartPole-v1` runs)
- **Agent:** `MLPPolicyAgent` (discrete `Categorical` or continuous diagonal `Normal`)
- **Config:** `configs/policy_gradient/reinforce_cartpole.yaml`
- **References:**
  - Williams, R. J. (1992). *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*, Machine Learning 8(3–4), 229–256.
  - Sutton, R. S., McAllester, D., Singh, S., & Mansour, Y. (1999). *Policy Gradient Methods for Reinforcement Learning with Function Approximation*, NeurIPS.
  - Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.), Sections 13.1–13.4.
  - Thomas, P. S. (2014). *Bias in Natural Actor-Critic Algorithms*, ICML.
  - Nota, C., & Thomas, P. S. (2020). *Is the Policy Gradient a Gradient?*, AAMAS.
  - Silver, D. et al. (2014). *Deterministic Policy Gradient Algorithms*, ICML.
  - Kakade, S., & Langford, J. (2002). *Approximately Optimal Approximate Reinforcement Learning*, ICML — proves the Performance Difference Lemma and Conservative Policy Iteration (foundation of TRPO/PPO).

Instead of learning action values and deriving an $\varepsilon$-greedy policy, policy gradient methods directly parameterize a differentiable stochastic policy $\pi_\theta(a \mid s)$ and maximize expected return:

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[ \sum_{t=0}^{T-1} \gamma^t R_{t+1} \right]
$$

---

## 1. The Policy Gradient Theorem (Step-by-Step Derivation)

We want $\nabla_\theta J(\theta)$ where $J(\theta) = v_{\pi_\theta}(s_0)$ (for a start-state distribution $\rho_0$, take $\sum_{s_0} \rho_0(s_0) v_{\pi_\theta}(s_0)$ — the exact same steps apply by linearity). Two steps are often skipped in textbooks:

1. **Why does $\mu_\pi(s)$ appear *outside* $\nabla_\theta$ even though $\mu_\pi(s)$ depends on $\theta$?**
2. **How do $\mu_\pi(s)$, $\pi_\theta(a \mid s)$, and $q_\pi(s, a)$ combine into $\mathbb{E}_\pi[\cdot]$?**

Below is the complete derivation following Sutton et al. (1999) and Sutton & Barto (2018, Section 13.2).

### Step 1 — Differentiate $v_\pi(s)$ using the product rule

Start from the Bellman relation $v_\pi(s) = \sum_a \pi_\theta(a \mid s) \, q_\pi(s, a)$. **Both** $\pi_\theta$ and $q_\pi$ depend on $\theta$:

$$
\nabla_\theta v_\pi(s)
= \nabla_\theta \left[ \sum_a \pi_\theta(a \mid s) \, q_\pi(s, a) \right]
= \sum_a \Big[ q_\pi(s, a) \, \nabla_\theta \pi_\theta(a \mid s) + \pi_\theta(a \mid s) \, \nabla_\theta q_\pi(s, a) \Big]
$$

### Step 2 — Expand $\nabla_\theta q_\pi(s, a)$ (environment dynamics drop out)

Write out the action-value function:

$$
q_\pi(s, a) = \sum_{s', r} p(s', r \mid s, a) \big[ r + \gamma \, v_\pi(s') \big]
$$

Neither the transition probability $p(s', r \mid s, a)$ nor the reward $r$ depends on $\theta$, so $\nabla_\theta$ passes straight through to $v_\pi(s')$:

$$
\nabla_\theta q_\pi(s, a) = \gamma \sum_{s'} p(s' \mid s, a) \, \nabla_\theta v_\pi(s')
$$

where $p(s' \mid s, a) = \sum_r p(s', r \mid s, a)$. Define the shorthand:

$$
\phi(s) = \sum_a q_\pi(s, a) \, \nabla_\theta \pi_\theta(a \mid s), \qquad \Pr(s \to s', 1, \pi) = \sum_a \pi_\theta(a \mid s) \, p(s' \mid s, a)
$$

Substituting back into Step 1 gives a **linear recursion** for $\nabla_\theta v_\pi(s)$:

$$
\nabla_\theta v_\pi(s) = \phi(s) + \gamma \sum_{s'} \Pr(s \to s', 1, \pi) \, \nabla_\theta v_\pi(s')
$$

Notice that **no $\nabla_\theta \mu_\pi(s)$ ever appears** — differentiating from the start state via the product rule keeps all $\theta$-dependence of future states inside $\nabla_\theta v_\pi(s')$.

### Step 3 — Unroll the recursion: $\mu_\pi(s)$ is born outside $\nabla_\theta$

Let $\Pr(s_0 \to x, k, \pi)$ be the probability of reaching state $x$ from $s_0$ in exactly $k$ steps under $\pi$ (with $\Pr(s_0 \to x, 0, \pi) = 1$ if $x = s_0$, else $0$). Repeatedly substituting the recursion from Step 2 at $s = s_0$:

First unroll (substitute $\nabla_\theta v_\pi(x)$ once):

$$
\nabla_\theta v_\pi(s_0)
= \phi(s_0) + \gamma \sum_x \Pr(s_0 \to x, 1, \pi) \, \phi(x) + \gamma^2 \sum_y \Pr(s_0 \to y, 2, \pi) \, \nabla_\theta v_\pi(y)
$$

Unrolling forever collects every $k$-step path probability in front of $\phi(s)$:

$$
\nabla_\theta v_\pi(s_0) = \sum_{s \in \mathcal{S}} \eta(s) \, \phi(s)
$$

where the total (discounted) visitation weight of state $s$ starting from $s_0$ is:

$$
\eta(s) = \sum_{k=0}^{\infty} \gamma^k \Pr(s_0 \to s, k, \pi)
$$

#### From $\eta(s)$ to $\mu_\pi(s)$ (normalizing weights into a probability distribution)

Right now $\eta(s) \ge 0$ is **not** a probability distribution because its weights do not sum to $1$. Call their total sum $Z$:

$$
Z = \sum_{x \in \mathcal{S}} \eta(x)
$$

- **Episodic ($\gamma = 1$):** $Z = \mathbb{E}[T]$ (the average episode length — e.g. $200$ instead of $1$; see Sutton & Barto Eq. 13.6).
- **Discounted ($\gamma < 1$):** since $\sum_x \Pr(s_0 \to x, k, \pi) = 1$ at each step $k$, $Z = \sum_{k=0}^{\infty} \gamma^k = \frac{1}{1 - \gamma}$ (e.g. $100$ for $\gamma = 0.99$).

Define the normalized **on-policy state visitation distribution** (now $\mu_\pi(s) \ge 0$ and $\sum_s \mu_\pi(s) = 1$):

$$
\mu_\pi(s) = \frac{\eta(s)}{Z}
$$

Multiply and divide the gradient by $Z$ (which changes nothing algebraically):

$$
\nabla_\theta J(\theta)
= \sum_s \eta(s) \, \phi(s)
= Z \sum_s \frac{\eta(s)}{Z} \, \phi(s)
= Z \sum_s \mu_\pi(s) \sum_a q_\pi(s, a) \, \nabla_\theta \pi_\theta(a \mid s)
$$

Because $Z$ does not depend on $s$ or $a$, we drop it into the proportionality symbol (in code, it is absorbed into the step size $\alpha$):

$$
\nabla_\theta J(\theta) \propto \sum_s \mu_\pi(s) \sum_a q_\pi(s, a) \, \nabla_\theta \pi_\theta(a \mid s)
$$

Why normalize $\eta(s)$ into $\mu_\pi(s)$? Because you can only turn a weighted sum into an **expectation** $\mathbb{E}_\pi[\cdot]$ once the weights sum to $1$ — which sets up Step 4 directly.

### Step 4 — Log-derivative trick: absorb $\mu_\pi$ and $\pi_\theta$ into $\mathbb{E}_\pi[\cdot]$

Use the calculus identity $\nabla_\theta \pi_\theta(a \mid s) = \pi_\theta(a \mid s) \, \nabla_\theta \ln \pi_\theta(a \mid s)$ to introduce $\pi_\theta(a \mid s)$ inside the inner sum:

$$
\nabla_\theta J(\theta)
\propto \sum_s \mu_\pi(s) \sum_a \pi_\theta(a \mid s) \, q_\pi(s, a) \, \nabla_\theta \ln \pi_\theta(a \mid s)
$$

Now group the two probability weights together into the joint on-policy state–action distribution $d_\pi(s, a) = \mu_\pi(s) \, \pi_\theta(a \mid s)$:

$$
\nabla_\theta J(\theta)
\propto \sum_{s, a} \mu_\pi(s) \, \pi_\theta(a \mid s) \Big[ q_\pi(s, a) \, \nabla_\theta \ln \pi_\theta(a \mid s) \Big]
= \mathbb{E}_{S_t \sim \mu_\pi, \, A_t \sim \pi_\theta} \Big[ q_\pi(S_t, A_t) \, \nabla_\theta \ln \pi_\theta(A_t \mid S_t) \Big]
$$

- **What gets absorbed into $\mathbb{E}_\pi[\cdot]$:** $\mu_\pi(s)$ (how often we visit state $s$) and $\pi_\theta(a \mid s)$ (how often we pick action $a$ in state $s$) combine into the sampling distribution of $(S_t, A_t)$ under $\pi_\theta$.
- **What stays inside $\mathbb{E}_\pi[\cdot]$:** $q_\pi(S_t, A_t)$ is *not* a probability weight — it is a random quantity evaluated at the sampled $(S_t, A_t)$, sitting alongside $\nabla_\theta \ln \pi_\theta(A_t \mid S_t)$.

### Step 5 — Replace $q_\pi(S_t, A_t)$ with the sampled return $G_t$

Since $q_\pi(S_t, A_t) = \mathbb{E}_\pi[G_t \mid S_t, A_t]$, the **law of iterated expectation** (tower property) lets us swap in the actual discounted return from a sampled episode:

$$
\mathbb{E}_\pi\!\Big[ q_\pi(S_t, A_t) \, \nabla_\theta \ln \pi_\theta(A_t \mid S_t) \Big]
= \mathbb{E}_\pi\!\Big[ \mathbb{E}_\pi[G_t \mid S_t, A_t] \, \nabla_\theta \ln \pi_\theta(A_t \mid S_t) \Big]
= \mathbb{E}_\pi\!\Big[ G_t \, \nabla_\theta \ln \pi_\theta(A_t \mid S_t) \Big]
$$

### Parallel to Cross-Entropy / BCE (Reward-Weighted Maximum Likelihood)

Policy Gradient looks remarkably like supervised classification loss — just **weighted by return/advantage instead of a fixed label**:

- **Supervised Binary Cross-Entropy (BCE) / Cross-Entropy:** Someone hands you the true label $y$ (e.g. target class $a^{\star}$), and you nudge $\ln \hat{y}$ (or $\ln \pi_\theta(a^{\star} \mid s)$) **up** with weight $1$:

$$
\mathcal{L}_{\text{BCE}}(\theta) = -\big[ y \ln \hat{y} + (1 - y) \ln (1 - \hat{y}) \big]
$$

$$
\mathcal{L}_{\text{CE}}(\theta) = -\mathbb{E}_{(s, a^{\star}) \sim \text{data}} \Big[ 1 \cdot \ln \pi_\theta(a^{\star} \mid s) \Big]
$$

- **Policy Gradient (Weighted Cross-Entropy):** Nobody hands you the right action label. You sample an action $A_t \sim \pi_\theta(\cdot \mid S_t)$ and weight its negative log-probability by how good it turned out ($q_\pi$, $G_t$, or advantage $\hat{A}_t$):

$$
\mathcal{L}_{\text{PG}}(\theta) = -\mathbb{E}_{(S_t, A_t) \sim \pi_\theta} \Big[ q_\pi(S_t, A_t) \cdot \ln \pi_\theta(A_t \mid S_t) \Big]
$$

For discrete actions in PyTorch, `-(log_probs * advantages)` is **mathematically identical** to `nn.CrossEntropyLoss(reduction="none")(logits, actions) * advantages`.

| Aspect | Supervised BCE / Cross-Entropy | Policy Gradient |
| :--- | :--- | :--- |
| Where actions / labels come from | Fixed dataset $(s, a^{\star})$ | Sampled on-policy $A_t \sim \pi_\theta(\cdot \mid S_t)$ |
| Weight on $-\ln \pi_\theta(a \mid s)$ | Always $+1$ (true label known) | Score $q_\pi(S_t, A_t)$, $G_t$, or signed advantage $\hat{A}_t$ |
| Direction of update | Always push true label up | Push $\hat{A}_t > 0$ actions **up**; push $\hat{A}_t < 0$ actions **down** |

> **Key difference:** In BCE, the target $y$ is fixed and ground-truth. In Policy Gradient, the score $q_\pi$ (or $\hat{A}_t$) acts as a **soft, signed confidence weight** on actions your own policy tried — making the policy imitate its best actions and steer away from its worst ones.

### Connection to Kakade & Langford (2002) — Performance Difference Lemma (PDL)

Kakade & Langford (2002) do **not** prove the differential Policy Gradient Theorem (that is Sutton et al., 1999 / Sutton & Barto Section 13.2). Instead, they prove its exact **finite-step** counterpart comparing *any* new policy $\pi'$ against a baseline policy $\pi$:

$$
v_{\pi'}(s_0) - v_\pi(s_0) = \frac{1}{1 - \gamma} \, \mathbb{E}_{s \sim \mu_{\pi'}, \, a \sim \pi'(\cdot \mid s)} \Big[ A_\pi(s, a) \Big]
$$

Notice how it mirrors the Policy Gradient Theorem closely: the visitation distribution $\mu_{\pi'}$ sits outside $A_\pi(s, a)$, and using a local approximation $\mu_{\pi'} \approx \mu_\pi$ lets you take safe, bounded steps (**Conservative Policy Iteration**), which directly led to **TRPO** and **PPO**.

> **Discounted-case nuance (Thomas, 2014; Nota & Thomas, 2020):** When $\gamma < 1$, $\mu_\pi(s)$ is the **discounted** state distribution ($\propto \sum_t \gamma^t \Pr(S_t = s \mid s_0, \pi)$), not the undiscounted stationary distribution. Exact REINFORCE keeps a $\gamma^t$ factor at step $t$ (Sutton & Barto Section 13.3); modern deep RL (including [reinforce.py](reinforce.py)) usually drops $\gamma^t$ so later steps aren't starved of gradient signal, trading a small theoretical bias for much better empirical learning.

- **Discrete actions:** $\pi_\theta(\cdot \mid s) = \text{Categorical}(\text{logits}=f_\theta(s))$.
- **Continuous actions:** $\pi_\theta(\cdot \mid s) = \mathcal{N}(\mu_\theta(s), \, \operatorname{diag}(\sigma_{\theta}^{2}))$, where $\ln \pi_\theta(a \mid s) = \sum_j \ln \mathcal{N}(a_j; \mu_j(s), \sigma_{j}^{2})$.

![Policy gradient intuition for discrete softmax and continuous Gaussian policies](assets/pg_intuition.png)

*Reading the figure:* Multiplying $\nabla_\theta \ln \pi_\theta(a \mid s)$ by a positive advantage pulls probability mass (or the Gaussian mean $\mu$) toward the sampled action; a negative advantage pushes it away.

---

## 2. REINFORCE Algorithm ([reinforce.py](reinforce.py))

Replaces the unknown $q_\pi(S_t, A_t)$ with an unbiased **Monte Carlo return** $G_t$ from a completed episode:

### Step 1 — Compute Monte Carlo returns backward

From $t = T - 1$ down to $0$:

$$
G_t = \sum_{k=0}^{T-t-1} \gamma^{k} R_{t+k+1}
$$

### Step 2 — Subtract optional learned baseline (`use_baseline=True`)

Estimate the advantage using a learned state-value network $V_w(s)$ and update it with MSE loss:

$$
\hat{A}_t = \operatorname{stop-grad}(G_t - V_w(S_t))
$$

$$
\mathcal{L}_V(w) = \frac{1}{T} \sum_{t=0}^{T-1} (V_w(S_t) - G_t)^{2}
$$

Because $\sum_a b(s) \nabla_\theta \pi_\theta(a \mid s) = b(s) \nabla_\theta (1) = 0$, subtracting any state-dependent baseline leaves the expected gradient **unbiased** while lowering variance.

### Step 3 — Optional per-episode standardization (`normalize_returns=True`)

$$
\hat{A}_t \leftarrow \frac{\hat{A}_t - \bar{A}}{\operatorname{std}(A) + 10^{-8}}
$$

### Step 4 — Minimize negative policy objective (+ entropy bonus)

With $\beta_{\text{ent}}$ equal to `entropy_coef` and $\mathcal{H}(\pi) = -\mathbb{E}[\ln \pi(a \mid s)]$:

$$
\mathcal{L}_\pi(\theta) = -\frac{1}{T} \sum_{t=0}^{T-1} \hat{A}_t \ln \pi_\theta(A_t \mid S_t) - \beta_{\text{ent}} \cdot \frac{1}{T} \sum_{t=0}^{T-1} \mathcal{H}(\pi_\theta(\cdot \mid S_t))
$$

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
