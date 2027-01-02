# Proximal Policy Optimization (PPO) — and How It Connects to PG, GRPO & DPO

## Scope & Files
- **Algorithm:** [ppo.py](ppo.py) (`PPO`, PPO-Clip)
- **Runner:** `rollout_loop` (`src/rl_gym/runners/rollout_loop.py`)
- **Obs Normalizer:** `RunningMeanStd` (`src/rl_gym/core/normalizer.py`, enabled via `MuJoCoEnvAdapter(normalize_obs=true)`)
- **Agent:** `MLPActorCriticAgent` (separate actor $\pi_\theta$ and critic $V_w$ MLPs)
- **Configs:** `configs/ppo/ppo_inverted_pendulum.yaml`, `configs/ppo/ppo_hopper.yaml`
- **References:**
  - Kakade, S., & Langford, J. (2002). *Approximately Optimal Approximate Reinforcement Learning*, ICML (Performance Difference Lemma & Conservative Policy Iteration).
  - Schulman, J. et al. (2015). *Trust Region Policy Optimization (TRPO)*, ICML.
  - Schulman, J. et al. (2016). *High-Dimensional Continuous Control Using Generalized Advantage Estimation (GAE)*, ICLR.
  - Schulman, J. et al. (2017). *Proximal Policy Optimization Algorithms (PPO)*, arXiv:1707.06347.
  - Rafailov, R. et al. (2023). *Direct Preference Optimization (DPO)*, NeurIPS.
  - Shao, Z. et al. (2024). *DeepSeekMath (GRPO)*, arXiv:2402.03300.

---

## 1. Why Plain Policy Gradient & A2C Collapse (and How PPO Fixes It)

In [REINFORCE](../policy_gradient/README.md) and [A2C](../actor_critic/README.md), every rollout batch can only be used for **one** gradient step — once $\theta$ moves, the data is stale (off-policy). Worse, if a single gradient step moves $\pi_\theta$ too far, the agent collects terrible data next and can collapse mid-training (like the dip we saw on `InvertedPendulum-v5`).

**Kakade & Langford (2002)** proved why safe steps matter via the Performance Difference Lemma:

$$
v_{\pi_{\text{new}}}(s_0) - v_{\pi_{\text{old}}}(s_0) = \frac{1}{1 - \gamma} \, \mathbb{E}_{s \sim \mu_{\pi_{\text{new}}}, \, a \sim \pi_{\text{new}}(\cdot \mid s)} \Big[ A_{\pi_{\text{old}}}(s, a) \Big]
$$

Replacing $\mu_{\pi_{\text{new}}}$ with the sampled $\mu_{\pi_{\text{old}}}$ only stays valid while **$\pi_{\text{new}}$ stays close to $\pi_{\text{old}}$**. Using importance sampling, the surrogate objective is:

$$
r_t(\theta) = \frac{\pi_\theta(A_t \mid S_t)}{\pi_{\theta_{\text{old}}}(A_t \mid S_t)} = \exp\Big( \ln \pi_\theta(A_t \mid S_t) - \ln \pi_{\theta_{\text{old}}}(A_t \mid S_t) \Big)
$$

$$
\mathcal{L}_{\text{CPI}}(\theta) = \mathbb{E}_t \Big[ r_t(\theta) \, \hat{A}_t \Big]
$$

- **TRPO** keeps $\pi_\theta$ close using a hard KL constraint (conjugate gradient + Fisher matrix — accurate but complex).
- **PPO-Clip** achieves the same safety with a simple `clamp` — allowing **multiple epochs of shuffled minibatch updates** on the same rollout batch!

---

## 2. PPO-Clip Objective (Step-by-Step, matching [ppo.py](ppo.py))

### Step 1 — Compute multi-episode GAE($\gamma, \lambda$)

Across a fixed-horizon rollout of `rollout_steps` transitions, let $m_t = 0$ if `terminated` else $1$, and let $g_t = 0$ if `terminated or truncated` else $1$:

$$
\delta_t = R_{t+1} + \gamma \, m_t \, V_w(S_{t+1}) - V_w(S_t)
$$

$$
\hat{A}_t = \delta_t + \gamma \lambda \, g_t \, \hat{A}_{t+1}
$$

Critic return targets are $\hat{R}_t = \hat{A}_t + V_w(S_t)$. Notice the subtle bug PPO prevents: on a **time-limit truncation**, we still bootstrap $V_w(S_{t+1})$ ($m_t = 1$), while resetting the GAE chain to the next episode ($g_t = 0$).

### Step 2 — Standardize advantages across the full rollout

$$
\tilde{A}_t = \frac{\hat{A}_t - \bar{A}}{\text{std}(A) + 10^{-8}}
$$

### Step 3 — Clipped surrogate policy loss

For each shuffled minibatch over `n_epochs` epochs:

$$
r_t(\theta) = \exp\Big( \ln \pi_\theta(A_t \mid S_t) - \ln \pi_{\theta_{\text{old}}}(A_t \mid S_t) \Big)
$$

$$
\mathcal{L}_{\text{clip}}(\theta) = -\mathbb{E}_t \Big[ \min\big( r_t(\theta)\tilde{A}_t, \; \text{clip}(r_t(\theta), \, 1 - \varepsilon, \, 1 + \varepsilon)\tilde{A}_t \big) \Big]
$$

- When **$\tilde{A}_t > 0$** (good action): stops rewarding increases once $r_t > 1 + \varepsilon$.
- When **$\tilde{A}_t < 0$** (bad action): stops penalizing decreases once $r_t < 1 - \varepsilon$.

### Step 4 — Clipped value loss + entropy bonus

$$
V_{\text{clip}} = V_{\text{old}} + \text{clip}\big( V_w(S_t) - V_{\text{old}}, \, -\varepsilon, \, +\varepsilon \big)
$$

$$
\mathcal{L}_V(w) = \frac{1}{2} \, \mathbb{E}_t \Big[ \max\big( (V_w(S_t) - \hat{R}_t)^{2}, \; (V_{\text{clip}} - \hat{R}_t)^{2} \big) \Big]
$$

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{clip}}(\theta) + c_v \, \mathcal{L}_V(w) - c_e \, \mathbb{E}_t \big[ \mathcal{H}(\pi_\theta(\cdot \mid S_t)) \big]
$$

---

## 3. Reading PPO Diagnostics (Don't Just Look at Return!)

- **`approx_kl`** $= \mathbb{E}[(r_t - 1) - \ln r_t]$: Schulman's non-negative KL estimate between $\pi_{\text{old}}$ and $\pi_{\text{new}}$. Healthy range is typically `0.005`–`0.03`. If it spikes past `0.05`, lower `lr_actor` or set `target_kl`.
- **`clip_fraction`**: Fraction of minibatch ratios falling outside $[1-\varepsilon, 1+\varepsilon]$. Healthy range is roughly `0.05`–`0.25` (if `0.0`, updates are too tiny; if `> 0.5`, updates are too aggressive).
- **`explained_variance`** $= 1 - \dfrac{\text{Var}(\hat{R} - V)}{\text{Var}(\hat{R})}$: Measures how well the critic predicts actual returns (`1.0` = perfect, `0.0` = guessing the mean, `< 0.0` = worse than constant).

---

## 4. The Unifying Family Tree: PG, PPO, GRPO & DPO

All four modern RL algorithms are variations on the **exact same log-probability update** we derived in [policy_gradient/README.md](../policy_gradient/README.md):

| Algorithm | Domain | Has Critic $V_w$? | What Replaces $q_\pi$ / Advantage? | How Updates Stay Safe |
| :--- | :--- | :--- | :--- | :--- |
| **REINFORCE** | Control / Games | Optional baseline | Full MC return $G_t$ (or $G_t - V_w$) | 1 step per batch |
| **PPO** | Robotics / MuJoCo / Isaac Lab / RLHF | Yes ($V_w$) | GAE($\gamma, \lambda$) | Clipped ratio $r_t(\theta)$ (+ optional KL stop) |
| **GRPO** | LLM Reasoning (math, code) | **No** | Group-normalized reward across $G$ samples per prompt | PPO-style clipped ratio + KL penalty to $\pi_{\text{ref}}$ |
| **DPO** | LLM Preference Alignment | **No** | Offline chosen/rejected pair $(y_w, y_l)$ | Implicit KL penalty $\beta$ to frozen $\pi_{\text{ref}}$ |

### How GRPO connects to PPO
GRPO drops the expensive value network $V_w$ (which for an LLM is as large as the policy itself!). For each prompt $q$, sample a group of $G$ completions with rewards $\{r_1, \dots, r_G\}$ and replace GAE with the **group-normalized reward**:

$$
\hat{A}_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + 10^{-8}}
$$

Then plug $\hat{A}_i$ straight into the **exact same PPO-Clip objective** plus a KL penalty toward a frozen reference model $\pi_{\text{ref}}$!

### How DPO connects to Policy Gradient / KL-regularized RL
KL-regularized RL maximizes $\mathbb{E}[r(x, y)] - \beta \, D_{\text{KL}}(\pi_\theta \Vert \pi_{\text{ref}})$. That objective has a closed-form optimal policy linking reward $r(x, y)$ directly to $\beta \ln \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$. Substituting that identity into the Bradley–Terry preference model cancels the partition function and turns RL into a **pure BCE / logistic loss** over offline pairs $(x, y_w, y_l)$:

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \ln \sigma \left( \beta \ln \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \ln \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]
$$

Notice that **DPO closes the circle** back to our BCE parallel in [policy_gradient/README.md](../policy_gradient/README.md): it literally pushes $\ln \pi_\theta(y_w \mid x)$ **up** and $\ln \pi_\theta(y_l \mid x)$ **down** relative to $\pi_{\text{ref}}$.

---

## 5. `Hopper-v5` Demo: Why Scaling, Orthogonal Init & LR Decay Matter

Same `PPO` math, same `64x64` MLP, same 1M steps — adding `RewardNormalizer`, orthogonal init, and linear LR decay broke `Hopper-v5` out of the lunge-and-fall trap (`876.5` → `3,310.7`, `3.55x` farther, `0` falls). See full bot specs in [../../envs/mujoco/hopper/README.md](../../envs/mujoco/hopper/README.md):

| Before: Lunge & Fall (`876.5`, 227 steps, 5.21 m) | After: Rhythmic Hopping (`3,310.7`, 1,000 steps, 18.50 m) |
| :---: | :---: |
| ![Hopper before CleanRL tricks](../../envs/mujoco/hopper/assets/hopper_before.gif) | ![Hopper after CleanRL tricks](../../envs/mujoco/hopper/assets/hopper_after.gif) |

## 6. Next Stop: Real MuJoCo Robots & the 3 Hard Skills

See [../../envs/mujoco/panda/README.md](../../envs/mujoco/panda/README.md) for our imported **Franka Emika Panda** reaching and cube pick-and-lift reward ablation study.

Once `PPO` works cleanly on `InvertedPendulum-v5` and `Hopper-v5`, applying it to a custom robot (e.g., from **MuJoCo Menagerie**) revolves around three engineering skills:

1. **Reward design:** Balance a progress term (velocity or distance to goal) against penalties (torque/energy, action smoothness/jerk, posture tilt, illegal contacts). Small weight imbalances cause reward hacking (vibrating in place, flinging forward and falling).
2. **Action & observation scaling:** Normalize observations (`normalize_obs: true`), clip extreme values (`obs_clip`), and keep Gaussian actions mapped cleanly inside physical actuator torque limits (`clip_actions: true`).
3. **Termination conditions:** Distinguish **true failures** (robot fell, `terminated=True`, bootstrap = `0`) from **time-limit cutoffs** (`truncated=True`, keep bootstrapping $V_w(S_{t+1})$).

*(On macOS, train headless with `.venv/bin/python` and open interactive 3D viewers with `mjpython`.)*
