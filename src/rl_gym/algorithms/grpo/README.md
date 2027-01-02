# Group Relative Policy Optimization (GRPO)

## Scope & Files
- **Algorithm:** [grpo.py](grpo.py) (`GRPO`)
- **Runner:** [grpo_loop.py](../../runners/grpo_loop.py) (`grpo_loop`)
- **Agent:** `MLPPolicyAgent(use_baseline=False)` (no critic network $V_w$!)
- **Config:** [grpo_panda_reach.yaml](../../../../configs/grpo/grpo_panda_reach.yaml)
- **Tests:** [test_grpo_dpo.py](../../../../tests/unit/test_grpo_dpo.py)
- **References:**
  - Shao, Z. et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)*, arXiv:2402.03300.
  - DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*, arXiv:2501.12948.
  - Schulman, J. (2020). *Approximating KL Divergence* (unbiased non-negative $k_3$ estimator).
  - Liu, Z. et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)* (optional `normalize_std: false`).

---

## 1. Why GRPO Exists: PPO Without the Critic

In [PPO](../ppo/README.md), we needed a **second neural network** (the critic $V_w$) just to compute the advantage baseline $\hat{A}_t$ via GAE($\gamma, \lambda$). For a 70B-parameter LLM, keeping a 70B critic in GPU memory nearly doubles VRAM cost.

**GRPO deletes the critic completely.** Instead of learning $V_w(s)$:
1. Reset to the **exact same starting state / prompt** $q$ and sample a **group** of $G$ rollouts $\{o_1, \dots, o_G\}$ from $\pi_{\theta_{\text{old}}}$.
2. Score each rollout with its scalar outcome return $R_i = \sum_t r_{i,t}$.
3. Use the **group average** as your baseline!

---

## 2. Step-by-Step Math (Exact Formula in [grpo.py](grpo.py))

### Step 1 — Group-Relative Outcome Advantage

For each group $g$ of $G$ rollouts started from the same seed / prompt with returns $\{R_{g,1}, \dots, R_{g,G}\}$:

$$
\mu_g = \frac{1}{G} \sum_{i=1}^{G} R_{g,i}, \qquad \sigma_g = \sqrt{\frac{1}{G} \sum_{i=1}^{G} (R_{g,i} - \mu_g)^{2}}
$$

- **Standard GRPO** (`normalize_std=True`):

$$
\hat{A}_{g,i} = \frac{R_{g,i} - \mu_g}{\sigma_g + 10^{-8}}
$$

- **Dr. GRPO** (`normalize_std=False`, avoids amplifying tiny reward noise inside easy/flat groups):

$$
\hat{A}_{g,i} = R_{g,i} - \mu_g
$$

If every rollout in a group scores identically ($\sigma_g < 10^{-8}$), $\hat{A}_{g,i} = 0$. The scalar $\hat{A}_{g,i}$ is broadcast to every step $t$ in rollout $(g, i)$.

### Step 2 — Importance Ratio & PPO-Clip Surrogate

Exactly like [PPO](../ppo/README.md), each action step uses the probability ratio:

$$
r_{i,t}(\theta) = \frac{\pi_\theta(a_{i,t} \mid s_{i,t})}{\pi_{\theta_{\text{old}}}(a_{i,t} \mid s_{i,t})} = \exp\Big( \ln \pi_\theta(a_{i,t} \mid s_{i,t}) - \ln \pi_{\theta_{\text{old}}}(a_{i,t} \mid s_{i,t}) \Big)
$$

$$
\mathcal{L}_{\text{clip}}(\theta) = -\mathbb{E}_{i,t} \Big[ \min\big( r_{i,t}(\theta) \hat{A}_{g,i}, \; \text{clip}(r_{i,t}(\theta), \, 1 - \varepsilon, \, 1 + \varepsilon) \hat{A}_{g,i} \big) \Big]
$$

### Step 3 — Schulman's Non-Negative $k_3$ KL Penalty to $\pi_{\text{ref}}$

Unlike standard PPO (which only clips against $\pi_{\theta_{\text{old}}}$), GRPO adds an explicit KL penalty anchoring $\pi_\theta$ to a frozen reference policy $\pi_{\text{ref}}$ (periodically synced via `sync_ref_every`):

$$
D_{\text{KL}}^{\text{k3}}(\pi_\theta \,\|\, \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}(a \mid s)}{\pi_\theta(a \mid s)} - \ln \frac{\pi_{\text{ref}}(a \mid s)}{\pi_\theta(a \mid s)} - 1
$$

Because $e^x - x - 1 \ge 0$ for all $x \in \mathbb{R}$, this estimator is **always non-negative** and **unbiased**.

### Step 4 — Total GRPO Loss (Zero Value Loss!)

$$
\mathcal{L}_{\text{GRPO}}(\theta) = \mathcal{L}_{\text{clip}}(\theta) + \beta \, \mathbb{E}_{i,t}\left[ D_{\text{KL}}^{\text{k3}}(\pi_\theta \,\|\, \pi_{\text{ref}}) \right] - c_e \, \mathbb{E}_{i,t}\left[ \mathcal{H}(\pi_\theta(\cdot \mid s_{i,t})) \right]
$$

---

## 3. Reading GRPO Diagnostics

- **`adv_std`**: Should sit near `1.0` when `normalize_std=True`. If it drops toward `0`, your group rollouts are all scoring identically (increase exploration or widen reset variance).
- **`kl_ref`**: $k_3$ KL distance to $\pi_{\text{ref}}$. Drops right after each `sync_ref_every` refresh and grows slowly as $\pi_\theta$ improves.
- **`approx_kl` / `clip_fraction`**: Same meaning as PPO — healthy `approx_kl` is roughly `0.005`–`0.02`, healthy `clip_fraction` is `0.05`–`0.20`.

---

## 4. Robotics vs. LLMs

- **LLMs (primary home):** Sampling $G$ answers from the same text prompt is trivial, and deleting the critic saves half the VRAM.
- **Robotics:** Works cleanly whenever you can **reset to the exact same state $G$ times** in simulation (`env.reset(seed=group_seed)` in MuJoCo or parallel state snapshots in Isaac Lab). It is harder on real physical robots, where you cannot replay the exact initial state 8 times in a row.

---

## 5. Sample Use Case: Critic-Free GRPO on Franka Emika Panda (3D Reaching)

```bash
.venv/bin/python experiments/train.py --config configs/grpo/grpo_panda_reach.yaml
```

Setup: `MLPPolicyAgent(use_baseline=False)` (**zero critic**), `4` start seeds per update × `8` rollouts per seed (`group_size=8`), `50`-step episodes, `80` updates (`128,000` env steps, **`25 s`** on CPU).

| Eval Metric (20 held-out seeds `123..142`) | GRPO (`no critic`, `25 s`) |
| :--- | ---: |
| **Mean Return** (`50` steps) | **`110.69 ± 3.66`** |
| **Mean Final Error** | **`0.0058 m` (`5.8 mm`)** |
| **Worst-Case Final Error** | **`0.0100 m` (`10.0 mm`)** |
| **Success Rate** (`< 40 mm`) | **`100.0%` (`20/20`)** |

Training curve (`eval_mean_return` on `10` deterministic seeds):
- Update `20` (`32k` steps): `33.98 ± 38.08`
- Update `40` (`64k` steps): `94.62 ± 27.21`
- Update `60` (`96k` steps): `108.07 ± 4.17`
- Update `80` (`128k` steps): **`109.81 ± 3.78`**
