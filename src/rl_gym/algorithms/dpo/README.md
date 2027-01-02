# Direct Preference Optimization (DPO)

## Scope & Files
- **Algorithm:** [dpo.py](dpo.py) (`DPO`, `PreferencePair`)
- **Agent:** `MLPPolicyAgent(use_baseline=False)` (no critic network $V_w$ needed!)
- **Sample Use Case (Franka Panda):** [run_dpo_panda.py](../../../../experiments/run_dpo_panda.py)
- **Tests:** [test_grpo_dpo.py](../../../../tests/unit/test_grpo_dpo.py)
- **References:**
  - Bradley, R. A., & Terry, M. E. (1952). *Rank Analysis of Incomplete Block Designs*, Biometrika.
  - Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, NeurIPS, arXiv:2305.18290.
  - Mitchell, E. (2023). *A Note on DPO with Noisy Preferences (cDPO)* (optional `label_smoothing`).

---

## 1. Where DPO Fits (No Reward Model, No Critic, No Live Sim Loop)

In [PPO](../ppo/README.md) and classic RLHF, optimizing from human preferences takes **two painful stages**:
1. Fit a separate reward model $r_\psi(x, y)$ from preference pairs $(x, y_w, y_l)$.
2. Run online PPO against $r_\psi$ with a KL penalty to a frozen reference policy $\pi_{\text{ref}}$.

**DPO collapses both stages into one supervised logistic (BCE) loss.** Remember the [BCE parallel in Policy Gradient](../policy_gradient/README.md)? DPO takes it literally: no simulator rollouts during updates, no reward scalars, and no critic $V_w$!

---

## 2. Step-by-Step Math Derivation

### Step 1 — Start from KL-Constrained Policy Optimization

Maximize expected reward without drifting too far from a frozen reference policy $\pi_{\text{ref}}$:

$$
\max_{\pi} \; \mathbb{E}_{x \sim \mathcal{D}, \, y \sim \pi(\cdot \mid x)} [ r(x, y) ] - \beta \, D_{\text{KL}}( \pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x) )
$$

### Step 2 — Closed-Form Optimal Policy

Because the KL term is strictly convex, the unique optimal policy $\pi^{\star}$ has a closed form:

$$
\pi^{\star}(y \mid x) = \frac{1}{Z(x)} \, \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} \, r(x, y)\right)
$$

where $Z(x) = \sum_{y'} \pi_{\text{ref}}(y' \mid x) \exp\big(r(x, y') / \beta\big)$ is the partition function (normally intractable!).

### Step 3 — Invert to Express Reward in Terms of the Policy

Take the log of both sides and solve for $r(x, y)$:

$$
r(x, y) = \beta \ln \frac{\pi^{\star}(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \ln Z(x)
$$

### Step 4 — Plug into the Bradley-Terry Preference Model ($Z(x)$ Cancels!)

For a pair where trajectory $y_w$ (winner / chosen) is preferred over $y_l$ (loser / rejected):

$$
P(y_w \succ y_l \mid x) = \sigma( r(x, y_w) - r(x, y_l) )
$$

Because **both** $y_w$ and $y_l$ share the same context $x$, the intractable $\beta \ln Z(x)$ terms **cancel completely**:

$$
r(x, y_w) - r(x, y_l) = \beta \ln \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \ln \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}
$$

### Step 5 — The DPO Loss (Exact Formula in [dpo.py](dpo.py))

Define the implicit rewards (with optional per-step length normalization for variable-length trajectories):

$$
\hat{r}_\theta(x, y) = \beta \Big( \ln \pi_\theta(y \mid x) - \ln \pi_{\text{ref}}(y \mid x) \Big)
$$

$$
\Delta_\theta = \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l)
$$

Minimize the negative log-likelihood (binary cross-entropy with optional cDPO label smoothing $\alpha$):

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \Big[ (1 - \alpha) \ln \sigma(\Delta_\theta) + \alpha \ln \sigma(-\Delta_\theta) \Big]
$$

**Intuition:** Taking the gradient shows DPO pushes up $\ln \pi_\theta(y_w \mid x)$ and pushes down $\ln \pi_\theta(y_l \mid x)$ — weighted by $\sigma(-\Delta_\theta)$, which is **largest when the model currently ranks the pair wrong** and automatically shrinks once the margin is comfortable!

---

## 3. Reading DPO Diagnostics

- **`dpo_loss`**: Starts near $\ln 2 \approx 0.693$ (when $\pi_\theta = \pi_{\text{ref}}$, so $\Delta_\theta = 0$). Should fall smoothly below `0.693`.
- **`reward_margin`** $= \mathbb{E}[\hat{r}(y_w) - \hat{r}(y_l)]$: Gap between preferred and rejected implicit rewards. Should turn positive and grow steadily.
- **`reward_accuracy`** $= P(\Delta_\theta > 0)$: Fraction of offline pairs the policy correctly ranks higher than $\pi_{\text{ref}}$.
- **`chosen_reward` / `rejected_reward`**: Watch out if **both** drop negatively (classic DPO likelihood displacement) — lower `lr` or raise `beta`.

---

## 4. Robotics vs. LLMs

- **LLMs (primary home):** Human annotators compare two text completions `(y_w, y_l)` without writing a reward formula.
- **Robotics (niche but growing):** Useful when shaping a reward is hard (like Panda `v4_full` hacking!) or for fine-tuning VLA / diffusion robot policies from human trajectory comparisons.

---

## 5. Sample Use Case: Offline DPO on Franka Emika Panda (3D Reaching)

No reward scalar ever enters `DPO.update(...)`. Instead, [run_dpo_panda.py](../../../../experiments/run_dpo_panda.py) samples two rollouts from the **same reset seed** under $\pi_{\text{ref}}$ and records which trajectory ended closer to the red sphere (`y_w` vs `y_l`).

```bash
.venv/bin/python experiments/run_dpo_panda.py --pairs 200 --epochs 5 --beta 0.5 --lr 3e-4
```

Measured output (20 held-out eval seeds `123..142`, zero critic, zero live sim during updates):

| Policy | Mean Return | Final Dist to Target | DPO Loss | Margin | Pair Acc |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Before DPO ($\pi_{\text{ref}}$)** | `-17.19` | `0.582 m` | `0.693` | `0.000` | `0.500` |
| **After DPO ($\pi_\theta$)** | **`-12.23`** | **`0.284 m`** | **`0.6059`** | **`+0.2170`** | **`0.813`** |

Just 200 offline preference pairs cut the Panda arm's reaching error **more than in half** (`0.582 m` to `0.284 m`) without a critic or reward function in the training loss.
