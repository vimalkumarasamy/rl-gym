# Algorithm Mathematical Reference

Every algorithm family implemented in `rl-gym` has a self-contained Markdown guide with rendered LaTeX equations (`$...$` / `$$...$$`), symbol definitions, update pseudocode, and links directly to the Python implementation.

## Master Index & Comparison

| Family | Algorithm | Doc | Code | Policy Type | Bootstraps? | Function Approx | Action Space |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bandits** | $\varepsilon$-Greedy | [bandits.md](bandits.md) | `algorithms/bandits/` | On-policy | No | Tabular | Discrete |
| **Bandits** | UCB | [bandits.md](bandits.md) | `algorithms/bandits/` | On-policy | No | Tabular | Discrete |
| **Bandits** | Gradient Bandit | [bandits.md](bandits.md) | `algorithms/bandits/` | On-policy | No | Tabular (softmax) | Discrete |
| **DP** | Iterative Policy Evaluation | [dp.md](dp.md) | `algorithms/dp/` | Prediction | Yes (exact model) | Tabular | Discrete |
| **DP** | Policy Iteration | [dp.md](dp.md) | `algorithms/dp/` | Control | Yes (exact model) | Tabular | Discrete |
| **DP** | Value Iteration | [dp.md](dp.md) | `algorithms/dp/` | Control | Yes (exact model) | Tabular | Discrete |
| **MC** | First-Visit MC Prediction | [mc.md](mc.md) | `algorithms/mc/` | Prediction | No | Tabular | Discrete |
| **MC** | $\varepsilon$-Soft MC Control | [mc.md](mc.md) | `algorithms/mc/` | On-policy | No | Tabular | Discrete |
| **MC** | Off-Policy MC (WIS) | [mc.md](mc.md) | `algorithms/mc/` | Off-policy | No | Tabular | Discrete |
| **TD** | TD(0) | [td.md](td.md) | `algorithms/td/` | Prediction | Yes (1-step) | Tabular | Discrete |
| **TD** | SARSA | [td.md](td.md) | `algorithms/td/` | On-policy | Yes (1-step) | Tabular | Discrete |
| **TD** | Q-Learning | [td.md](td.md) | `algorithms/td/` | Off-policy | Yes (1-step) | Tabular | Discrete |
| **TD** | Expected SARSA | [td.md](td.md) | `algorithms/td/` | On/Off-policy | Yes (1-step) | Tabular | Discrete |
| **TD** | $n$-Step SARSA | [td.md](td.md) | `algorithms/td/` | On-policy | Yes ($n$-step) | Tabular | Discrete |
| **TD / Planning** | Dyna-Q | [td.md](td.md) | `algorithms/td/` | Off-policy | Yes (1-step + model) | Tabular | Discrete |
| **Value Approx** | Semi-Gradient TD(0) | [value_approx.md](value_approx.md) | `algorithms/value_approx/` | Prediction | Yes (1-step) | Linear / Tile Coding | Any |
| **Value Approx** | Semi-Gradient SARSA | [value_approx.md](value_approx.md) | `algorithms/value_approx/` | On-policy | Yes (1-step) | Linear / Tile Coding | Discrete |
| **Value Approx** | Semi-Gradient Q-Learning | [value_approx.md](value_approx.md) | `algorithms/value_approx/` | Off-policy | Yes (1-step) | Linear / Tile Coding | Discrete |
| **Value Approx** | DQN | [value_approx.md](value_approx.md) | `algorithms/value_approx/` | Off-policy | Yes (target net) | Neural MLP | Discrete |
| **Policy Gradient** | REINFORCE (+ Baseline) | [policy_gradient.md](policy_gradient.md) | `algorithms/policy_gradient/` | On-policy | No (MC return) | Neural MLP | Discrete / Continuous |
| **Actor-Critic** | One-Step Actor-Critic | [actor_critic.md](actor_critic.md) | `algorithms/actor_critic/` | On-policy | Yes (1-step TD) | Neural MLP | Discrete / Continuous |
| **Actor-Critic** | A2C (with GAE($\lambda$)) | [actor_critic.md](actor_critic.md) | `algorithms/actor_critic/` | On-policy | Yes (GAE($\lambda$)) | Neural MLP | Discrete / Continuous |

## Shared Notation

- $S_t, A_t, R_{t+1}$: state, action, and reward at discrete step $t$.
- $\gamma \in [0, 1]$: discount factor.
- $\alpha$: step size / learning rate.
- $\pi_\theta(a \mid s)$: parameterized stochastic policy with weights $\theta$.
- $V(s), \hat{v}(s, \mathbf{w})$: true and approximated state-value functions.
- $Q(s, a), \hat{q}(s, a, \mathbf{w})$: true and approximated action-value functions.
- $G_t = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}$: discounted return from step $t$.
- $\text{terminated}$ vs $\text{truncated}$: true MDP terminal states set the bootstrap value to $0$; time-limit truncations keep bootstrapping.
