# Algorithm Guide & Mathematical Reference

Every algorithm family folder in `src/rl_gym/algorithms/` is self-contained: its `README.md` holds the rendered LaTeX math notations (`$...$` / `$$...$$`), derivations, scope, and pseudocode **right beside** one `.py` file per algorithm.

## Learning Path & Master Comparison

| Family | Algorithm | Code | Scope / Guide | Policy Type | Bootstraps? | Function Approx | Action Space |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bandits** | $\varepsilon$-Greedy | [epsilon_greedy.py](bandits/epsilon_greedy.py) | [bandits/README.md](bandits/README.md) | On-policy | No | Tabular | Discrete |
| **Bandits** | UCB | [ucb.py](bandits/ucb.py) | [bandits/README.md](bandits/README.md) | On-policy | No | Tabular | Discrete |
| **Bandits** | Gradient Bandit | [gradient_bandit.py](bandits/gradient_bandit.py) | [bandits/README.md](bandits/README.md) | On-policy | No | Tabular (softmax) | Discrete |
| **DP** | Iterative Policy Evaluation | [policy_evaluation.py](dp/policy_evaluation.py) | [dp/README.md](dp/README.md) | Prediction | Yes (exact model) | Tabular | Discrete |
| **DP** | Policy Iteration | [policy_iteration.py](dp/policy_iteration.py) | [dp/README.md](dp/README.md) | Control | Yes (exact model) | Tabular | Discrete |
| **DP** | Value Iteration | [value_iteration.py](dp/value_iteration.py) | [dp/README.md](dp/README.md) | Control | Yes (exact model) | Tabular | Discrete |
| **MC** | First-Visit MC Prediction | [first_visit_prediction.py](mc/first_visit_prediction.py) | [mc/README.md](mc/README.md) | Prediction | No | Tabular | Discrete |
| **MC** | $\varepsilon$-Soft MC Control | [epsilon_soft_control.py](mc/epsilon_soft_control.py) | [mc/README.md](mc/README.md) | On-policy | No | Tabular | Discrete |
| **MC** | Off-Policy MC (WIS) | [off_policy_wis.py](mc/off_policy_wis.py) | [mc/README.md](mc/README.md) | Off-policy | No | Tabular | Discrete |
| **TD** | TD(0) | [td0.py](td/td0.py) | [td/README.md](td/README.md) | Prediction | Yes (1-step) | Tabular | Discrete |
| **TD** | SARSA | [sarsa.py](td/sarsa.py) | [td/README.md](td/README.md) | On-policy | Yes (1-step) | Tabular | Discrete |
| **TD** | Q-Learning | [q_learning.py](td/q_learning.py) | [td/README.md](td/README.md) | Off-policy | Yes (1-step) | Tabular | Discrete |
| **TD** | Expected SARSA | [expected_sarsa.py](td/expected_sarsa.py) | [td/README.md](td/README.md) | On/Off-policy | Yes (1-step) | Tabular | Discrete |
| **TD** | $n$-Step SARSA | [n_step_sarsa.py](td/n_step_sarsa.py) | [td/README.md](td/README.md) | On-policy | Yes ($n$-step) | Tabular | Discrete |
| **TD / Planning** | Dyna-Q | [dyna_q.py](td/dyna_q.py) | [td/README.md](td/README.md) | Off-policy | Yes (1-step + model) | Tabular | Discrete |
| **Value Approx** | Semi-Gradient TD(0) | [semi_grad_td0.py](value_approx/semi_grad_td0.py) | [value_approx/README.md](value_approx/README.md) | Prediction | Yes (1-step) | Linear / Tile Coding | Any |
| **Value Approx** | Semi-Gradient SARSA | [semi_grad_sarsa.py](value_approx/semi_grad_sarsa.py) | [value_approx/README.md](value_approx/README.md) | On-policy | Yes (1-step) | Linear / Tile Coding | Discrete |
| **Value Approx** | Semi-Gradient Q-Learning | [semi_grad_q_learning.py](value_approx/semi_grad_q_learning.py) | [value_approx/README.md](value_approx/README.md) | Off-policy | Yes (1-step) | Linear / Tile Coding | Discrete |
| **Value Approx** | DQN | [dqn.py](value_approx/dqn.py) | [value_approx/README.md](value_approx/README.md) | Off-policy | Yes (target net) | Neural MLP | Discrete |
| **Policy Gradient** | REINFORCE (+ Baseline) | [reinforce.py](policy_gradient/reinforce.py) | [policy_gradient/README.md](policy_gradient/README.md) | On-policy | No (MC return) | Neural MLP | Discrete / Continuous |
| **Actor-Critic** | One-Step Actor-Critic | [one_step_ac.py](actor_critic/one_step_ac.py) | [actor_critic/README.md](actor_critic/README.md) | On-policy | Yes (1-step TD) | Neural MLP | Discrete / Continuous |
| **Actor-Critic** | A2C (with GAE($\lambda$)) | [a2c.py](actor_critic/a2c.py) | [actor_critic/README.md](actor_critic/README.md) | On-policy | Yes (GAE($\lambda$)) | Neural MLP | Discrete / Continuous |
| **PPO** | PPO-Clip (with GAE($\lambda$)) | [ppo.py](ppo/ppo.py) | [ppo/README.md](ppo/README.md) | On-policy (multi-epoch) | Yes (GAE($\lambda$)) | Neural MLP | Discrete / Continuous |
| **GRPO** | Group Relative Policy Optimization | [grpo.py](grpo/grpo.py) | [grpo/README.md](grpo/README.md) | On-policy (group) | No (group outcome) | Neural MLP (no critic) | Discrete / Continuous |
| **DPO** | Direct Preference Optimization | [dpo.py](dpo/dpo.py) | [dpo/README.md](dpo/README.md) | Offline (pairwise) | No (preference pair) | Neural MLP (no critic) | Discrete / Continuous |

## Shared Notation

- $S_t, A_t, R_{t+1}$: state, action, and reward at discrete step $t$.
- $\gamma \in [0, 1]$: discount factor.
- $\alpha$: step size / learning rate.
- $\pi_\theta(a \mid s)$: parameterized stochastic policy with weights $\theta$.
- $V(s), \hat{v}(s, \mathbf{w})$: true and approximated state-value functions.
- $Q(s, a), \hat{q}(s, a, \mathbf{w})$: true and approximated action-value functions.
- $G_t = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}$: discounted return from step $t$.
- $\text{terminated}$ vs $\text{truncated}$: true MDP terminal states set the bootstrap value to $0$; time-limit truncations keep bootstrapping.
