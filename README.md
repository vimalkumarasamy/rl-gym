# rl-gym

Personal, modular reinforcement learning research monorepo designed to grow cleanly from classical tabular RL through deep RL, LLM alignment, embodied VLA policies, and autonomous driving.

## Roadmap

1. **Phase 1 — Classical & Tabular RL (Implemented):** Bandits, Dynamic Programming, Monte Carlo, TD(0), SARSA, Q-learning, Expected SARSA, n-step SARSA, Dyna-Q.
2. **Function Approximation, Policy Gradient & Actor-Critic (Implemented):** Tile coding, linear semi-gradient TD(0)/SARSA/Q-learning, DQN (PyTorch MLP + replay + target net), REINFORCE (with optional baseline), One-Step Actor-Critic, and A2C with GAE($\lambda$) — discrete and continuous Gaussian actions.
3. **Phase 2–5 (Planned):** PPO/SAC on MuJoCo & NVIDIA Isaac Lab, LLM alignment (PPO/DPO/GRPO), embodied VLA, and autonomous driving.

## Mathematical Derivations & Study Guides

Each algorithm family under `src/rl_gym/algorithms/<family>/` is self-contained: its `README.md` holds the rendered LaTeX math notations, scope, derivations, and pseudocode directly alongside one annotated `.py` file per algorithm. Start from the master index in [src/rl_gym/algorithms/README.md](src/rl_gym/algorithms/README.md).

## Setup (macOS Apple Silicon)

Requires Python `3.11` (or `3.12`). Recommended via `uv`:

```bash
brew install uv
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev,viz,mujoco]"
```

For a zero-PyTorch tabular-only environment:

```bash
uv pip install -e ".[dev,viz]"
```

> **Linux/CUDA & Heavy Stacks:** Keep separate virtual environments per heavy phase (e.g. `.venv-isaac`, `.venv-llm`, `.venv-vla`) and install `pip install -e ".[<extra>]"` inside each to avoid cross-library version pin conflicts.

## Quickstart

```bash
# Multi-armed bandits (10-armed testbed)
python experiments/train.py --config configs/phase1/bandit_10arm.yaml

# Dynamic Programming (Value Iteration on FrozenLake-v1)
python experiments/train.py --config configs/phase1/dp_frozenlake.yaml

# Temporal-Difference control (CliffWalking-v0: Q-learning / SARSA / Expected SARSA)
python experiments/train.py --config configs/phase1/td_cliffwalking.yaml
python experiments/train.py --config configs/phase1/td_cliffwalking.yaml --override algorithm.name=sarsa

# Dyna-Q planning vs model-free Q-learning on Dyna Maze
python experiments/train.py --config configs/phase1/dyna_maze.yaml

# Function approximation, Policy Gradient & Actor-Critic
python experiments/train.py --config configs/value_approx/semi_grad_sarsa_mountaincar.yaml
python experiments/train.py --config configs/value_approx/dqn_cartpole.yaml
python experiments/train.py --config configs/policy_gradient/reinforce_cartpole.yaml
python experiments/train.py --config configs/actor_critic/one_step_ac_cartpole.yaml
python experiments/train.py --config configs/actor_critic/a2c_cartpole.yaml

# Headless MuJoCo + PyTorch MPS smoke test
python experiments/smoke_mujoco.py
```

> **macOS MuJoCo viewer note:** Headless stepping works with standard `python`. For interactive rendering (`render_mode="human"`), use `mjpython`.

## Verification

```bash
pytest
pytest -m mujoco
ruff check src tests
mypy src
```
