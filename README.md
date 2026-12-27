# rl-gym

Personal, modular reinforcement learning research monorepo designed to grow cleanly from classical tabular RL through deep RL, LLM alignment, embodied VLA policies, and autonomous driving.

## Roadmap

1. **Phase 1 — Classical & Tabular RL (Current):** Bandits, Dynamic Programming, Monte Carlo, TD(0), SARSA, Q-learning, Expected SARSA, n-step SARSA, Dyna-Q.
2. **Phase 2 — Deep RL & Physics Simulation:** DQN, Policy Gradients, Actor-Critic, SAC, PPO on **MuJoCo** (macOS/Linux) and **NVIDIA Isaac Lab** (Linux/CUDA).
3. **Phase 3 — Post-Training & Alignment:** PPO, DPO, and GRPO with Hugging Face + LoRA/PEFT.
4. **Phase 4 — Embodied AI & VLA:** Open X-Embodiment / LeRobot datasets, multimodal policies, hardware bridges.
5. **Phase 5 — Autonomous Driving:** Waymo / nuPlan / CARLA adapters and trajectory planners.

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
