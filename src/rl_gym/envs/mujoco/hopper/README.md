# Hopper (`Hopper-v5`) — Locomotion Study

## Robot & Action Specs
- **Environment:** Gymnasium `Hopper-v5` via [../adapter.py](../adapter.py) (`ENVS.register("mujoco")`).
- **Observation (`11` floats):** torso height/angle, joint angles, and velocities.
- **Action (`3` floats in `[-1, 1]`):** normalized torques multiplied by gear `200.0` (up to `±200 N·m`) on `thigh_joint`, `leg_joint`, and `foot_joint`.
- **Physics:** MuJoCo `dt = 0.002s`, `frame_skip = 4` (`0.008s` per RL step).
- **Reward:** `1.0 * forward_velocity + 1.0 * alive - 0.001 * ||action||^2` (terminates if torso falls below `0.7m` or tilts past `±0.2 rad`).

## Before vs. After CleanRL PPO Tricks (1M steps, same 64x64 MLP)

| Before: Lunge & Fall (`876.5`, 227 steps, 5.21 m) | After: Rhythmic Hopping (`3,310.7`, 1,000 steps, 18.50 m) |
| :---: | :---: |
| ![Hopper before CleanRL tricks](assets/hopper_before.gif) | ![Hopper after CleanRL tricks](assets/hopper_after.gif) |

Adding `RewardNormalizer`, orthogonal init, and linear LR decay broke Hopper out of the lunge-and-fall trap (`eval_mean_return = 3,317.3 ± 2.1`, `1,000 / 1,000` steps).

## Configs
- `configs/ppo/ppo_hopper.yaml` (quick 200k-step smoke run)
- `configs/ppo/ppo_hopper_1m.yaml` (baseline 1M-step run without reward scaling)
- `configs/ppo/ppo_hopper_cleanrl.yaml` (CleanRL 1M-step recipe)
