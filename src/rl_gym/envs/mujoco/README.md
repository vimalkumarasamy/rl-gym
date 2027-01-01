# MuJoCo Environments & Franka Emika Panda

## Imported Robot Asset
- **Model:** [Franka Emika Panda](assets/franka_emika_panda/) (7-DoF arm + parallel gripper), imported from [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0, see `assets/franka_emika_panda/LICENSE`).
- **Custom scene:** [reach_scene.xml](assets/franka_emika_panda/reach_scene.xml) adds a translucent red mocap target sphere moved randomly on every reset.
- **Adapter:** [panda_reach.py](panda_reach.py) (`ENVS.register("panda_reach")`).

## Task Spec (`PandaReachEnvAdapter`)
- **Observation (`23` floats):** `[qpos (7), qvel (7), ee_pos (3), goal_pos (3), goal - ee (3)]`
- **Action (`7` floats in `[-1, 1]`):** scaled delta joint-position targets applied at **25 Hz** (`frame_skip=20`, physics `dt=0.002s`).
- **Goal box:** random 3D point inside `x=[0.30, 0.62], y=[-0.25, 0.25], z=[0.25, 0.60]`.

## Practicing the 3 Hard Skills of Real Robotics RL

1. **Action & Observation Scaling**
   - `action_scale: 0.06` rad per step keeps motion smooth and physical.
   - `clip_actions: true` clamps outputs to `[-1, 1]` and actuator commands inside physical joint limits.
   - `normalize_obs: true` applies online `RunningMeanStd` (saved in checkpoints & frozen during eval).
   - `normalize_reward: true` scales rewards by running std of discounted returns during training only.

2. **Reward Design (all terms logged in `info`):**

$$
r_t = -w_{\text{dist}} \, d_t + w_{\text{prec}} \, e^{-10 d_t} - w_{\text{ctrl}} \, \|a_t\|^{2} + w_{\text{succ}} \, \mathbb{I}[d_t < 0.04]
$$

   - Try ablating `precision_weight`, `action_penalty`, or `success_bonus` in `configs/ppo/ppo_panda_reach.yaml` and watching the robot!

3. **Termination Conditions**
   - `terminate_on_success: false` (default): arm must **reach and hold** until the 100-step time limit (`truncated=True`, critic keeps bootstrapping).
   - Set `terminate_on_success: true` to test **reach-and-stop** (`terminated=True`, bootstrap = `0`).

## Demo Rollout: Before vs. After (PPO, 62 s on CPU)

Same 4 random target spheres (`seed=123..126`):

| Before Training (Untrained Random Policy) | After Training (PPO, 204k steps / 62 s) |
| :---: | :---: |
| ![Franka Panda untrained flailing](assets/demos/panda_before.gif) | ![Franka Panda reaching 4 targets](assets/demos/panda_reach.gif) |
| `0/4` success — missed by `0.30–1.16 m` (`return: -81 to -10`) | **`4/4` success** — **`1–6 mm`** error (`return: +231 to +234`) |

## Commands

```bash
# Train PPO on Franka Panda reaching
.venv/bin/python experiments/train.py --config configs/ppo/ppo_panda_reach.yaml

# Record headless GIF / MP4 rollout
.venv/bin/python experiments/record_mujoco.py \
  --config configs/ppo/ppo_panda_reach.yaml \
  --checkpoint outputs/<run_dir>/checkpoint_final.pkl \
  --episodes 3 --output outputs/<run_dir>/panda_reach.gif

# Open interactive 3D viewer on macOS (requires mjpython)
.venv/bin/mjpython experiments/record_mujoco.py \
  --mode view \
  --config configs/ppo/ppo_panda_reach.yaml \
  --checkpoint outputs/<run_dir>/checkpoint_final.pkl
```
