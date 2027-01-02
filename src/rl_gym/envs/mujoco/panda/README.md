# Franka Emika Panda — Reaching & Cube Pick-and-Lift

## Robot Asset & Folder Layout
- **Model:** [Franka Emika Panda](assets/) (7-DoF arm + parallel gripper), imported from [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0, see `assets/LICENSE`).
- **Environments:**
  - [reach.py](reach.py) (`panda_reach`) — reach and hold a ghost red target sphere (`assets/reach_scene.xml`).
  - [pick_lift.py](pick_lift.py) (`panda_pick_lift`) — grasp and lift a **solid dynamic red cube** (`freejoint`, `0.08 kg`, friction `1.5`, collisions on) using an **8th gripper action** (`assets/pick_scene.xml`).
- **Demos:** [demos/](demos/) (compressed showcase GIFs).
- **Configs:** `configs/ppo/ppo_panda_reach.yaml`, `configs/panda/pick_v1_sparse.yaml` .. `pick_v4_full.yaml`.

Everything is **100% model-free**: MuJoCo integrates the physics, while PPO never sees arm lengths, masses, or kinematics — it learns strictly from sensor observations, actions, and scalar rewards.

---

## Experiment 1: 3D Reaching (Ghost Target)

- **Observation (`23` floats):** `[qpos (7), qvel (7), ee_pos (3), goal_pos (3), goal - ee (3)]`
- **Action (`7` floats in `[-1, 1]`):** delta joint-angle targets (`action_scale=0.06 rad`, `25 Hz`).
- **Reward:**

$$
r_t = -w_{\text{dist}} \, d_t + w_{\text{prec}} \, e^{-10 d_t} - w_{\text{ctrl}} \, \|a_t\|^{2} + w_{\text{succ}} \, \mathbb{I}[d_t < 0.04]
$$

| Before Training (Untrained Random Policy) | After Training (PPO, 204k steps / 62 s) |
| :---: | :---: |
| ![Franka Panda untrained flailing](demos/panda_before.gif) | ![Franka Panda reaching 4 targets](demos/panda_reach.gif) |
| `0/4` success — missed by `0.30–1.16 m` (`return: -81 to -10`) | **`4/4` success** — **`1–6 mm`** error (`return: +231 to +234`) |

---

## Experiment 2: Physical Cube Pick-and-Lift — 4-Version Reward Ablation

Same Panda arm, same solid cube (`5 cm`, `0.08 kg`), same PPO hyperparameters, same seed (`42`), and same budget (`307,200` steps / `150` updates) — **only the reward function changes**.

- **Observation (`28` floats):** `[qpos (7), qvel (7), finger_width (1), ee_pos (3), cube_pos (3), cube_vel (3), cube - ee (3), cube_lift (1)]`
- **Action (`8` floats in `[-1, 1]`):** `[:7]` delta joint angles (`0.05 rad`), `[7]` gripper (`-1` = closed, `+1` = open).
- **Success criterion:** lift cube at least **`0.12 m`** (`12 cm`) above the floor.

### Quantitative Results (10-episode deterministic eval)

| Version | Reward Terms Added | Mean Return | Final Dist to Cube | Max Lift | Final Lift | Success Rate | What Happened |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`v1_sparse`** | `+10` if `lift >= 0.12 m` | `0.0` | `0.724 m` | `0.000 m` | `0.000 m` | **`0.0%`** | Zero learning signal — arm drifted away |
| **`v2_reach`** | `+ (-dist)` | `-1.6` | **`0.009 m`** | `0.014 m` | `0.004 m` | **`0.0%`** | Nailed reaching (`9 mm`), never lifted |
| **`v3_lift`** | `+ exp(-10 * dist) + 10 * lift` | **`972.6`** | **`0.012 m`** | **`0.220 m`** | **`0.198 m`** | **`100.0%`** | Grasped, lifted to `~20 cm`, and held **10/10** |
| **`v4_full`** | `+ 1.5 grasp_bonus - 0.01 * ctrl - impact` | `227.4` | **`0.010 m`** | `0.009 m` | `0.008 m` | **`0.0%`** | **Reward hacking:** hugged cube on the floor! |

### Side-by-Side Demo GIFs

| `v1_sparse` (`0%` success) | `v2_reach` (`0%` success, `9 mm` dist) |
| :---: | :---: |
| ![v1_sparse](demos/pick_v1_sparse.gif) | ![v2_reach](demos/pick_v2_reach.gif) |

| `v3_lift` (**`100%` success**, `~20 cm` lift!) | `v4_full` (`0%` success — reward hacking!) |
| :---: | :---: |
| ![v3_lift](demos/pick_v3_lift.gif) | ![v4_full](demos/pick_v4_full.gif) |

### Key Lesson Learned
- **Too sparse (`v1`)** gives zero gradient on a 7-DoF + gripper arm.
- **Incomplete shaping (`v2`)** only teaches the stage you rewarded (reaching, not lifting).
- **Clean staged shaping (`v3`)** hits **`100.0%` pick-and-lift** (`19.8 cm` steady hold!) cleanly.
- **Unconditioned intermediate bonus (`v4`)** backfired: rewarding `+1.5`/step for closing fingers near the cube *on the floor* created a cozy local optimum (`+227` return, zero risk of dropping), so PPO stayed glued to the ground! Always gate sub-goal bonuses behind forward progress (or keep them strictly smaller than the goal reward).

---

## Commands

```bash
# Train any Panda reward version
.venv/bin/python experiments/train.py --config configs/panda/pick_v3_lift.yaml

# Record GIF / MP4
.venv/bin/python experiments/record_mujoco.py \
  --config configs/panda/pick_v3_lift.yaml \
  --checkpoint outputs/<run_dir>/checkpoint_final.pkl \
  --episodes 2 --output outputs/<run_dir>/pick_v3.gif

# Watch live in 3D on macOS (mjpython)
.venv/bin/mjpython experiments/record_mujoco.py \
  --mode view \
  --config configs/panda/pick_v3_lift.yaml \
  --checkpoint outputs/<run_dir>/checkpoint_final.pkl
```
