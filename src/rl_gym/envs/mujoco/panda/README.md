# Franka Emika Panda — Reaching & Cube Pick-and-Lift

## Robot Asset & Folder Layout
- **Model:** [Franka Emika Panda](assets/) (7-DoF arm + parallel gripper), imported from [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0, see `assets/LICENSE`).
- **Environments:**
  - [reach.py](reach.py) (`panda_reach`) — reach and hold a ghost red target sphere (`assets/reach_scene.xml`).
  - [pick_lift.py](pick_lift.py) (`panda_pick_lift`) — grasp and lift a **solid dynamic red cube** (`freejoint`, `0.08 kg`, friction `1.5`, collisions on) using an **8th gripper action** (`assets/pick_scene.xml`).
- **Demos:** [demos/](demos/) (compressed showcase GIFs).
- **Configs:** `configs/ppo/ppo_panda_reach.yaml`, `configs/panda/pick_v1_sparse.yaml` .. `pick_v5_clean.yaml`.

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

## Experiment 2: Physical Cube Pick-and-Lift — 5-Version Reward Ablation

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
| **`v5_clean`** | `v4` with grasp gated (`lift > 0.02 m`) + ready-pose reg | `85.1` | **`0.007 m`** | `0.008 m` (ep 2: `0.029 m`) | `0.006 m` | **`0.0%`** | **No ground hacking** — just started lifting at step 91 as budget/LR ended |

### Per-Term Reward Diagnostics (10-ep deterministic eval, `seed=123..132`)

| Term | `v3_lift` (`100%`) | `v4_full` (`0%`) | `v5_clean` (`0%`) |
| :--- | ---: | ---: | ---: |
| `sparse` (`+10` if `lift >= 0.12 m`) | **`735.00`** | `0.00` | `0.00` |
| `reach` (`-dist`) | `-1.77` | `-1.72` | **`-1.52`** |
| `precision` (`exp(-10 * dist)`) | `85.61` | `86.06` | **`87.80`** |
| `lift` (`10 * cube_lift`) | **`153.77`** | `3.85` | `0.96` |
| `grasp` (`+1.5` bonus) | `0.00` | **`141.45`** (62%!) | `1.35` (lift-gated) |
| `ctrl` (`-0.01 * sum(a^2)`) | `0.00` | `-2.25` | `-2.00` |
| `impact` (`-0.5 * max(0, v-1)`) | `0.00` | **`0.00`** | **`0.00`** |
| `pose` (`-0.05 * ||q - q_ready||^2`) | `0.00` | `0.00` | `-1.53` |
| **`raw_reward` (total)** | **`972.61`** | `227.39` | `85.07` |

### Side-by-Side Demo GIFs

| `v1_sparse` (`0%` success) | `v2_reach` (`0%` success, `9 mm` dist) |
| :---: | :---: |
| ![v1_sparse](demos/pick_v1_sparse.gif) | ![v2_reach](demos/pick_v2_reach.gif) |

| `v3_lift` (**`100%` success**, `~20 cm` lift!) | `v4_full` (`0%` success — reward hacking!) |
| :---: | :---: |
| ![v3_lift](demos/pick_v3_lift.gif) | ![v4_full](demos/pick_v4_full.gif) |

| `v5_clean` (gated grasp + pose reg — ground hacking fixed, `2.9 cm` late lift on ep 2) |
| :---: |
| ![v5_clean](demos/pick_v5_clean.gif) |

### Key Lesson Learned
- **Too sparse (`v1`)** gives zero gradient on a 7-DoF + gripper arm.
- **Incomplete shaping (`v2`)** only teaches the stage you rewarded (reaching, not lifting).
- **Clean staged shaping (`v3`)** hits **`100.0%` pick-and-lift** (`19.8 cm` steady hold!) cleanly.
- **Unconditioned intermediate bonus (`v4`)** backfired: `impact` never fired (`0.00`) and `ctrl` was `<1%` (`-2.25`). The `+1.5`/step ground `grasp` bonus alone generated **`+141.45`/ep** (62% of total return!) for hugging the cube on the floor — creating a cozy local optimum so PPO stayed glued to the ground.
- **Progress-gated bonus + regularization (`v5_clean`)** eliminated the floor-hugging hack (`grasp` dropped `141.45 → 1.35`, only firing after lifting `> 2 cm` on ep 2, reaching `0.029 m` at `t=99` with `7 mm` TCP error). However, on the same `307,200`-step budget with `lr` annealed to `2e-6`, `r_ctrl` (`-2.00`) and `r_pose` (`-1.53`, growing from `-0.007/step` on the floor to `-0.089/step` at `2.9 cm` lift) slowed upward exploration — `eval_mean_return` jumped from `81.3 → 96.4 ± 27.9` right at update 150. Regularizers and action penalties help polish behavior, *after* the policy can reliably solve the task (or with a larger training budget).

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
