"""Franka Emika Panda physical cube pick-and-lift environment (MuJoCo Menagerie MJCF).

Uses the exact same Panda arm as ``reach.py``, swapping the ghost target for a
solid dynamic cube (freejoint + mass + friction + collisions) and adding an 8th
gripper open/close action.

Supports 5 apples-to-apples reward ablations via ``reward_mode``:
  - ``v1_sparse``: +10 only when cube is lifted above target height (sparse signal!).
  - ``v2_reach``:  v1_sparse + dense -dist(ee, cube) compass.
  - ``v3_lift``:   v2_reach + precision kernel + lift-height shaping.
  - ``v4_full``:   v3_lift + grasp bonus - smoothness penalty - harsh-impact penalty.
  - ``v5_clean``:  v4_full with grasp bonus gated behind lift > 2 cm + ready-pose regularization.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import numpy as np

from rl_gym.core.normalizer import RewardNormalizer, RunningMeanStd
from rl_gym.core.registry import ENVS
from rl_gym.core.types import StepResult

RewardMode = Literal["v1_sparse", "v2_reach", "v3_lift", "v4_full", "v5_clean"]

_DEFAULT_SCENE = Path(__file__).resolve().parent / "assets" / "pick_scene.xml"
_TCP_LOCAL_OFFSET = np.array([0.0, 0.0, 0.1034], dtype=np.float64)
_CUBE_HALF_SIZE = 0.025


@ENVS.register("panda_pick_lift")
class PandaPickLiftEnvAdapter:
    """7-DoF Franka Emika Panda + gripper pick-and-lift environment.

    Observation (28 floats):
        [joint_pos (7), joint_vel (7), finger_width (1), ee_pos (3),
         cube_pos (3), cube_vel (3), cube_pos - ee_pos (3), cube_lift (1)]
    Action (8 floats in [-1, 1]):
        [:7] scaled delta joint-position targets (25 Hz)
        [7]  gripper command (-1 = closed, +1 = open)
    """

    num_envs: int = 1

    def __init__(
        self,
        xml_path: str | Path | None = None,
        render_mode: str | None = None,
        reward_mode: RewardMode = "v4_full",
        frame_skip: int = 20,
        max_episode_steps: int = 100,
        action_scale: float = 0.05,
        target_lift_height: float = 0.12,
        terminate_on_success: bool = False,
        clip_actions: bool = True,
        normalize_obs: bool = True,
        obs_clip: float = 10.0,
        normalize_reward: bool = False,
        reward_gamma: float = 0.99,
        reward_clip: float = 10.0,
        cube_xy_low: tuple[float, float] = (0.40, -0.10),
        cube_xy_high: tuple[float, float] = (0.54, 0.10),
    ) -> None:
        import mujoco

        if reward_mode not in {"v1_sparse", "v2_reach", "v3_lift", "v4_full", "v5_clean"}:
            raise ValueError(f"Unknown reward_mode '{reward_mode}'.")

        self._mujoco = mujoco
        scene = Path(xml_path) if xml_path is not None else _DEFAULT_SCENE
        if not scene.exists():
            raise FileNotFoundError(f"Panda pick scene not found at: {scene}")

        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.reward_mode: RewardMode = reward_mode
        self.frame_skip = int(frame_skip)
        self.max_episode_steps = int(max_episode_steps)
        self.action_scale = float(action_scale)
        self.target_lift_height = float(target_lift_height)
        self.terminate_on_success = bool(terminate_on_success)
        self.clip_actions = bool(clip_actions)
        self.normalize_obs = bool(normalize_obs)
        self.obs_clip = float(obs_clip)
        self.normalize_reward = bool(normalize_reward)
        self.cube_xy_low = np.asarray(cube_xy_low, dtype=np.float64)
        self.cube_xy_high = np.asarray(cube_xy_high, dtype=np.float64)

        self._hand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self._cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self._cube_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
        self._cube_qpos_adr = int(self.model.jnt_qposadr[self._cube_jnt_id])
        self._cube_qvel_adr = int(self.model.jnt_dofadr[self._cube_jnt_id])
        self._goal_mocap_id = int(
            self.model.body_mocapid[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "lift_goal")
            ]
        )

        # Ready hover pose positioned cleanly above the cube spawn region.
        self._ready_arm_qpos = np.array(
            [0.0, 0.30, 0.0, -2.05, 0.0, 2.35, 0.785], dtype=np.float64
        )
        self._arm_low = self.model.actuator_ctrlrange[:7, 0].copy()
        self._arm_high = self.model.actuator_ctrlrange[:7, 1].copy()

        self.obs_dim = 28
        self.action_dim = 8
        self.is_discrete_action = False
        self.num_actions = 0
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32
        )

        self.obs_rms: RunningMeanStd | None = (
            RunningMeanStd((self.obs_dim,)) if self.normalize_obs else None
        )
        self.reward_rms: RewardNormalizer | None = (
            RewardNormalizer(gamma=reward_gamma, clip=reward_clip)
            if self.normalize_reward
            else None
        )
        self._eval_mode = False
        self._rng = np.random.default_rng(0)
        self._step_count = 0

        self._renderer: Any = None
        self._viewer: Any = None

    def set_eval_mode(self, eval_mode: bool) -> None:
        """Freeze obs normalization and return raw rewards during evaluation."""
        self._eval_mode = bool(eval_mode)

    def _ee_pos(self) -> np.ndarray:
        pos = self.data.xpos[self._hand_id]
        rot = self.data.xmat[self._hand_id].reshape(3, 3)
        return pos + rot @ _TCP_LOCAL_OFFSET

    def _cube_pos(self) -> np.ndarray:
        return self.data.xpos[self._cube_body_id].copy()

    def _cube_vel(self) -> np.ndarray:
        return self.data.qvel[self._cube_qvel_adr : self._cube_qvel_adr + 3].copy()

    def _finger_width(self) -> float:
        return float(self.data.qpos[7] + self.data.qpos[8])

    def _raw_obs(self) -> np.ndarray:
        ee = self._ee_pos()
        cube_pos = self._cube_pos()
        cube_vel = self._cube_vel()
        cube_lift = max(0.0, float(cube_pos[2] - _CUBE_HALF_SIZE))
        return np.concatenate(
            [
                self.data.qpos[:7],
                self.data.qvel[:7],
                [self._finger_width()],
                ee,
                cube_pos,
                cube_vel,
                cube_pos - ee,
                [cube_lift],
            ]
        ).astype(np.float32)

    def _process_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        if self.obs_rms is None:
            return raw_obs
        if not self._eval_mode:
            self.obs_rms.update(raw_obs)
        return self.obs_rms.normalize(raw_obs, clip=self.obs_clip)

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._mujoco.mj_resetData(self.model, self.data)
        jitter = self._rng.uniform(-0.04, 0.04, size=7)
        self.data.qpos[:7] = np.clip(
            self._ready_arm_qpos + jitter, self._arm_low, self._arm_high
        )
        self.data.qpos[7:9] = 0.04  # open fingers
        self.data.ctrl[:7] = self.data.qpos[:7].copy()
        self.data.ctrl[7] = 255.0

        cube_xy = self._rng.uniform(self.cube_xy_low, self.cube_xy_high)
        q_adr = self._cube_qpos_adr
        self.data.qpos[q_adr : q_adr + 3] = [cube_xy[0], cube_xy[1], _CUBE_HALF_SIZE]
        self.data.qpos[q_adr + 3 : q_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.mocap_pos[self._goal_mocap_id] = [
            cube_xy[0],
            cube_xy[1],
            _CUBE_HALF_SIZE + self.target_lift_height,
        ]
        self._mujoco.mj_forward(self.model, self.data)
        self._step_count = 0

        if self.render_mode == "human":
            self.render()

        dist = float(np.linalg.norm(self._cube_pos() - self._ee_pos()))
        return self._process_obs(self._raw_obs()), {
            "distance": dist,
            "cube_lift": 0.0,
            "is_success": False,
        }

    def _compute_reward(
        self, act: np.ndarray, dist: float, cube_lift: float, cube_speed: float
    ) -> tuple[float, dict[str, float]]:
        is_lifted = cube_lift >= self.target_lift_height
        r_sparse = 10.0 if is_lifted else 0.0

        r_reach = 0.0
        r_precision = 0.0
        r_lift = 0.0
        r_grasp = 0.0
        r_ctrl = 0.0
        r_impact = 0.0
        r_pose = 0.0

        if self.reward_mode in {"v2_reach", "v3_lift", "v4_full", "v5_clean"}:
            r_reach = -dist
        if self.reward_mode in {"v3_lift", "v4_full", "v5_clean"}:
            r_precision = 1.0 * float(np.exp(-10.0 * dist))
            r_lift = 10.0 * cube_lift
        if self.reward_mode == "v4_full":
            if dist < 0.045 and self._finger_width() < 0.065:
                r_grasp = 1.5
            r_ctrl = -0.01 * float(np.sum(np.square(act)))
            if cube_speed > 1.0:
                r_impact = -0.5 * (cube_speed - 1.0)
        elif self.reward_mode == "v5_clean":
            # Progress-gated grasp bonus: only pays once cube is actually lifted off the floor.
            if cube_lift > 0.02 and dist < 0.045 and self._finger_width() < 0.065:
                r_grasp = 1.5
            r_ctrl = -0.01 * float(np.sum(np.square(act)))
            if cube_speed > 1.0:
                r_impact = -0.5 * (cube_speed - 1.0)
            # Gentle posture regularization toward the natural ready pose (fixes awkward twists).
            pose_err = float(np.sum(np.square(self.data.qpos[:7] - self._ready_arm_qpos)))
            r_pose = -0.05 * pose_err

        total = r_sparse + r_reach + r_precision + r_lift + r_grasp + r_ctrl + r_impact + r_pose
        return total, {
            "reward_sparse": r_sparse,
            "reward_reach": r_reach,
            "reward_precision": r_precision,
            "reward_lift": r_lift,
            "reward_grasp": r_grasp,
            "reward_ctrl": r_ctrl,
            "reward_impact": r_impact,
            "reward_pose": r_pose,
        }

    def step(self, action: np.ndarray) -> StepResult[np.ndarray]:
        act = np.asarray(action, dtype=np.float64).reshape(8)
        if self.clip_actions:
            act = np.clip(act, -1.0, 1.0)

        # Arm: delta joint angles. Gripper: [-1, 1] -> [0 (closed), 255 (open)].
        target_ctrl = np.clip(
            self.data.ctrl[:7] + act[:7] * self.action_scale, self._arm_low, self._arm_high
        )
        self.data.ctrl[:7] = target_ctrl
        self.data.ctrl[7] = float((act[7] + 1.0) * 0.5 * 255.0)

        for _ in range(self.frame_skip):
            self._mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        ee = self._ee_pos()
        cube_pos = self._cube_pos()
        cube_vel = self._cube_vel()
        dist = float(np.linalg.norm(cube_pos - ee))
        cube_lift = max(0.0, float(cube_pos[2] - _CUBE_HALF_SIZE))
        cube_speed = float(np.linalg.norm(cube_vel))
        is_success = bool(cube_lift >= self.target_lift_height)

        raw_reward, terms = self._compute_reward(act, dist, cube_lift, cube_speed)
        terminated = bool(self.terminate_on_success and is_success)
        truncated = bool(self._step_count >= self.max_episode_steps and not terminated)

        if self.reward_rms is not None and not self._eval_mode:
            reward = self.reward_rms.normalize(raw_reward, done=(terminated or truncated))
        else:
            reward = raw_reward

        if self.render_mode == "human":
            self.render()
            time.sleep(self.model.opt.timestep * self.frame_skip)

        info: dict[str, Any] = {
            "raw_reward": raw_reward,
            "distance": dist,
            "cube_lift": cube_lift,
            "cube_speed": cube_speed,
            "finger_width": self._finger_width(),
            "is_success": is_success,
            **terms,
        }
        return StepResult(
            obs=self._process_obs(self._raw_obs()),
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = self._mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data)
            return np.asarray(self._renderer.render(), dtype=np.uint8)
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer

                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
                self._viewer.cam.azimuth = 135
                self._viewer.cam.elevation = -24
                self._viewer.cam.distance = 1.4
                self._viewer.cam.lookat[:] = [0.42, 0.0, 0.15]
            self._viewer.sync()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
