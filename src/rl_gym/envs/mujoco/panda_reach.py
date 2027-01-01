"""Franka Emika Panda 7-DoF reaching environment (MuJoCo Menagerie MJCF).

Explicitly demonstrates the 3 hard skills of real-world robotics RL:
  1. Action & observation scaling (delta joint position control + obs normalization).
  2. Modular reward design (distance + precision shaping + action smoothness + success bonus).
  3. Proper termination semantics (optional true terminal on success vs. time-limit truncation).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from rl_gym.core.normalizer import RewardNormalizer, RunningMeanStd
from rl_gym.core.registry import ENVS
from rl_gym.core.types import StepResult

_DEFAULT_SCENE = (
    Path(__file__).resolve().parent / "assets" / "franka_emika_panda" / "reach_scene.xml"
)
_TCP_LOCAL_OFFSET = np.array([0.0, 0.0, 0.1034], dtype=np.float64)


@ENVS.register("panda_reach")
class PandaReachEnvAdapter:
    """7-DoF Franka Emika Panda end-effector reaching environment.

    Observation (23 floats):
        [joint_pos (7), joint_vel (7), ee_pos (3), goal_pos (3), goal_pos - ee_pos (3)]
    Action (7 floats in [-1, 1]):
        Scaled delta joint-position targets applied at 25 Hz (frame_skip=20, dt=0.002s).
    """

    num_envs: int = 1

    def __init__(
        self,
        xml_path: str | Path | None = None,
        render_mode: str | None = None,
        frame_skip: int = 20,
        max_episode_steps: int = 100,
        action_scale: float = 0.06,
        success_threshold: float = 0.04,
        dist_weight: float = 1.0,
        precision_weight: float = 0.5,
        action_penalty: float = 0.02,
        success_bonus: float = 2.0,
        terminate_on_success: bool = False,
        clip_actions: bool = True,
        normalize_obs: bool = True,
        obs_clip: float = 10.0,
        normalize_reward: bool = False,
        reward_gamma: float = 0.99,
        reward_clip: float = 10.0,
        goal_low: tuple[float, float, float] = (0.30, -0.25, 0.25),
        goal_high: tuple[float, float, float] = (0.62, 0.25, 0.60),
    ) -> None:
        import mujoco

        self._mujoco = mujoco
        scene = Path(xml_path) if xml_path is not None else _DEFAULT_SCENE
        if not scene.exists():
            raise FileNotFoundError(f"Panda MJCF scene not found at: {scene}")

        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.frame_skip = int(frame_skip)
        self.max_episode_steps = int(max_episode_steps)
        self.action_scale = float(action_scale)
        self.success_threshold = float(success_threshold)
        self.dist_weight = float(dist_weight)
        self.precision_weight = float(precision_weight)
        self.action_penalty = float(action_penalty)
        self.success_bonus = float(success_bonus)
        self.terminate_on_success = bool(terminate_on_success)
        self.clip_actions = bool(clip_actions)
        self.normalize_obs = bool(normalize_obs)
        self.obs_clip = float(obs_clip)
        self.normalize_reward = bool(normalize_reward)
        self.goal_low = np.asarray(goal_low, dtype=np.float64)
        self.goal_high = np.asarray(goal_high, dtype=np.float64)

        self._hand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self._target_mocap_id = int(
            self.model.body_mocapid[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")
            ]
        )
        self._home_qpos = np.asarray(self.model.key_qpos[0], dtype=np.float64).copy()
        self._arm_low = self.model.actuator_ctrlrange[:7, 0].copy()
        self._arm_high = self.model.actuator_ctrlrange[:7, 1].copy()

        self.obs_dim = 23
        self.action_dim = 7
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
        self._goal = np.array([0.5, 0.0, 0.4], dtype=np.float64)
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

    def _raw_obs(self) -> np.ndarray:
        ee = self._ee_pos()
        return np.concatenate(
            [
                self.data.qpos[:7],
                self.data.qvel[:7],
                ee,
                self._goal,
                self._goal - ee,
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
        self.data.qpos[:] = self._home_qpos
        # Small random initial pose jitter improves generalization across starting configurations.
        jitter = self._rng.uniform(-0.08, 0.08, size=7)
        self.data.qpos[:7] = np.clip(self.data.qpos[:7] + jitter, self._arm_low, self._arm_high)
        self.data.ctrl[:7] = self.data.qpos[:7].copy()
        self.data.ctrl[7] = 255.0  # keep gripper open

        self._goal = self._rng.uniform(self.goal_low, self.goal_high)
        self.data.mocap_pos[self._target_mocap_id] = self._goal
        self._mujoco.mj_forward(self.model, self.data)
        self._step_count = 0

        if self.render_mode == "human":
            self.render()

        dist = float(np.linalg.norm(self._goal - self._ee_pos()))
        return self._process_obs(self._raw_obs()), {"distance": dist, "is_success": False}

    def step(self, action: np.ndarray) -> StepResult[np.ndarray]:
        # 1. Action scaling: delta joint-angle target clamped inside physical actuator limits.
        act = np.asarray(action, dtype=np.float64).reshape(7)
        if self.clip_actions:
            act = np.clip(act, -1.0, 1.0)
        target_ctrl = np.clip(
            self.data.ctrl[:7] + act * self.action_scale, self._arm_low, self._arm_high
        )
        self.data.ctrl[:7] = target_ctrl
        self.data.ctrl[7] = 255.0

        for _ in range(self.frame_skip):
            self._mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        # 2. Reward design (each term exposed in info for debugging & ablations).
        ee = self._ee_pos()
        dist = float(np.linalg.norm(self._goal - ee))
        is_success = bool(dist < self.success_threshold)

        r_dist = -self.dist_weight * dist
        r_precision = self.precision_weight * float(np.exp(-10.0 * dist))
        r_ctrl = -self.action_penalty * float(np.sum(np.square(act)))
        r_success = self.success_bonus if is_success else 0.0
        raw_reward = r_dist + r_precision + r_ctrl + r_success

        # 3. Termination semantics: true terminal only on task success (if enabled);
        #    time-limit cutoff sets truncated=True so PPO keeps bootstrapping V(s').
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
            "reward_dist": r_dist,
            "reward_precision": r_precision,
            "reward_ctrl": r_ctrl,
            "reward_success": r_success,
            "distance": dist,
            "is_success": is_success,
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
                self._viewer.cam.elevation = -22
                self._viewer.cam.distance = 1.6
                self._viewer.cam.lookat[:] = [0.35, 0.0, 0.35]
            self._viewer.sync()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
