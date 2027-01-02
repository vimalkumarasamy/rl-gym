"""Integration tests for the Franka Emika Panda reaching environment."""

from __future__ import annotations

import numpy as np
import pytest

from rl_gym.core.protocols import EnvAdapter
from rl_gym.envs.mujoco import PandaPickLiftEnvAdapter, PandaReachEnvAdapter


@pytest.mark.mujoco
def test_panda_reach_contract_and_reward_terms() -> None:
    pytest.importorskip("mujoco")
    env = PandaReachEnvAdapter(max_episode_steps=10, normalize_obs=True)
    try:
        assert isinstance(env, EnvAdapter)
        assert env.obs_dim == 23
        assert env.action_dim == 7
        assert env.is_discrete_action is False
        assert env.num_actions == 0

        obs, info = env.reset(seed=7)
        assert obs.shape == (23,)
        assert obs.dtype == np.float32
        assert "distance" in info

        # Out-of-bounds action is safely clipped to physical joint limits.
        res = env.step(np.full(7, 99.0, dtype=np.float32))
        assert res.obs.shape == (23,)
        assert np.all(env.data.ctrl[:7] >= env._arm_low)
        assert np.all(env.data.ctrl[:7] <= env._arm_high)
        for key in (
            "raw_reward",
            "reward_dist",
            "reward_precision",
            "reward_ctrl",
            "reward_success",
            "distance",
            "is_success",
        ):
            assert key in res.info

        # Time-limit cutoff sets truncated=True (not terminated=True).
        for _ in range(9):
            res = env.step(np.zeros(7, dtype=np.float32))
        assert res.truncated is True
        assert res.terminated is False
    finally:
        env.close()


@pytest.mark.mujoco
@pytest.mark.parametrize("mode", ["v1_sparse", "v2_reach", "v3_lift", "v4_full", "v5_clean"])
def test_panda_pick_lift_reward_modes(mode: str) -> None:
    pytest.importorskip("mujoco")
    env = PandaPickLiftEnvAdapter(
        reward_mode=mode,  # type: ignore[arg-type]
        max_episode_steps=5,
        normalize_obs=True,
    )
    try:
        assert isinstance(env, EnvAdapter)
        assert env.obs_dim == 28
        assert env.action_dim == 8
        obs, info = env.reset(seed=0)
        assert obs.shape == (28,)
        assert "cube_lift" in info
        res = env.step(np.zeros(8, dtype=np.float32))
        assert res.obs.shape == (28,)
        assert "reward_sparse" in res.info
        assert "reward_lift" in res.info
        assert "reward_grasp" in res.info
        assert "reward_pose" in res.info
        if mode == "v1_sparse":
            assert res.info["reward_reach"] == 0.0
            assert res.info["reward_lift"] == 0.0
        else:
            assert res.info["reward_reach"] < 0.0
        if mode == "v5_clean":
            assert res.info["reward_grasp"] == 0.0
            assert res.info["reward_pose"] <= 0.0
    finally:
        env.close()
