"""Integration tests for the Franka Emika Panda reaching environment."""

from __future__ import annotations

import numpy as np
import pytest

from rl_gym.core.protocols import EnvAdapter
from rl_gym.envs.mujoco import PandaReachEnvAdapter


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
