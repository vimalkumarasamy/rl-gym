"""Integration smoke tests for optional MuJoCo and Apple Silicon MPS backends."""

from __future__ import annotations

import numpy as np
import pytest

from rl_gym.core.device import resolve_device
from rl_gym.envs.mujoco import MuJoCoEnvAdapter


@pytest.mark.mujoco
def test_mujoco_inverted_pendulum_smoke() -> None:
    pytest.importorskip("mujoco")
    env = MuJoCoEnvAdapter(env_id="InvertedPendulum-v5")
    try:
        obs, info = env.reset(seed=42)
        assert isinstance(obs, np.ndarray)
        assert obs.dtype == np.float32
        assert isinstance(info, dict)

        for _ in range(20):
            action = env.action_space.sample()
            res = env.step(action)
            assert res.obs.shape == obs.shape
            assert isinstance(res.reward, float)
            assert isinstance(res.terminated, bool)
            assert isinstance(res.truncated, bool)
            if res.done:
                obs, _ = env.reset(seed=42)
    finally:
        env.close()


@pytest.mark.mps
def test_torch_mps_backend_if_available() -> None:
    torch = pytest.importorskip("torch")
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("MPS backend not available on this host")
    assert resolve_device("mps") == "mps"
    x = torch.ones((2, 2), device="mps", dtype=torch.float32)
    y = x @ x
    assert torch.allclose(y.cpu(), torch.full((2, 2), 2.0))
