"""Unit & contract tests for RunningMeanStd and PPO-Clip."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rl_gym.algorithms import PPO
from rl_gym.core.normalizer import RunningMeanStd
from rl_gym.core.protocols import Algorithm
from rl_gym.core.types import Transition
from rl_gym.envs import GymBoxAdapter


def test_running_mean_std_tracks_moments_and_clips() -> None:
    rms = RunningMeanStd(shape=(2,), epsilon=1e-6)
    rng = np.random.default_rng(0)
    data = rng.normal(loc=[5.0, -3.0], scale=[2.0, 0.5], size=(500, 2))
    for row in data:
        rms.update(row)
    assert np.allclose(rms.mean, [5.0, -3.0], atol=0.25)
    assert np.allclose(np.sqrt(rms.var), [2.0, 0.5], atol=0.25)
    clipped = rms.normalize(np.array([1000.0, -1000.0]), clip=5.0)
    assert clipped.dtype == np.float32
    assert np.allclose(clipped, [5.0, -5.0])

    state = rms.state_dict()
    rms2 = RunningMeanStd(shape=(2,))
    rms2.load_state_dict(state)
    assert np.allclose(rms2.mean, rms.mean)
    assert np.allclose(rms2.var, rms.var)


@pytest.mark.parametrize("env_id", ["CartPole-v1", "Pendulum-v1"])
def test_ppo_update_discrete_and_continuous(env_id: str) -> None:
    torch = pytest.importorskip("torch")
    from rl_gym.policies.mlp import MLPActorCriticAgent

    env = GymBoxAdapter(env_id)
    try:
        agent = MLPActorCriticAgent(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            is_discrete=env.is_discrete_action,
            hidden_dims=(32,),
            seed=7,
        )
        algo = PPO(
            agent=agent,
            gamma=0.99,
            gae_lambda=0.95,
            clip_eps=0.2,
            n_epochs=3,
            minibatch_size=16,
            lr_actor=1e-3,
            lr_critic=1e-3,
            seed=7,
        )
        assert isinstance(algo, Algorithm)

        obs, _ = env.reset(seed=0)
        batch: list[Transition] = []
        for _ in range(48):
            out = agent.act(obs)
            res = env.step(out.action)
            batch.append(
                Transition(
                    obs=obs,
                    action=out.action,
                    reward=res.reward,
                    next_obs=res.obs,
                    terminated=res.terminated,
                    truncated=res.truncated,
                    log_prob=out.log_prob,
                    value=out.value,
                )
            )
            obs = env.reset()[0] if res.done else res.obs

        w_before = next(agent.policy_net.parameters()).detach().clone()
        metrics = algo.update(batch)
        w_after = next(agent.policy_net.parameters()).detach().clone()

        assert not torch.allclose(w_before, w_after)
        for key in (
            "policy_loss",
            "value_loss",
            "entropy",
            "approx_kl",
            "clip_fraction",
            "explained_variance",
            "epochs_run",
        ):
            assert key in metrics
            assert math.isfinite(metrics[key])
        assert metrics["approx_kl"] >= -1e-6
        assert 0.0 <= metrics["clip_fraction"] <= 1.0
    finally:
        env.close()


def test_checkpoint_round_trips_obs_rms(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from types import SimpleNamespace

    from rl_gym.core.checkpoint import load_checkpoint, save_checkpoint

    class _DummyAgent:
        def __init__(self) -> None:
            self.w = np.array([1.0, 2.0], dtype=np.float32)

        def act(self, obs, *, deterministic: bool = False, **kwargs):  # type: ignore[no-untyped-def]
            raise NotImplementedError

        def state_dict(self) -> dict[str, object]:
            return {"w": self.w.copy()}

        def load_state_dict(self, state: dict[str, object]) -> None:
            self.w = np.asarray(state["w"], dtype=np.float32)

        def to(self, device: str) -> _DummyAgent:
            return self

    rms = RunningMeanStd(shape=(3,))
    rms.update(np.array([[10.0, -5.0, 2.0], [12.0, -3.0, 4.0]]))
    env_save = SimpleNamespace(obs_rms=rms)
    ckpt_path = tmp_path / "ckpt.pkl"

    save_checkpoint(_DummyAgent(), ckpt_path, env=env_save, metadata={"step": 10})

    rms_loaded = RunningMeanStd(shape=(3,))
    env_load = SimpleNamespace(obs_rms=rms_loaded)
    agent_loaded = _DummyAgent()
    agent_loaded.w = np.zeros(2, dtype=np.float32)
    meta = load_checkpoint(agent_loaded, ckpt_path, env=env_load)

    assert meta["has_obs_rms"] is True
    assert np.allclose(agent_loaded.w, [1.0, 2.0])
    assert np.allclose(rms_loaded.mean, rms.mean)
    assert np.allclose(rms_loaded.var, rms.var)
    assert rms_loaded.count == pytest.approx(rms.count)
