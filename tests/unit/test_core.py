"""Unit tests for core config, registry, device, seeding, and checkpointing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from rl_gym.core import (
    load_checkpoint,
    load_config,
    resolve_device,
    save_checkpoint,
    seed_everything,
)
from rl_gym.core.registry import Registry
from rl_gym.policies import QTableAgent


def test_config_load_and_overrides(tmp_path: Path) -> None:
    cfg_file = tmp_path / "exp.yaml"
    cfg_file.write_text(
        """
run_name: test_run
seed: 7
device: cpu
env:
  name: bandit
  params:
    k: 5
agent:
  name: q_table
  params:
    epsilon: 0.2
algorithm:
  name: bandit_epsilon_greedy
  params:
    alpha: null
""",
        encoding="utf-8",
    )
    cfg = load_config(
        cfg_file,
        overrides=["algorithm.params.alpha=0.1", "agent.params.epsilon=0.05", "seed=99"],
    )
    assert cfg.run_name == "test_run"
    assert cfg.seed == 99
    assert cfg.algorithm.params["alpha"] == 0.1
    assert cfg.agent.params["epsilon"] == 0.05


def test_config_rejects_unknown_fields(tmp_path: Path) -> None:
    cfg_file = tmp_path / "bad.yaml"
    cfg_file.write_text(
        """
unknown_key: 123
env: {name: bandit}
agent: {name: q_table}
algorithm: {name: q_learning}
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_config(cfg_file)


def test_registry_register_build_and_errors() -> None:
    reg: Registry[int] = Registry("test")

    @reg.register("double")
    def double(x: int) -> int:
        return x * 2

    assert reg.build("double", 21) == 42
    assert reg.names() == ["double"]
    with pytest.raises(KeyError):
        reg.get("missing")


def test_device_and_seed() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in {"cpu", "mps", "cuda"}
    rng1 = seed_everything(123)
    v1 = rng1.random()
    rng2 = seed_everything(123)
    v2 = rng2.random()
    assert v1 == v2


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    agent = QTableAgent(num_states=4, num_actions=3, epsilon=0.25, seed=0)
    agent.q_table[1, 2] = 7.5
    agent.action_counts[1, 2] = 9
    agent.total_steps = 42

    ckpt = save_checkpoint(agent, tmp_path / "agent.pkl", metadata={"note": "roundtrip"})
    restored = QTableAgent(num_states=4, num_actions=3, epsilon=0.9, seed=1)
    meta = load_checkpoint(restored, ckpt)

    assert meta == {"note": "roundtrip"}
    assert np.allclose(restored.q_table, agent.q_table)
    assert np.array_equal(restored.action_counts, agent.action_counts)
    assert restored.total_steps == 42
    assert restored.epsilon == 0.25
