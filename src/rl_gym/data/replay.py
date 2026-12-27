"""Circular off-policy replay buffer for DQN and continuous Deep RL."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from rl_gym.core.registry import BUFFERS
from rl_gym.core.types import Transition


@BUFFERS.register("replay")
class ReplayBuffer:
    """Fixed-capacity circular buffer returning uniform random transition minibatches."""

    def __init__(self, capacity: int = 50_000, seed: int | None = None) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}.")
        self.capacity = int(capacity)
        self._storage: deque[Transition[Any, Any]] = deque(maxlen=self.capacity)
        self._rng = np.random.default_rng(seed)

    def add(self, item: Transition[Any, Any]) -> None:
        self._storage.append(item)

    def sample(self, batch_size: int | None = None) -> list[Transition[Any, Any]]:
        if not self._storage:
            return []
        k = len(self._storage) if batch_size is None else min(int(batch_size), len(self._storage))
        indices = self._rng.choice(len(self._storage), size=k, replace=False)
        return [self._storage[int(i)] for i in indices]

    def reset(self) -> None:
        self._storage.clear()

    def __len__(self) -> int:
        return len(self._storage)
