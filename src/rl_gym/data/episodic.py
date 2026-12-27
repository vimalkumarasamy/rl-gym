"""Episodic rollout buffer for Monte Carlo and n-step bootstrapping."""

from __future__ import annotations

from rl_gym.core.registry import BUFFERS
from rl_gym.core.types import Transition


@BUFFERS.register("episodic")
class EpisodicBuffer:
    """Stores sequential Transition items for a single episode (implements RolloutBuffer)."""

    def __init__(self) -> None:
        self._items: list[Transition[int, int]] = []

    def add(self, item: Transition[int, int]) -> None:
        self._items.append(item)

    def sample(self, batch_size: int | None = None) -> list[Transition[int, int]]:
        if batch_size is None:
            return list(self._items)
        return list(self._items[:batch_size])

    def reset(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)
