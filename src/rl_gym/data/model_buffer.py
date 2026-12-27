"""Tabular transition model buffer for Dyna-Q planning."""

from __future__ import annotations

import numpy as np

from rl_gym.core.registry import BUFFERS
from rl_gym.core.types import Transition


@BUFFERS.register("tabular_model")
class TabularModelBuffer:
    """Stores observed (s, a) -> (r, s', terminated) transitions for uniform Dyna-Q sampling."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)
        self._model: dict[tuple[int, int], tuple[float, int, bool, bool]] = {}
        self._pairs: list[tuple[int, int]] = []

    def add(self, item: Transition[int, int]) -> None:
        key = (int(item.obs), int(item.action))
        if key not in self._model:
            self._pairs.append(key)
        self._model[key] = (
            float(item.reward),
            int(item.next_obs),
            bool(item.terminated),
            bool(item.truncated),
        )

    def sample(self, batch_size: int | None = None) -> list[Transition[int, int]]:
        if not self._pairs:
            return []
        k = 1 if batch_size is None else batch_size
        indices = self._rng.integers(0, len(self._pairs), size=k)
        batch: list[Transition[int, int]] = []
        for idx in indices:
            s, a = self._pairs[int(idx)]
            r, next_s, terminated, truncated = self._model[(s, a)]
            batch.append(
                Transition(
                    obs=s,
                    action=a,
                    reward=r,
                    next_obs=next_s,
                    terminated=terminated,
                    truncated=truncated,
                )
            )
        return batch

    def reset(self) -> None:
        self._model.clear()
        self._pairs.clear()

    def __len__(self) -> int:
        return len(self._pairs)
