"""Feature extractors for linear function approximation (tile coding & raw features)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class IdentityFeatures:
    """Pass-through normalized continuous state vector."""

    def __init__(
        self,
        obs_dim: int,
        low: Sequence[float] | None = None,
        high: Sequence[float] | None = None,
        add_bias: bool = True,
    ) -> None:
        self.obs_dim = obs_dim
        self.add_bias = add_bias
        self.low = np.asarray(low, dtype=np.float64) if low is not None else None
        self.high = np.asarray(high, dtype=np.float64) if high is not None else None
        self.feature_dim = obs_dim + (1 if add_bias else 0)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64).reshape(-1)
        if self.low is not None and self.high is not None:
            span = np.where((self.high - self.low) > 1e-8, self.high - self.low, 1.0)
            x = (x - self.low) / span
        return np.append(x, 1.0) if self.add_bias else x


class TileCoder:
    """Sutton & Barto style dense/sparse tile coder for continuous low-D state spaces.

    Maps a continuous state ``x`` into ``num_tilings`` active binary indices within
    a feature vector of dimension ``num_tilings * prod(bins_per_dim)``.
    """

    def __init__(
        self,
        low: Sequence[float],
        high: Sequence[float],
        bins_per_dim: int | Sequence[int] = 8,
        num_tilings: int = 8,
    ) -> None:
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
        if self.low.shape != self.high.shape:
            raise ValueError("low and high bounds must have the same shape.")
        self.obs_dim = len(self.low)
        self.num_tilings = int(num_tilings)

        if isinstance(bins_per_dim, int):
            self.bins = np.full(self.obs_dim, int(bins_per_dim), dtype=np.int64)
        else:
            self.bins = np.asarray(bins_per_dim, dtype=np.int64)

        self.tiles_per_tiling = int(np.prod(self.bins))
        self.feature_dim = self.num_tilings * self.tiles_per_tiling
        self.span = np.where((self.high - self.low) > 1e-8, self.high - self.low, 1.0)
        self._strides = np.cumprod(np.append(1, self.bins[:-1]))
        # Asymmetric displacement offsets across tilings (breaks grid alignment).
        self._offsets = np.array(
            [(t / self.num_tilings) * (1.0 / self.bins) for t in range(self.num_tilings)],
            dtype=np.float64,
        )

    def active_indices(self, obs: np.ndarray) -> np.ndarray:
        """Return the ``num_tilings`` active feature indices for ``obs``."""
        norm = np.clip((np.asarray(obs, dtype=np.float64).reshape(-1) - self.low) / self.span, 0, 1)
        indices = np.empty(self.num_tilings, dtype=np.int64)
        for t in range(self.num_tilings):
            shifted = (norm + self._offsets[t]) * (self.bins - 1)
            coords = np.clip(np.floor(shifted).astype(np.int64), 0, self.bins - 1)
            local = int(np.dot(coords, self._strides))
            indices[t] = t * self.tiles_per_tiling + local
        return indices

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """Return dense binary feature vector (for small feature spaces)."""
        phi = np.zeros(self.feature_dim, dtype=np.float64)
        phi[self.active_indices(obs)] = 1.0
        return phi
