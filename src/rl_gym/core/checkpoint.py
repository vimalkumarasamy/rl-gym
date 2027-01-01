"""Unified checkpoint save/load utilities for tabular (NumPy/pickle) and neural states."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

from rl_gym.core.protocols import Agent


def save_checkpoint(
    agent: Agent[Any, Any],
    path: str | Path,
    *,
    env: Any | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save an Agent state dict (and optional env obs_rms) alongside JSON metadata."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    obs_rms = getattr(env, "obs_rms", None) if env is not None else None
    meta = dict(metadata) if metadata else {}
    payload: dict[str, Any] = {
        "state_dict": agent.state_dict(),
        "metadata": meta,
    }
    if obs_rms is not None and hasattr(obs_rms, "state_dict"):
        payload["obs_rms"] = obs_rms.state_dict()
        meta.setdefault("has_obs_rms", True)
    with ckpt_path.open("wb") as f:
        pickle.dump(payload, f)
    if meta:
        meta_path = ckpt_path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ckpt_path


def load_checkpoint(
    agent: Agent[Any, Any],
    path: str | Path,
    *,
    env: Any | None = None,
) -> dict[str, Any]:
    """Load saved state dict back into an Agent (and obs_rms into env if present)."""
    ckpt_path = Path(path)
    with ckpt_path.open("rb") as f:
        payload = pickle.load(f)
    agent.load_state_dict(payload["state_dict"])
    obs_rms_state = payload.get("obs_rms")
    obs_rms = getattr(env, "obs_rms", None) if env is not None else None
    if obs_rms_state is not None and obs_rms is not None and hasattr(obs_rms, "load_state_dict"):
        obs_rms.load_state_dict(obs_rms_state)
    return dict(payload.get("metadata", {}))
