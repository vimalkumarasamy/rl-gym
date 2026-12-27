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
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save an Agent state dict alongside optional JSON metadata."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": agent.state_dict(),
        "metadata": metadata or {},
    }
    with ckpt_path.open("wb") as f:
        pickle.dump(payload, f)
    if metadata:
        meta_path = ckpt_path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return ckpt_path


def load_checkpoint(agent: Agent[Any, Any], path: str | Path) -> dict[str, Any]:
    """Load saved state dict back into an Agent and return its metadata."""
    ckpt_path = Path(path)
    with ckpt_path.open("rb") as f:
        payload = pickle.load(f)
    agent.load_state_dict(payload["state_dict"])
    return dict(payload.get("metadata", {}))
