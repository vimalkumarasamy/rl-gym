"""Cross-platform device resolution and Apple Silicon MPS precision helpers."""

from __future__ import annotations

from typing import Literal

DeviceSpec = Literal["auto", "cpu", "mps", "cuda"]


def resolve_device(requested: DeviceSpec = "auto") -> str:
    """Resolve requested device string without requiring PyTorch to be installed.

    Priority for ``auto``: ``cuda`` -> ``mps`` -> ``cpu``.
    """
    if requested == "cpu":
        return "cpu"

    try:
        import torch
    except ImportError:
        if requested != "auto":
            raise RuntimeError(
                f"Device '{requested}' requires PyTorch. Install with `pip install -e '.[torch]'`."
            ) from None
        return "cpu"

    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS device requested, but torch.backends.mps.is_available() is False.")
    return requested


def default_float_dtype(device: str) -> str:
    """Return safe floating dtype name for the target device.

    MPS does not support float64, so neural tensors on MPS default to float32.
    """
    if device == "mps":
        return "float32"
    if device == "cuda":
        return "float32"
    return "float32"
