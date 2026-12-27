"""Lightweight name-based component registry for config-driven experiments."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Simple registry mapping string keys to builder callables/classes."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, Callable[..., T]] = {}

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        def decorator(obj: Callable[..., T]) -> Callable[..., T]:
            if name in self._items and self._items[name] is not obj:
                raise ValueError(f"{self.kind} registry already contains '{name}'.")
            self._items[name] = obj
            return obj

        return decorator

    def get(self, name: str) -> Callable[..., T]:
        if name not in self._items:
            available = ", ".join(sorted(self._items)) or "<empty>"
            raise KeyError(
                f"Unknown {self.kind} '{name}'. Available: {available}."
            )
        return self._items[name]

    def build(self, name: str, *args: Any, **kwargs: Any) -> T:
        return self.get(name)(*args, **kwargs)

    def names(self) -> list[str]:
        return sorted(self._items)


ENVS: Registry[Any] = Registry("env")
AGENTS: Registry[Any] = Registry("agent")
ALGORITHMS: Registry[Any] = Registry("algorithm")
BUFFERS: Registry[Any] = Registry("buffer")
RUNNERS: Registry[Any] = Registry("runner")
