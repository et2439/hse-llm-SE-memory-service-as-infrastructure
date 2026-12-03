"""Factory: the single way the harness and the API construct a compared system."""
from __future__ import annotations

from ..embedder import Embedder
from ..faults import NO_FAULTS, FaultInjector
from .base import MemoryBackend

SYSTEMS = ("B0", "B1", "B2")


def make_backend(system: str, cfg: dict, embedder: Embedder | None, faults: FaultInjector = NO_FAULTS,
                 **kwargs) -> MemoryBackend:
    if system == "B0":
        from .b0_log import LogSuffixBackend
        return LogSuffixBackend()
    if system == "B1":
        from .b1_mem0 import Mem0Backend
        return Mem0Backend(cfg, embedder, faults)
    if system == "B2":
        from .b2_policy import PolicyBackend
        return PolicyBackend(cfg, embedder, faults, **kwargs)
    raise ValueError(f"unknown system {system!r}; expected one of {SYSTEMS}")
