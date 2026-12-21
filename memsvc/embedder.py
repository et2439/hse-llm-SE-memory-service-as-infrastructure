"""Shared sentence embedder (multilingual-e5-small, CPU) with the e5 query/passage prefixes.

Loaded once per process and shared by B1 and B2 so both use the same retrieval model.
Tool contract: embed(text, memory_action) -> list[float]; on failure raises ServiceError("unavailable").
"""
from __future__ import annotations

import threading
from functools import lru_cache

from .errors import ServiceError
from .faults import NO_FAULTS, FaultInjector


@lru_cache(maxsize=2)
def _load(model_name: str, device: str):
    """Local cache first: an online revision check to huggingface.co once hung a run at start-up (a TLS handshake
    with no timeout). The network is used only when the model is not cached yet."""
    from sentence_transformers import SentenceTransformer
    try:
        return SentenceTransformer(model_name, device=device, local_files_only=True)
    except Exception:  # noqa: BLE001 - not cached: download once
        return SentenceTransformer(model_name, device=device)


class Embedder:
    _lock = threading.Lock()

    def __init__(self, cfg: dict, faults: FaultInjector = NO_FAULTS):
        self.cfg = cfg
        self.model = _load(cfg["model"], cfg.get("device", "cpu"))
        self.dims = self.model.get_sentence_embedding_dimension()
        self.faults = faults

    def _prefix(self, memory_action: str | None) -> str:
        return self.cfg["query_prefix"] if memory_action == "search" else self.cfg["passage_prefix"]

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        return self.embed_batch([text], memory_action)[0]

    def embed_batch(self, texts: list[str], memory_action: str | None = "add") -> list[list[float]]:
        self.faults.check("embedder", memory_action or "add")
        prefix = self._prefix(memory_action)
        try:
            with self._lock:
                vectors = self.model.encode([prefix + t for t in texts], normalize_embeddings=True,
                                            convert_to_numpy=True)
        except Exception as exc:  # noqa: BLE001
            raise ServiceError("unavailable", f"embedder failed: {type(exc).__name__}", component="embedder")
        return vectors.tolist()

    def with_faults(self, faults: FaultInjector) -> "Embedder":
        clone = object.__new__(Embedder)
        clone.cfg, clone.model, clone.dims, clone.faults = self.cfg, self.model, self.dims, faults
        return clone
