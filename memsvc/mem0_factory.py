"""Build a mem0 OSS Memory wired to the local vLLM, the shared embedder and an in-process Qdrant.

Each Memory gets its own Qdrant instance (":memory:" for the harness, a directory for the API),
so stories cannot see each other's state.
"""
from __future__ import annotations

import os
import uuid

from .config import ROOT, llm_api_key
from .embedder import Embedder
from .faults import FaultInjector
from .llm import instrument_openai_client

os.environ.setdefault("MEM0_DIR", str(ROOT / ".cache" / "mem0"))


class _FaultyVectorStore:
    """Proxy that lets scenarios inject vector-store failures without touching mem0 internals."""

    def __init__(self, inner, faults: FaultInjector):
        self._inner, self._faults = inner, faults

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if callable(attr) and name in {"insert", "search", "keyword_search", "delete", "update", "get", "list"}:
            def wrapped(*args, **kwargs):
                self._faults.check("vector_store", name)
                return attr(*args, **kwargs)
            return wrapped
        return attr


def make_mem0(cfg: dict, embedder: Embedder, faults: FaultInjector, *, qdrant_path: str | None = None,
              llm_name: str = "mem0_extract"):
    from mem0 import Memory
    from qdrant_client import QdrantClient

    client = QdrantClient(path=qdrant_path) if qdrant_path else QdrantClient(":memory:")
    llm = cfg["llm"]
    memory = Memory.from_config({
        "vector_store": {"provider": "qdrant", "config": {
            # persistent store keeps one stable collection; in-memory stores get a unique one per story
            "client": client, "collection_name": "memsvc" if qdrant_path else f"mem_{uuid.uuid4().hex[:12]}",
            "embedding_model_dims": embedder.dims}},
        "llm": {"provider": "openai", "config": {
            "model": llm["served_model_name"], "openai_base_url": llm["base_url"], "api_key": llm_api_key(),
            "temperature": llm["temperature"], "max_tokens": 1024}},
        # Placeholder: replaced below by the shared in-process embedder (no model load, no network).
        "embedder": {"provider": "huggingface", "config": {
            "huggingface_base_url": "http://127.0.0.1:9/unused", "embedding_dims": embedder.dims}},
        "history_db_path": ":memory:",
    })
    memory.embedding_model = embedder.with_faults(faults)
    memory.vector_store = _FaultyVectorStore(memory.vector_store, faults)
    instrument_openai_client(memory.llm.client, llm_name, faults, llm)
    return memory
