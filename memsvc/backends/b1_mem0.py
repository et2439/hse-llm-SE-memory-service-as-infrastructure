"""B1 — plain mem0 OSS: its documented add/search with a minimal adapter (docs/kt2.md §5).

The adapter maps scope -> mem0 user_id and passes the same text for forget (mem0 has no semantic
forget). None of our policies are added. Source ids come from the metadata of the add() call
that produced each memory.
"""
from __future__ import annotations

from ..embedder import Embedder
from ..errors import ServiceError
from ..faults import NO_FAULTS, FaultInjector
from ..mem0_factory import make_mem0
from .base import MemoryBackend, OpResult, RecallResult, pack_lines, render_line, scope_key, truncation_marker


class Mem0Backend(MemoryBackend):
    name = "B1"

    def __init__(self, cfg: dict, embedder: Embedder, faults: FaultInjector = NO_FAULTS):
        self.mem = make_mem0(cfg, embedder, faults)

    def _ingest(self, event: dict) -> OpResult:
        try:
            out = self.mem.add(event["text"], user_id=scope_key(event["scope"]),
                               metadata={"event_id": event["id"], "at": event["at"], "channel": event["channel"]})
        except ServiceError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ServiceError("unavailable", f"mem0.add failed: {type(exc).__name__}", component="mem0")
        return OpResult(event["delivery_id"], event["id"], event["op"], "accepted",
                        detail={"mem0_events": [r.get("event") for r in out.get("results", [])]})

    def _recall(self, query: dict) -> RecallResult:
        try:
            hits = self.mem.search(query["text"], filters={"user_id": scope_key(query["scope"])},
                                   top_k=50).get("results", [])
        except ServiceError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ServiceError("unavailable", f"mem0.search failed: {type(exc).__name__}", component="mem0")
        lines, items = [], []
        for h in hits:
            md = h.get("metadata") or {}
            lines.append(render_line(md.get("event_id", "?"), md.get("at", "1970-01-01T00:00:00Z"),
                                     md.get("channel", "?"), h.get("memory", "")))
            items.append({"event_id": md.get("event_id"), "score": h.get("score"), "memory": h.get("memory")})
        kept, truncated = pack_lines(lines, query["token_budget"], stop_at_first_misfit=False)
        body = [lines[i] for i in kept]
        if truncated:
            body.append(truncation_marker(len(lines) - len(kept)))
        return RecallResult("ok", context="\n".join(body), truncated=truncated,
                            items=[items[i] for i in kept], stop_reason="budget" if truncated else "complete")
