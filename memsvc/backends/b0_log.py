"""B0 — 'authorized-whole-event-suffix-v1' from eval/protocol.json / docs/kt2.md §5.

Keep the journal; filter to the exact scope; walk from the newest event backwards and take the longest
contiguous suffix of whole events that fits the budget; stop at the first event that does not fit.
Output is chronological by delivery. forget is an ordinary event. No extraction, filtering or cleanup.
"""
from __future__ import annotations

from .base import MemoryBackend, OpResult, RecallResult, pack_lines, render_line, scope_key, truncation_marker


class LogSuffixBackend(MemoryBackend):
    name = "B0"

    def __init__(self, *_, **__):
        self.journal: list[dict] = []

    def _ingest(self, event: dict) -> OpResult:
        self.journal.append(event)
        return OpResult(event["delivery_id"], event["id"], event["op"], "accepted")

    def _recall(self, query: dict) -> RecallResult:
        key = scope_key(query["scope"])
        events = [e for e in self.journal if scope_key(e["scope"]) == key]
        newest_first = list(reversed(events))
        lines = [render_line(e["id"], e["at"], e["channel"], e["text"]) for e in newest_first]
        kept, truncated = pack_lines(lines, query["token_budget"], stop_at_first_misfit=True)
        chosen = [newest_first[i] for i in kept][::-1]
        body = [render_line(e["id"], e["at"], e["channel"], e["text"]) for e in chosen]
        if truncated:
            body.insert(0, truncation_marker(len(events) - len(chosen)))
        return RecallResult("ok", context="\n".join(body), truncated=truncated,
                            items=[{"event_id": e["id"]} for e in chosen],
                            stop_reason="budget" if truncated else "complete")
