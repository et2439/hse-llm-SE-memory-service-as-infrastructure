"""One interface for every compared system (B0, B1, B2). The harness and the HTTP API only talk to this."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..errors import ServiceError
from ..llm import metering
from ..tokens import count_tokens

SCOPE_FIELDS = ("tenant", "subject", "namespace")


def scope_key(scope: dict) -> str:
    return "|".join(str(scope[k]) for k in SCOPE_FIELDS)


def parse_time(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("timezone required")
    return dt.astimezone(timezone.utc)


def fmt_time(value: str) -> str:
    return parse_time(value).strftime("%Y-%m-%d %H:%M UTC")


def render_line(event_id: str, at: str, channel: str, text: str, marks: list[str] | None = None) -> str:
    """Shared serialization: every system shows id, statement time, channel and text."""
    mark = f" | {'; '.join(marks)}" if marks else ""
    return f"[{event_id} | {fmt_time(at)} | {channel}{mark}] {text}"


def truncation_marker(omitted: int) -> str:
    return f"[сокращено: не показано записей — {omitted}]"


def pack_lines(lines: list[str], budget: int, *, stop_at_first_misfit: bool) -> tuple[list[int], bool]:
    """Greedy packing under the token budget, counting the full serialized context incl. the marker.

    Returns (indices of kept lines, truncated?). The truncation marker's cost is reserved up front.
    """
    marker_cost = count_tokens("\n" + truncation_marker(999))
    kept: list[int] = []
    used = 0
    truncated = False
    for i, line in enumerate(lines):
        cost = count_tokens(line + "\n")
        if used + cost + marker_cost <= budget:
            kept.append(i)
            used += cost
        else:
            truncated = True
            if stop_at_first_misfit:
                break
    return kept, truncated


WINDOW_FIELDS = ("context_limit", "reserved_output", "prompt_tokens")


def apply_agent_window(query):
    """Whole-window budget (KT4 review): a client may send `agent_window` = {context_limit, reserved_output,
    prompt_tokens}, all in the serving model's tokens: its window, the room it keeps for the answer and what the
    rest of its prompt already takes. Memory then gets min(token_budget, context_limit - reserved_output -
    prompt_tokens). Too little room left (< 64 tokens) is invalid_input, never a silently empty context."""
    if not isinstance(query, dict) or query.get("agent_window") is None:
        return query
    win = query["agent_window"]
    if not isinstance(win, dict) or not all(isinstance(win.get(k), int) and not isinstance(win.get(k), bool)
                                            and win[k] >= 0 for k in WINDOW_FIELDS):
        raise ServiceError("invalid_input", "agent_window needs integer context_limit, reserved_output, "
                                            "prompt_tokens")
    room = win["context_limit"] - win["reserved_output"] - win["prompt_tokens"]
    if room < 64:
        raise ServiceError("invalid_input", f"agent window leaves {room} tokens for memory (< 64)")
    budget = query.get("token_budget")
    if isinstance(budget, int) and not isinstance(budget, bool):
        query = dict(query, token_budget=min(budget, room))
    return query


@dataclass
class OpResult:
    delivery_id: str
    event_id: str
    op: str
    status: str                      # accepted|duplicate|id_conflict|suppressed|needs_clarification|<error code>
    warnings: list = field(default_factory=list)
    detail: dict = field(default_factory=dict)
    error: dict | None = None
    latency_s: float = 0.0
    usage: dict = field(default_factory=dict)


@dataclass
class RecallResult:
    status: str                      # ok|<error code>
    context: str = ""
    context_tokens: int = 0
    items: list = field(default_factory=list)
    truncated: bool = False
    stop_reason: str = "complete"
    token_budget_effective: int | None = None   # min(token_budget, what the agent window leaves)
    warnings: list = field(default_factory=list)
    error: dict | None = None
    latency_s: float = 0.0
    usage: dict = field(default_factory=dict)


class MemoryBackend(ABC):
    name = "base"

    def submit(self, event: dict) -> OpResult:
        """Deliver one event (ingest or forget). Errors become a status, never an exception."""
        t0 = time.monotonic()
        with metering() as meter:
            try:
                result = self._forget(event) if event.get("op") == "forget" else self._ingest(event)
            except ServiceError as exc:
                result = OpResult(event.get("delivery_id", ""), event.get("id", ""), event.get("op", ""),
                                  exc.code, error=exc.to_dict())
        result.latency_s = round(time.monotonic() - t0, 4)
        result.usage = meter.summary()
        return result

    def recall(self, query: dict) -> RecallResult:
        t0 = time.monotonic()
        with metering() as meter:
            try:
                query = apply_agent_window(query)
                result = self._recall(query)
            except ServiceError as exc:
                result = RecallResult(exc.code, error=exc.to_dict())
        budget = query.get("token_budget") if isinstance(query, dict) else None
        result.token_budget_effective = budget if isinstance(budget, int) else None
        if result.context and isinstance(budget, int):
            # Guard: per-line counts can drift from the joined string's count; trim whole records, never cut text.
            lines = result.context.split("\n")
            while lines and count_tokens("\n".join(lines)) > budget:
                lines.pop()
                result.truncated = True
            result.context = "\n".join(lines)
        result.context_tokens = count_tokens(result.context) if result.context else 0
        result.latency_s = round(time.monotonic() - t0, 4)
        result.usage = meter.summary()
        return result

    @abstractmethod
    def _ingest(self, event: dict) -> OpResult: ...

    def _forget(self, event: dict) -> OpResult:
        return self._ingest(event)

    @abstractmethod
    def _recall(self, query: dict) -> RecallResult: ...

    def close(self) -> None:
        pass
