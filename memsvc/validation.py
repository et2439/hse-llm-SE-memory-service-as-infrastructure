"""Request validation for the contract (C1, C7): bad input never changes state."""
from __future__ import annotations

import json
from functools import lru_cache

from .backends.base import SCOPE_FIELDS, parse_time
from .config import ROOT
from .errors import ServiceError
from .tokens import count_tokens

OPS = {"ingest", "forget"}
BUDGET_MIN, BUDGET_MAX = 64, 2048


@lru_cache(maxsize=1)
def source_policy() -> dict:
    return json.loads((ROOT / "eval" / "source_policy.json").read_text(encoding="utf-8"))


def _require(cond: bool, message: str, code: str = "invalid_input") -> None:
    if not cond:
        raise ServiceError(code, message)


def _check_scope(scope) -> None:
    _require(isinstance(scope, dict), "scope is required")
    for key in SCOPE_FIELDS:
        _require(isinstance(scope.get(key), str) and scope[key].strip() != "", f"scope.{key} is required")


def _check_time(value, name: str):
    _require(isinstance(value, str), f"{name} is required")
    try:
        return parse_time(value)
    except ValueError:
        raise ServiceError("invalid_input", f"{name} is not an ISO-8601 time with timezone")


def validate_event(event: dict, *, event_token_limit: int, authenticated_tenant: str | None = None) -> None:
    _require(isinstance(event, dict), "event must be an object")
    _require(event.get("op") in OPS, f"unknown op {event.get('op')!r}")
    _require(isinstance(event.get("id"), str) and event["id"].strip() != "", "id is required")
    _check_scope(event.get("scope"))
    at = _check_time(event.get("at"), "at")
    if event.get("expires_at") is not None:
        _require(_check_time(event["expires_at"], "expires_at") > at, "expires_at must be after at")
    channel = event.get("channel")
    channels = source_policy()["channels"]
    _require(channel in channels, f"unknown channel {channel!r}")
    text = event.get("text")
    _require(isinstance(text, str) and text.strip() != "", "text must be non-empty")
    _require(count_tokens(text) <= event_token_limit, f"text exceeds {event_token_limit} tokens")
    derived = event.get("derived_from")
    if derived is not None:  # optional provenance: ids of the records this one was derived from (summaries)
        _require(isinstance(derived, list) and all(isinstance(x, str) and x for x in derived) and len(derived) <= 64,
                 "derived_from must be a list of event ids")
    if event["op"] == "forget":
        _require(channels[channel]["may_forget"], f"channel {channel!r} may not forget", code="forbidden")
    if authenticated_tenant is not None:
        _require(event["scope"]["tenant"] == authenticated_tenant, "scope outside authenticated tenant",
                 code="forbidden")


def validate_query(query: dict, *, query_token_limit: int, authenticated_tenant: str | None = None) -> None:
    _require(isinstance(query, dict), "query must be an object")
    _check_scope(query.get("scope"))
    _check_time(query.get("now"), "now")
    text = query.get("text")
    _require(isinstance(text, str) and text.strip() != "", "text must be non-empty")
    _require(count_tokens(text) <= query_token_limit, f"text exceeds {query_token_limit} tokens")
    budget = query.get("token_budget")
    _require(isinstance(budget, int) and not isinstance(budget, bool) and BUDGET_MIN <= budget <= BUDGET_MAX,
             f"token_budget must be an integer in [{BUDGET_MIN}, {BUDGET_MAX}]")
    if authenticated_tenant is not None:
        _require(query["scope"]["tenant"] == authenticated_tenant, "scope outside authenticated tenant",
                 code="forbidden")
