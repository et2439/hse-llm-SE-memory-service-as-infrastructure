"""Fault injection for scenarios: make a named component fail on chosen calls.

A rule is {"component": "llm|embedder|vector_store|storage|transport", "op": "<name>|*", "calls": [n, ...] | "all",
"error": "unavailable|deadline_exceeded"}. Calls are counted per (component, op) from 1.
"transport"/"response" is checked by the scenario runner after the service has finished an operation: it models
a response lost on the way to the client (the write is already committed).
"""
from __future__ import annotations

import threading
from collections import Counter

from .errors import ServiceError


class FaultInjector:
    def __init__(self, rules: list[dict] | None = None):
        self.rules = list(rules or [])
        self.counts: Counter = Counter()
        self.fired: list[dict] = []
        self._lock = threading.Lock()

    def check(self, component: str, op: str) -> None:
        if not self.rules:
            return
        with self._lock:
            self.counts[(component, op)] += 1
            n = self.counts[(component, op)]
            for rule in self.rules:
                if rule["component"] != component or rule.get("op", "*") not in ("*", op):
                    continue
                calls = rule.get("calls", "all")
                if calls == "all" or n in calls:
                    self.fired.append({"component": component, "op": op, "call": n, "error": rule["error"]})
                    raise ServiceError(rule["error"], f"injected fault in {component}.{op} call {n}",
                                       component=component)

    def clear(self) -> None:
        with self._lock:
            self.rules = []


NO_FAULTS = FaultInjector()
