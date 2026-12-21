"""OpenTelemetry spans for memory operations (KT4 review: full trace with a result or an error).

Every span ends with an explicit status: OK, or ERROR with the contract code. Attributes carry ids, counts,
hashes and timings only, never event or query text, so traces can leave the private run directory
(design_doc §9). Without a configured TracerProvider the OTel API is a no-op, so the backends pay nothing.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import time

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from .config import ROOT
from .errors import ServiceError

_tracer = trace.get_tracer("memsvc")
_current: contextvars.ContextVar = contextvars.ContextVar("memsvc_tracer", default=None)


@contextlib.contextmanager
def use_tracer(tracer):
    """Route memsvc spans to the caller's tracer (one provider per story in the harness, per app in the API)."""
    token = _current.set(tracer)
    try:
        yield
    finally:
        _current.reset(token)

PROMPTS = ROOT / "memsvc" / "prompts"


def prompt_sha(name: str) -> str:
    return hashlib.sha256((PROMPTS / f"{name}.txt").read_bytes()).hexdigest()[:16]


def scope_hash(key: str) -> str:
    """Pseudonymous scope label for traces: the scope key itself names a tenant and a person."""
    return hashlib.sha256(key.encode()).hexdigest()[:16]


@contextlib.contextmanager
def span(name: str, **attrs):
    with (_current.get() or _tracer).start_as_current_span(name, record_exception=False, set_status_on_exception=False) as sp:
        if attrs:
            sp.set_attributes({k: v for k, v in attrs.items() if v is not None})
        try:
            yield sp
        except ServiceError as exc:
            sp.set_attributes({"error.code": exc.code, "error.component": exc.component or ""})
            sp.set_status(Status(StatusCode.ERROR, exc.code))
            raise
        except Exception as exc:
            sp.set_attribute("error.type", type(exc).__name__)
            sp.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            raise
        else:
            if sp.is_recording() and getattr(sp, "status", None) is not None \
                    and sp.status.status_code == StatusCode.UNSET:
                sp.set_status(Status(StatusCode.OK))


def set_result(sp, status: str) -> None:
    """Contract statuses that are not errors (accepted, duplicate, needs_clarification, ok) end as OK."""
    sp.set_attribute("result.status", status)
    errorish = status in {"invalid_input", "forbidden", "id_conflict", "unavailable", "deadline_exceeded",
                          "version_conflict", "invalid"}
    sp.set_status(Status(StatusCode.ERROR, status) if errorish else Status(StatusCode.OK))


@contextlib.contextmanager
def timed_lock(lock, sp=None, name: str = "lock.wait_ms"):
    """Acquire a lock and record how long the caller waited (KT4: recall P95 under load)."""
    t0 = time.perf_counter()
    with lock:
        waited = (time.perf_counter() - t0) * 1000
        if sp is not None:
            sp.set_attribute(name, round(waited, 3))
        yield waited
