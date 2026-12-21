"""OpenAI-compatible LLM client for the local vLLM server, with a tool contract:

- signature: chat_json(name, messages, schema, max_tokens, deadline_s) -> dict
- on error: raises ServiceError("unavailable" | "deadline_exceeded"); never returns error text as data
- timeout: min(config timeout, remaining operation deadline)
- call limit: 1 + max_retries attempts per call (retry only transient errors, only within the deadline)

Every call is metered (tokens, latency, retries) into the active Meter (see `metering`).
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import threading
import time
from dataclasses import dataclass, field

import openai

from .config import llm_api_key
from .errors import ServiceError
from .faults import NO_FAULTS, FaultInjector


@dataclass
class Meter:
    llm_calls: int = 0
    llm_errors: int = 0
    llm_retries: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_latency_s: float = 0.0
    calls: list = field(default_factory=list)

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def record(self, name: str, prompt_tokens: int, completion_tokens: int, latency_s: float,
               ok: bool, attempt: int, error: str | None = None) -> None:
        with self._lock:  # parallel sub-calls (forget matching) share one meter
            self._record(name, prompt_tokens, completion_tokens, latency_s, ok, attempt, error)

    def _record(self, name, prompt_tokens, completion_tokens, latency_s, ok, attempt, error) -> None:
        self.llm_calls += 1
        self.llm_errors += 0 if ok else 1
        self.llm_retries += 1 if attempt > 1 else 0
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.llm_latency_s += latency_s
        self.calls.append({"name": name, "prompt_tokens": prompt_tokens,
                           "completion_tokens": completion_tokens, "latency_s": round(latency_s, 4),
                           "ok": ok, "attempt": attempt, "error": error})

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_errors": self.llm_errors, "llm_retries": self.llm_retries,
                "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "llm_latency_s": round(self.llm_latency_s, 4)}


_current_meter: contextvars.ContextVar[Meter | None] = contextvars.ContextVar("meter", default=None)


@contextlib.contextmanager
def metering():
    meter = Meter()
    token = _current_meter.set(meter)
    try:
        yield meter
    finally:
        _current_meter.reset(token)


def _record(*args, **kwargs) -> None:
    meter = _current_meter.get()
    if meter is not None:
        meter.record(*args, **kwargs)


def _classify_exception(exc: Exception) -> tuple[str, bool]:
    """Map client exceptions to (contract code, transient?)."""
    if isinstance(exc, openai.APITimeoutError):
        return "deadline_exceeded", True
    if isinstance(exc, (openai.APIConnectionError, openai.InternalServerError, openai.RateLimitError)):
        return "unavailable", True
    return "unavailable", False


class LLMClient:
    def __init__(self, llm_cfg: dict, faults: FaultInjector = NO_FAULTS):
        self.cfg = llm_cfg
        self.model = llm_cfg["served_model_name"]
        self.faults = faults
        self.client = openai.OpenAI(base_url=llm_cfg["base_url"], api_key=llm_api_key(),
                                    timeout=llm_cfg["timeout_s"], max_retries=0)

    def chat_json(self, name: str, messages: list[dict], schema: dict, max_tokens: int,
                  deadline_s: float | None = None) -> dict:
        start = time.monotonic()
        budget = deadline_s if deadline_s is not None else self.cfg["timeout_s"]
        attempts = 1 + int(self.cfg.get("max_retries", 1))
        last_code = "unavailable"
        for attempt in range(1, attempts + 1):
            remaining = budget - (time.monotonic() - start)
            if remaining <= 0.05:
                last_code = "deadline_exceeded"
                break
            t0 = time.monotonic()
            try:
                self.faults.check("llm", name)
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.cfg["temperature"],
                    seed=self.cfg["seed"],
                    max_tokens=max_tokens,
                    timeout=min(self.cfg["timeout_s"], remaining),
                    **schema_constraint(self.cfg, name, schema),
                )
            except ServiceError as exc:  # injected fault
                _record(name, 0, 0, time.monotonic() - t0, False, attempt, exc.code)
                last_code = exc.code
                continue
            except Exception as exc:  # noqa: BLE001 - mapped to contract codes below
                code, transient = _classify_exception(exc)
                _record(name, 0, 0, time.monotonic() - t0, False, attempt, f"{code}: {type(exc).__name__}")
                last_code = code
                if not transient:
                    break
                continue
            usage = resp.usage
            text = resp.choices[0].message.content or ""
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                _record(name, usage.prompt_tokens, usage.completion_tokens, time.monotonic() - t0,
                        False, attempt, "invalid_json")
                last_code = "unavailable"
                continue
            _record(name, usage.prompt_tokens, usage.completion_tokens, time.monotonic() - t0, True, attempt)
            return data
        raise ServiceError(last_code, f"LLM call '{name}' failed after {attempts} attempt(s)", component="llm")


def extra_body(llm_cfg: dict) -> dict:
    """Chat template switches (Qwen3: enable_thinking=false), sent with every call of every system."""
    kwargs = llm_cfg.get("chat_template_kwargs")
    return {"extra_body": {"chat_template_kwargs": kwargs}} if kwargs else {}


def schema_constraint(llm_cfg: dict, name: str, schema: dict) -> dict:
    """JSON-schema constraint (OpenAI response_format). Compact JSON is a server setting for xgrammar
    (serving/serve_vllm.sh: disable_any_whitespace): pretty-printed JSON cost the classifier ~3x output tokens, and
    the grammar's free whitespace let the model emit newlines until max_tokens."""
    return {"response_format": {"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": True}},
            **extra_body(llm_cfg)}


def instrument_openai_client(client: openai.OpenAI, name: str, faults: FaultInjector = NO_FAULTS,
                             llm_cfg: dict | None = None) -> None:
    """Wrap a third-party library's OpenAI client (mem0) so its calls are metered and fault-injectable."""
    original = client.chat.completions.create
    extra = extra_body(llm_cfg or {}).get("extra_body")

    def create(*args, **kwargs):
        if extra:
            kwargs["extra_body"] = {**extra, **(kwargs.get("extra_body") or {})}
        t0 = time.monotonic()
        try:
            faults.check("llm", name)
            resp = original(*args, **kwargs)
        except ServiceError as exc:
            _record(name, 0, 0, time.monotonic() - t0, False, 1, exc.code)
            raise
        except Exception as exc:  # noqa: BLE001
            _record(name, 0, 0, time.monotonic() - t0, False, 1, type(exc).__name__)
            raise
        u = resp.usage
        _record(name, u.prompt_tokens if u else 0, u.completion_tokens if u else 0,
                time.monotonic() - t0, True, 1)
        return resp

    client.chat.completions.create = create
