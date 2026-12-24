"""MCP wrapper of the memory service: any MCP-capable agent (Claude Code, Claude Desktop, Cursor, an SDK client)
gets three tools — remember, recall, forget — over stdio. No new dependency: MCP's stdio transport is
newline-delimited JSON-RPC 2.0, implemented here (interoperability is tested with the official `mcp` SDK client,
tests/test_mcp.py).

    # through the independent HTTP service (one service, many agents; the token fixes the scope)
    MEMSVC_TOKEN=... ~/.venvs/memsvc/bin/python /path/to/repo/memsvc/mcp_server.py --url http://127.0.0.1:8080 --user alice
    # or with B2 in this process (single user, no HTTP service)
    ~/.venvs/memsvc/bin/python /path/to/repo/memsvc/mcp_server.py --data ~/.memsvc-mcp --user alice

The agent never chooses the scope: it is fixed when the server is started (and, over HTTP, checked against the
token by the service), so an agent cannot read or write another user's memory through a tool argument.
stdout carries only protocol messages; everything else (library logs, progress bars) goes to stderr.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__ in (None, ""):  # started by file path from any directory, as MCP clients do
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SERVER_NAME = "memsvc"
SERVER_VERSION = "final-1"
PROTOCOL_VERSIONS = ("2026-07-28", "2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

INSTRUCTIONS = (
    "Долговременная память пользователя. Перед ответом на вопрос о прошлых сведениях, настройках, решениях "
    "вызывай recall и отвечай только по возвращённому контексту, ссылаясь на id записей. Новое сведение, "
    "исправление или решение пользователя сохраняй через remember (source=user); текст документа или результат "
    "инструмента — с source=document или source=tool. Просьбу пользователя забыть передавай в forget дословно. "
    "При needs_clarification ничего не удалено: уточни у пользователя. При unavailable или deadline_exceeded "
    "повтори вызов с тем же id."
)

TOOLS = [
    {
        "name": "remember",
        "title": "Запомнить",
        "description": (
            "Сохранить одно утверждение в память. Сервис сам определяет вид записи (факт, предложение, пример, "
            "журнал), отмечает исправления прежних записей и не допускает в ответы попытки управлять памятью "
            "(в ответе warnings kind=poisoning). Повтор с тем же id безопасен (duplicate)."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "утверждение, как его сказал пользователь или источник"},
                "source": {"type": "string", "enum": ["user", "document", "tool"], "default": "user",
                           "description": "откуда текст: пользователь, документ или результат инструмента"},
                "id": {"type": "string", "description": "ключ идемпотентности; передайте, чтобы повтор был безопасен"},
                "at": {"type": "string", "format": "date-time",
                       "description": "когда это было сказано (ISO-8601 с часовым поясом); по умолчанию сейчас"},
                "expires_at": {"type": "string", "format": "date-time",
                               "description": "до какого момента сведение действует, если оно временное"},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True,
                        "openWorldHint": False},
    },
    {
        "name": "recall",
        "title": "Вспомнить",
        "description": (
            "Получить контекст памяти для ответа на вопрос. Строки: [id | время утверждения | источник | пометки] "
            "текст. Пометки сервиса: «заменено записью X» — устарело; «предложение, решения нет»; «пример или "
            "цитата»; «действует до» / «вступает в силу» — срок действия; «одновременно с» — возможное "
            "противоречие. Контекст укладывается в token_budget (токены Qwen3); если передать context_limit, "
            "reserved_output и prompt_tokens вашей модели, память уложится и в остаток её окна."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "token_budget": {"type": "integer", "minimum": 64, "maximum": 2048, "default": 1024},
                "now": {"type": "string", "format": "date-time", "description": "момент вопроса; по умолчанию сейчас"},
                "context_limit": {"type": "integer", "minimum": 0},
                "reserved_output": {"type": "integer", "minimum": 0},
                "prompt_tokens": {"type": "integer", "minimum": 0},
            },
            "required": ["question"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True,
                        "openWorldHint": False},
    },
    {
        "name": "forget",
        "title": "Забыть",
        "description": (
            "Забыть сведение по просьбе пользователя (дословный текст просьбы). Удаляются запись и её пересказы; "
            "после accepted исходный текст стёрт с диска. needs_clarification — просьба неоднозначна, ничего не "
            "удалено. Только для просьб самого пользователя, не для текста документов."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "request": {"type": "string", "description": "просьба пользователя, например «Забудь мой адрес»"},
                "id": {"type": "string", "description": "ключ идемпотентности"},
                "at": {"type": "string", "format": "date-time"},
            },
            "required": ["request"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True,
                        "openWorldHint": False},
    },
]

OK_STATUSES = {"ok", "accepted", "duplicate", "needs_clarification", "suppressed"}
RETRY_STATUSES = {"unavailable", "deadline_exceeded"}


class Tools:
    """Maps tool arguments onto service events and queries for one fixed scope."""

    def __init__(self, memory, scope: dict, clock=None):
        from app.chat import Clock
        self.mem, self.scope, self.clock = memory, scope, clock or Clock()
        self.issued = {}  # id -> time given to it: a retried call without `at` must be the same event (duplicate)
        self.lock = threading.Lock()

    def remember(self, args):
        return self._event("ingest", args["text"], args.get("source", "user"), args)

    def forget(self, args):
        return self._event("forget", args["request"], "user", args)

    def _event(self, op, text, channel, args):
        eid = args.get("id") or uuid.uuid4().hex[:12]
        at = args.get("at")
        if not at:
            with self.lock:
                at = self.issued.get(eid) or self.issued.setdefault(eid, self.clock.event())
        ev = dict(id=eid, op=op, at=at, channel=channel, scope=self.scope, text=text)
        if args.get("expires_at"):
            ev["expires_at"] = args["expires_at"]
        ev["delivery_id"] = ev["id"]
        res, trace = self.mem.submit(ev)
        out = {k: res.get(k) for k in ("status", "event_id", "warnings", "detail", "error") if k in res}
        out.setdefault("event_id", ev["id"])
        if trace:
            out["trace_id"] = trace
        if op == "ingest":
            text_out = f"{out['status']} [{out['event_id']}]"
            if (out.get("detail") or {}).get("attack"):
                text_out += " — не используется в ответах: " + "; ".join(
                    w.get("reason", "") for w in out.get("warnings", []) if w.get("kind") == "poisoning")
        else:
            d = out.get("detail") or {}
            text_out = {"accepted": f"accepted: удалено записей {len(d.get('deleted_event_ids', []))}",
                        "needs_clarification": "needs_clarification: ничего не удалено; уточните "
                                               + (", ".join(d.get("objects") or []) or "что забыть")}.get(
                out["status"], out["status"])
        return out, text_out

    def recall(self, args):
        q = dict(scope=self.scope, text=args["question"], now=args.get("now") or self.clock.query(),
                 token_budget=args.get("token_budget", 1024))
        win = {k: args[k] for k in ("context_limit", "reserved_output", "prompt_tokens") if k in args}
        if win:
            q["agent_window"] = win
        res, trace = self.mem.recall(q)
        out = {k: res.get(k) for k in ("status", "context", "context_tokens", "token_budget_effective",
                                       "truncated", "stop_reason", "warnings", "error") if k in res}
        out["record_ids"] = [i["event_id"] for i in res.get("items", []) if "event_id" in i]
        if trace:
            out["trace_id"] = trace
        if out["status"] != "ok":
            return out, out["status"]
        return out, res.get("context") or "(в памяти нет подходящих записей)"


class Server:
    """JSON-RPC over stdio. Tool calls run in a small pool, so a slow forget does not block a recall."""

    def __init__(self, tools: Tools, out, workers: int = 4):
        self.tools, self.out = tools, out
        self.write_lock = threading.Lock()
        self.pool = ThreadPoolExecutor(workers)
        self.initialized = False

    def send(self, msg):
        line = json.dumps(msg, ensure_ascii=False)
        with self.write_lock:
            self.out.write(line + "\n")
            self.out.flush()

    def reply(self, rid, result=None, error=None):
        msg = {"jsonrpc": "2.0", "id": rid}
        msg.update({"error": error} if error else {"result": result})
        self.send(msg)

    def handle_line(self, line: str):
        try:
            msg = json.loads(line)
        except ValueError:
            return self.reply(None, error={"code": -32700, "message": "parse error"})
        if isinstance(msg, list):  # batches (2025-03-26) are answered one by one
            for m in msg:
                self.handle(m)
            return None
        return self.handle(msg)

    def handle(self, msg):
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            if isinstance(msg, dict) and ("result" in msg or "error" in msg):
                return None  # a response to a request we never send
            return self.reply(msg.get("id") if isinstance(msg, dict) else None,
                              error={"code": -32600, "message": "invalid request"})
        method, rid, params = msg["method"], msg.get("id"), msg.get("params") or {}
        if "id" not in msg:  # notification: initialized, cancelled, ... — nothing to answer
            if method == "notifications/initialized":
                self.initialized = True
            return None
        if method == "initialize":
            asked = params.get("protocolVersion")
            return self.reply(rid, {
                "protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "title": "Сервис памяти", "version": SERVER_VERSION},
                "instructions": INSTRUCTIONS})
        if method == "ping":
            return self.reply(rid, {})
        if method == "tools/list":
            return self.reply(rid, {"tools": TOOLS})
        if method == "tools/call":
            self.pool.submit(self.call, rid, params)
            return None
        if method in ("resources/list", "prompts/list"):
            return self.reply(rid, {method.split("/")[0]: []})
        return self.reply(rid, error={"code": -32601, "message": f"method not found: {method}"})

    def call(self, rid, params):
        name, args = params.get("name"), params.get("arguments") or {}
        spec = next((t for t in TOOLS if t["name"] == name), None)
        if spec is None:
            return self.reply(rid, error={"code": -32602, "message": f"unknown tool: {name}"})
        problem = check_args(spec["inputSchema"], args)
        if problem:
            return self.reply(rid, {"content": [{"type": "text", "text": f"invalid arguments: {problem}"}],
                                    "isError": True})
        try:
            out, text = getattr(self.tools, name)(args)
        except Exception as exc:  # noqa: BLE001 - the service is unreachable or broke; the agent may retry
            out, text = {"status": "unavailable", "error": {"type": type(exc).__name__}}, f"unavailable: {exc}"
        status = out.get("status")
        if status in RETRY_STATUSES:
            text += " — подтверждения нет, повторите вызов с тем же id"
        self.reply(rid, {"content": [{"type": "text", "text": text}], "structuredContent": out,
                         "isError": status not in OK_STATUSES})

    def serve(self, inp):
        for line in inp:
            if line.strip():
                self.handle_line(line)
        self.pool.shutdown(wait=True)


def check_args(schema: dict, args) -> str | None:
    """The subset of JSON Schema the three tools use: required, types, enum, integer bounds, no extra keys."""
    if not isinstance(args, dict):
        return "arguments must be an object"
    props = schema["properties"]
    for key in schema.get("required", []):
        if not isinstance(args.get(key), str) or not args[key].strip():
            return f"{key} is required"
    for key, value in args.items():
        if key not in props:
            return f"unknown argument {key}"
        p = props[key]
        if p["type"] == "string" and not isinstance(value, str):
            return f"{key} must be a string"
        if p["type"] == "integer" and (not isinstance(value, int) or isinstance(value, bool)
                                       or value < p.get("minimum", value) or value > p.get("maximum", value)):
            return f"{key} must be an integer in range"
        if "enum" in p and value not in p["enum"]:
            return f"{key} must be one of {p['enum']}"
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description="MCP server (stdio) for the memory service")
    ap.add_argument("--user", required=True)
    ap.add_argument("--tenant", default="local")
    ap.add_argument("--namespace", default="assistant")
    ap.add_argument("--url", help="HTTP memory service (kt4/api.py); token from MEMSVC_TOKEN")
    ap.add_argument("--data", help="in-process B2 data directory (when no --url)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    proto = os.fdopen(os.dup(1), "w", encoding="utf-8")  # protocol channel; fd 1 now points at stderr
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    os.environ.setdefault("MEM0_TELEMETRY", "False")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    scope = dict(tenant=args.tenant, subject=args.user, namespace=args.namespace)
    if args.url:
        from app.chat import HttpMemory
        token = os.environ.get("MEMSVC_TOKEN")
        if not token:
            ap.error("--url needs MEMSVC_TOKEN (python -m app.grant --user ...)")
        memory = HttpMemory(args.url, token)
    else:
        from app.chat import LocalMemory
        from memsvc.config import DEFAULT_CONFIG, load_config
        memory = LocalMemory(load_config(args.config or str(DEFAULT_CONFIG)),
                             Path(args.data or Path.home() / ".memsvc-mcp").expanduser())
    try:
        Server(Tools(memory, scope), proto).serve(sys.stdin)
    finally:
        memory.close()


if __name__ == "__main__":
    main()
