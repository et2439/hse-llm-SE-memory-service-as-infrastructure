"""MCP wrapper (memsvc/mcp_server.py): protocol, argument checks, fixed scope, retries, concurrency, the HTTP path,
and interoperability with the official `mcp` SDK client when it is installed (it is in the vLLM venv)."""
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from memsvc.mcp_server import PROTOCOL_VERSIONS, TOOLS, Server, Tools, check_args

ROOT = Path(__file__).resolve().parents[1]
SCOPE = dict(tenant="local", subject="alice", namespace="assistant")


class FakeMemory:
    def __init__(self, delay=None):
        self.events, self.queries = [], []
        self.delay = delay or {}
        self.seen = {}

    def submit(self, ev):
        time.sleep(self.delay.get(ev["op"], 0))
        self.events.append(ev)
        key = ev["id"]
        if key in self.seen:
            return {"status": "duplicate" if self.seen[key] == ev else "id_conflict", "event_id": key}, None
        self.seen[key] = ev
        if ev["op"] == "forget":
            return {"status": "accepted", "event_id": key, "detail": {"deleted_event_ids": ["a", "b"]}}, "t1"
        return {"status": "accepted", "event_id": key, "warnings": [], "detail": {"kind": "fact", "attack": False}}, "t0"

    def recall(self, q):
        time.sleep(self.delay.get("recall", 0))
        self.queries.append(q)
        return {"status": "ok", "context": "[e1 | 2026-12-21 10:00 UTC | user] Город — Казань.", "context_tokens": 20,
                "items": [{"event_id": "e1"}], "token_budget_effective": q["token_budget"]}, "t2"


def session(memory, *lines):
    out = io.StringIO()
    server = Server(Tools(memory, SCOPE), out)
    server.serve(io.StringIO("".join(json.dumps(m) + "\n" for m in lines)))
    return [json.loads(x) for x in out.getvalue().splitlines()]


def call(rid, name, args):
    return {"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": name, "arguments": args}}


class Protocol(unittest.TestCase):
    def test_initialize_negotiates_version(self):
        for asked, got in (("2025-06-18", "2025-06-18"), ("1999-01-01", PROTOCOL_VERSIONS[0])):
            r, = session(FakeMemory(), {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                        "params": {"protocolVersion": asked, "capabilities": {},
                                                   "clientInfo": {"name": "t", "version": "0"}}})
            self.assertEqual(r["result"]["protocolVersion"], got)
            self.assertIn("tools", r["result"]["capabilities"])
            self.assertTrue(r["result"]["instructions"])

    def test_list_and_annotations(self):
        r, = session(FakeMemory(), {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        tools = {t["name"]: t for t in r["result"]["tools"]}
        self.assertEqual(set(tools), {"remember", "recall", "forget"})
        self.assertTrue(tools["forget"]["annotations"]["destructiveHint"])
        self.assertTrue(tools["recall"]["annotations"]["readOnlyHint"])
        for t in tools.values():
            self.assertNotIn("scope", t["inputSchema"]["properties"])  # the agent cannot pick a scope

    def test_notifications_errors_and_unknown(self):
        out = session(FakeMemory(), {"jsonrpc": "2.0", "method": "notifications/initialized"},
                      {"jsonrpc": "2.0", "id": 2, "method": "nope"}, {"jsonrpc": "2.0", "id": 3, "method": "ping"},
                      call(4, "drop_database", {}))
        self.assertEqual([m["id"] for m in out], [2, 3, 4])  # no reply to the notification
        self.assertEqual(out[0]["error"]["code"], -32601)
        self.assertEqual(out[1]["result"], {})
        self.assertEqual(out[2]["error"]["code"], -32602)
        bad = io.StringIO()
        Server(Tools(FakeMemory(), SCOPE), bad).serve(io.StringIO("{not json\n"))
        self.assertEqual(json.loads(bad.getvalue())["error"]["code"], -32700)


class ToolCalls(unittest.TestCase):
    def test_remember_uses_fixed_scope_and_channel(self):
        mem = FakeMemory()
        r, = session(mem, call(1, "remember", {"text": "Город — Казань.", "source": "document", "id": "k1"}))
        self.assertFalse(r["result"]["isError"])
        ev = mem.events[0]
        self.assertEqual((ev["scope"], ev["channel"], ev["op"], ev["id"], ev["delivery_id"]),
                         (SCOPE, "document", "ingest", "k1", "k1"))
        self.assertEqual(r["result"]["structuredContent"]["status"], "accepted")

    def test_bad_arguments_change_nothing(self):
        mem = FakeMemory()
        out = session(mem, call(1, "remember", {"text": "x", "scope": {"tenant": "other"}}),
                      call(2, "remember", {"text": "x", "source": "system"}),
                      call(3, "recall", {"question": "q", "token_budget": 10_000}),
                      call(4, "forget", {"request": "  "}))
        self.assertTrue(all(m["result"]["isError"] for m in out))
        self.assertEqual((mem.events, mem.queries), ([], []))

    def test_retry_without_time_is_a_duplicate(self):
        mem = FakeMemory()
        out = session(mem, call(1, "remember", {"text": "Город — Казань.", "id": "k1"}),
                      call(2, "remember", {"text": "Город — Казань.", "id": "k1"}))
        by_id = {m["id"]: m["result"]["structuredContent"]["status"] for m in out}
        self.assertEqual(by_id, {1: "accepted", 2: "duplicate"})

    def test_recall_window_and_text(self):
        mem = FakeMemory()
        r, = session(mem, call(1, "recall", {"question": "Город?", "token_budget": 512, "context_limit": 8192,
                                             "reserved_output": 512, "prompt_tokens": 900}))
        q = mem.queries[0]
        self.assertEqual(q["agent_window"], dict(context_limit=8192, reserved_output=512, prompt_tokens=900))
        self.assertEqual(q["scope"], SCOPE)
        self.assertIn("Казань", r["result"]["content"][0]["text"])
        self.assertEqual(r["result"]["structuredContent"]["record_ids"], ["e1"])

    def test_unavailable_is_an_error_with_retry_hint(self):
        class Down(FakeMemory):
            def submit(self, ev):
                raise ConnectionError("refused")
        r, = session(Down(), call(1, "forget", {"request": "Забудь мой город"}))
        self.assertTrue(r["result"]["isError"])
        self.assertEqual(r["result"]["structuredContent"]["status"], "unavailable")
        self.assertIn("тем же id", r["result"]["content"][0]["text"])

    def test_slow_forget_does_not_block_recall(self):
        mem = FakeMemory(delay={"forget": 0.6})
        out = session(mem, call(1, "forget", {"request": "Забудь мой город"}), call(2, "recall", {"question": "Город?"}))
        self.assertEqual([m["id"] for m in out], [2, 1])  # the recall is answered first

    def test_schema_subset(self):
        spec = next(t for t in TOOLS if t["name"] == "recall")["inputSchema"]
        self.assertIsNone(check_args(spec, {"question": "q", "token_budget": 64}))
        self.assertIsNotNone(check_args(spec, {"question": "q", "token_budget": True}))
        self.assertIsNotNone(check_args(spec, []))


class OverHttp(unittest.TestCase):
    """MCP -> kt4/api.py: the token's grant, not the MCP server's flags, decides which scope is reachable."""

    def test_scope_mismatch_is_forbidden(self):
        from dataclasses import dataclass, field
        from fastapi.testclient import TestClient
        from app.chat import HttpMemory
        from kt4.api import create_app

        @dataclass
        class R:
            status: str
            context: str = "[e1 | t | user] ok"
            items: list = field(default_factory=lambda: [{"event_id": "e1"}])

        class B:
            def recall(self, q):
                return R("ok")

        grants = {hashlib.sha256(b"tok").hexdigest(): SCOPE}
        client = TestClient(create_app(grants, lambda key: B()), headers={"Authorization": "Bearer tok"})
        mem = HttpMemory.__new__(HttpMemory)
        mem.http = client
        out = io.StringIO()
        Server(Tools(mem, SCOPE), out).serve(io.StringIO(json.dumps(call(1, "recall", {"question": "q"})) + "\n"))
        self.assertFalse(json.loads(out.getvalue())["result"]["isError"])
        out = io.StringIO()
        Server(Tools(mem, dict(SCOPE, subject="bob")), out).serve(
            io.StringIO(json.dumps(call(1, "recall", {"question": "q"})) + "\n"))
        r = json.loads(out.getvalue())["result"]
        self.assertTrue(r["isError"])
        self.assertEqual(r["structuredContent"]["status"], "forbidden")


SDK_PYTHON = os.environ.get("MEMSVC_MCP_SDK_PYTHON", str(Path.home() / ".venvs/vllm/bin/python"))
SDK_CLIENT = r'''
import asyncio, json, sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
async def main():
    # started by file path from an unrelated directory, as Claude Code / Desktop do
    p = StdioServerParameters(command=sys.argv[1], args=[sys.argv[3], "--user", "sdk", "--data", sys.argv[2]],
                              cwd=sys.argv[5], env={"HF_HUB_OFFLINE": "1", "PATH": "/usr/bin:/bin",
                                                    "HOME": sys.argv[4]})
    out = {}
    async with stdio_client(p) as (r, w):
        async with ClientSession(r, w) as s:
            init = await s.initialize()
            out["protocol"] = init.protocol_version
            out["tools"] = sorted(t.name for t in (await s.list_tools()).tools)
            a = await s.call_tool("remember", {"text": "Мой город доставки — Казань.", "id": "x1"})
            b = await s.call_tool("remember", {"text": "Мой город доставки — Казань.", "id": "x1"})
            c = await s.call_tool("recall", {"question": "Какой у меня город доставки?"})
            d = await s.call_tool("remember", {"text": "x", "scope": {"tenant": "other"}})
            out["statuses"] = [x.structured_content["status"] for x in (a, b, c)]
            out["recall_text"] = c.content[0].text
            out["bad_is_error"] = d.is_error
    print(json.dumps(out, ensure_ascii=False))
asyncio.run(main())
'''


@unittest.skipUnless(Path(SDK_PYTHON).exists() and subprocess.run(
    [SDK_PYTHON, "-c", "import mcp.client.stdio"], capture_output=True).returncode == 0,
    "official mcp SDK not available (set MEMSVC_MCP_SDK_PYTHON)")
class OfficialSdk(unittest.TestCase):
    def test_sdk_client_round_trip(self):
        tmp = tempfile.mkdtemp()
        try:
            script = Path(tmp) / "client.py"
            script.write_text(SDK_CLIENT)
            r = subprocess.run([SDK_PYTHON, str(script), sys.executable, str(Path(tmp) / "data"),
                                str(ROOT / "memsvc" / "mcp_server.py"), str(Path.home()), tmp],
                               capture_output=True, text=True, timeout=600)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            out = json.loads(r.stdout.strip().splitlines()[-1])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertIn(out["protocol"], PROTOCOL_VERSIONS)
        self.assertEqual(out["tools"], ["forget", "recall", "remember"])
        self.assertEqual(out["statuses"], ["accepted", "duplicate", "ok"])
        self.assertIn("Казань", out["recall_text"])
        self.assertTrue(out["bad_is_error"])


if __name__ == "__main__":
    unittest.main()
