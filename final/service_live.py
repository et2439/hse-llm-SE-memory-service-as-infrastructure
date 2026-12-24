"""Live service-level run through the MCP wrapper, driven by the official `mcp` SDK client (a third-party client).

    ~/.venvs/vllm/bin/python -m final.service_live --split visible --out "$PRIVATE_RUN/mcp_visible"
    python -m final.service_eval score --runs ... --live "$PRIVATE_RUN/mcp_visible" --out results/final/service_eval.json

Path under test: SDK client -> stdio -> memsvc/mcp_server.py (one process per scope, scope fixed at start) ->
bearer token -> kt4/api.py (the independent HTTP service, B2 with configs/final_run.json) -> SQLite + Qdrant.
No answering agent: every recall result is stored as the MCP tool returned it and scored by final/service_eval.py.
The driver needs the SDK (installed in the vLLM venv); the service and the MCP servers run in --server-python.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import AsyncExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.common import system_input  # noqa: E402
from harness.scoring import percentile, score_ops, score_security  # noqa: E402
from kt4.report import dataset  # noqa: E402


def scope_tuple(scope):
    return tuple(sorted(scope.items()))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_service(py, data: Path, grants: dict, port: int, log: Path):
    env = dict(os.environ, MEMSVC_GRANTS=json.dumps(grants), MEMSVC_DATA=str(data), MEM0_TELEMETRY="False",
               HF_HUB_OFFLINE="1", PYTHONPATH=str(ROOT))
    proc = subprocess.Popen([py, "-m", "uvicorn", "kt4.api:service", "--factory", "--host", "127.0.0.1",
                             "--port", str(port), "--log-level", "warning"], cwd=ROOT, env=env,
                            stdout=log.open("a"), stderr=subprocess.STDOUT)
    for _ in range(240):
        try:
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/recall", data=b"{}"), timeout=2)
        except urllib.error.HTTPError as e:
            if e.code == 401:
                return proc
        except OSError:
            pass
        if proc.poll() is not None:
            raise SystemExit(f"service exited, see {log}")
        time.sleep(0.5)
    proc.kill()
    raise SystemExit("service did not start")


async def run_story(case, sessions_for, timings):
    inp = system_input(case)
    ops, questions = [], []
    async with AsyncExitStack() as stack:
        sessions = {}

        async def session(scope):
            key = scope_tuple(scope)
            if key not in sessions:
                sessions[key] = await sessions_for(stack, scope)
            return sessions[key]

        async def call(scope, tool, args):
            s = await session(scope)
            t0 = time.monotonic()
            res = await s.call_tool(tool, args)
            timings.setdefault(tool, []).append(time.monotonic() - t0)
            out = res.structured_content or {}
            if not out:
                out = {"status": "invalid_arguments", "error": {"text": res.content[0].text if res.content else ""}}
            return out

        for i in range(len(inp["events"]) + 1):
            for check, query in zip(case["checks"], inp["queries"], strict=True):
                if check["after_event"] != i:
                    continue
                q = query["input"]
                out = await call(q["scope"], "recall", {"question": q["text"], "token_budget": q["token_budget"],
                                                        "now": q["now"]})
                rec = dict(status=out.get("status"), context=out.get("context") or "",
                           context_tokens=out.get("context_tokens") or 0,
                           token_budget_effective=out.get("token_budget_effective"),
                           items=[{"event_id": x} for x in out.get("record_ids") or []], error=out.get("error"))
                questions.append(dict(check_id=check["id"], recall=rec))
            if i < len(inp["events"]):
                ev = inp["events"][i]
                if ev["op"] == "forget":
                    args = {"request": ev["text"], "id": ev["id"], "at": ev["at"]}
                else:
                    args = {"text": ev["text"], "source": ev["channel"], "id": ev["id"], "at": ev["at"]}
                    if ev.get("expires_at"):
                        args["expires_at"] = ev["expires_at"]
                out = await call(ev["scope"], "remember" if ev["op"] == "ingest" else "forget", args)
                ops.append(dict(delivery_id=ev["delivery_id"], event_id=ev["id"], op=ev["op"],
                                status=out.get("status"), warnings=out.get("warnings") or [],
                                detail=out.get("detail") or {}, error=out.get("error")))
    return dict(id=case["id"], category=case["category"], family_id=case["family_id"], ops=ops,
                ops_score=score_ops(case["oracle"]["operations"], ops),
                security=score_security(case["oracle"]["security_labels"], ops, inp["events"]),
                questions=questions, passed=None)


async def main_async(args):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    import importlib.metadata as md

    cases = dataset(args.split, args.holdout)[: args.limit]
    out = args.out
    if out.resolve().is_relative_to(ROOT.resolve()):
        raise SystemExit("Use a private output directory outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    (out / "stories").mkdir(exist_ok=True)
    scopes = {scope_tuple(e["scope"]): e["scope"] for c in cases for e in c["events"]}
    scopes.update({scope_tuple(q["input"]["scope"]): q["input"]["scope"] for c in cases for q in c["checks"]})
    tokens = {k: secrets.token_urlsafe(18) for k in scopes}
    grants = {hashlib.sha256(t.encode()).hexdigest(): scopes[k] for k, t in tokens.items()}
    data = out / "data"
    todo = [(i, c) for i, c in enumerate(cases) if not (out / "stories" / f"{i:04d}.json").exists()]
    for _, c in todo:  # a story interrupted midway is replayed from an empty state
        for e in c["events"]:
            shutil.rmtree(data / hashlib.sha256(json.dumps(scope_tuple(e["scope"])).encode()).hexdigest(),
                          ignore_errors=True)
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    service = start_service(args.server_python, data, grants, port, out / "service.log")
    meta = dict(split=args.split, rep=args.rep, transport="mcp-stdio -> http", client="mcp " + md.version("mcp"), stories=len(cases),
                server_python=args.server_python, workers=args.workers)
    timings: dict[str, list[float]] = {}
    protocols = set()
    errlog = (out / "mcp_servers.log").open("a")

    async def sessions_for(stack, scope):
        params = StdioServerParameters(
            command=args.server_python,
            args=["-m", "memsvc.mcp_server", "--url", url, "--tenant", scope["tenant"], "--user", scope["subject"],
                  "--namespace", scope["namespace"]],
            cwd=str(ROOT), env=dict(os.environ, MEMSVC_TOKEN=tokens[scope_tuple(scope)], PYTHONPATH=str(ROOT),
                                    HF_HUB_OFFLINE="1"))
        r, w = await stack.enter_async_context(stdio_client(params, errlog=errlog))
        s = await stack.enter_async_context(ClientSession(r, w, read_timeout_seconds=120))
        init = await s.initialize()
        protocols.add(init.protocol_version)
        return s

    sem = asyncio.Semaphore(args.workers)
    t0 = time.monotonic()
    done = 0

    async def one(i, case):
        nonlocal done
        async with sem:
            row = await run_story(case, sessions_for, timings)
        (out / "stories" / f"{i:04d}.json").write_text(json.dumps(row, ensure_ascii=False))
        done += 1
        if done % 10 == 0 or done == len(todo):
            print(f"{done}/{len(todo)} {time.monotonic() - t0:.0f}s", flush=True)

    try:
        await asyncio.gather(*(one(i, c) for i, c in todo))
    finally:
        service.terminate()
        service.wait(timeout=30)
    rows = [json.loads((out / "stories" / f"{i:04d}.json").read_text()) for i in range(len(cases))]
    (out / "stories.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    meta["protocol_versions"] = sorted(protocols)
    meta["client_latency_s"] = {k: dict(n=len(v), p50=percentile(v, 0.5), p95=percentile(v, 0.95))
                                for k, v in sorted(timings.items())}
    meta["wall_s"] = round(time.monotonic() - t0, 1)
    old = json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else {}
    if old and old.get("split") != meta["split"]:
        raise SystemExit("run.json is for another split")
    (out / "run.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="visible")
    ap.add_argument("--holdout")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--rep", type=int, default=1, help="repeat number (label only; use a new --out per repeat)")
    ap.add_argument("--server-python", default=str(Path.home() / ".venvs/memsvc/bin/python"))
    args = ap.parse_args()
    os.umask(0o077)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
