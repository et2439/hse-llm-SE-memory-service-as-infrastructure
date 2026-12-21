"""HTTP API of the memory service (B2), a thin layer over the same MemoryBackend the harness uses.

Unauthenticated development entry point (one local client). The authenticated service, where a bearer token
fixes the scopes a client may read, write and forget, is kt4/api.py.

    MEMSVC_DATA=.cache/memsvc ~/.venvs/ml-general/bin/uvicorn memsvc.api:app --port 8080

State survives restarts: SQLite (source of truth) + on-disk Qdrant (derived index) under MEMSVC_DATA.
Status codes: 200 accepted/duplicate/suppressed/ok, 202 needs_clarification, 400 invalid_input, 403 forbidden,
409 id_conflict/version_conflict, 503 unavailable, 504 deadline_exceeded.
"""
from __future__ import annotations

import os
import threading
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .backends import make_backend
from .config import load_config
from .embedder import Embedder

HTTP = {"accepted": 200, "duplicate": 200, "suppressed": 200, "ok": 200, "needs_clarification": 202,
        "invalid_input": 400, "forbidden": 403, "id_conflict": 409, "version_conflict": 409,
        "unavailable": 503, "deadline_exceeded": 504}

app = FastAPI(title="memory-service", version="kt3")
_backend = None
_lock = threading.Lock()


def backend():
    global _backend
    with _lock:
        if _backend is None:
            cfg = load_config(os.environ.get("MEMSVC_CONFIG", Path(__file__).parents[1] / "configs/final_run.json"))
            data = Path(os.environ.get("MEMSVC_DATA", ".cache/memsvc"))
            data.mkdir(parents=True, exist_ok=True)
            _backend = make_backend("B2", cfg, Embedder(cfg["embedder"]),
                                    state_path=str(data / "state.sqlite"), qdrant_path=str(data / "qdrant"))
    return _backend


async def _json(request: Request):
    try:
        return await request.json(), None
    except Exception:  # noqa: BLE001
        return None, JSONResponse({"status": "invalid_input", "error": {"error": "invalid_input",
                                                                         "message": "body is not valid JSON"}}, 400)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/events")
async def submit(request: Request):
    body, err = await _json(request)
    if err:
        return err
    if not isinstance(body, dict):
        return JSONResponse({"status": "invalid_input"}, 400)
    body.setdefault("delivery_id", body.get("id", ""))
    # The backend is synchronous (LLM, embedder, SQLite): run it in the thread pool, not on the event loop.
    res = asdict(await run_in_threadpool(lambda: backend().submit(body)))
    return JSONResponse(res, HTTP.get(res["status"], 500))


@app.post("/v1/recall")
async def recall(request: Request):
    body, err = await _json(request)
    if err:
        return err
    res = asdict(await run_in_threadpool(lambda: backend().recall(body if isinstance(body, dict) else {})))
    return JSONResponse(res, HTTP.get(res["status"], 500))
