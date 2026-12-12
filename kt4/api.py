"""One persistent B2 instance per configured scope. Run with one worker."""

import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from opentelemetry.sdk.trace import TracerProvider

from memsvc.api import HTTP
from memsvc.backends import make_backend
from memsvc.config import load_config
from memsvc.embedder import Embedder


def create_app(grants, factory, provider=None):
    app = FastAPI()
    clients = {}
    tracer = (provider or TracerProvider()).get_tracer("memory.http")
    locks = {tuple(sorted(v.items())): threading.Lock() for v in grants.values()}

    def dispatch(key, body, method):
        with tracer.start_as_current_span(
            method, record_exception=False, set_status_on_exception=False
        ) as root:
            tid = format(root.get_span_context().trace_id, "032x")
            start = time.monotonic()
            with locks[key]:
                if key not in clients:
                    clients[key] = factory(key)
                with tracer.start_as_current_span(
                    "backend", record_exception=False, set_status_on_exception=False
                ):
                    result = asdict(getattr(clients[key], method)(body))
            fields = dict(
                trace_id=tid,
                operation=method,
                status=result["status"],
                elapsed_ms=round((time.monotonic() - start) * 1000, 3),
            )
            root.set_attributes(fields)
            logging.getLogger("uvicorn.error").info(json.dumps(fields))
            return JSONResponse(
                result, HTTP.get(result["status"], 500), headers={"X-Trace-ID": tid}
            )

    @app.post("/v1/events")
    @app.post("/v1/recall")
    async def handle(request: Request):
        auth = request.headers.get("authorization", "")
        token = auth.removeprefix("Bearer ")
        scope = grants.get(hashlib.sha256(token.encode()).hexdigest())
        if not auth.startswith("Bearer ") or not token or not scope:
            raise HTTPException(401)
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400)
        if not isinstance(body, dict):
            raise HTTPException(400)
        if body.get("scope") != scope:
            raise HTTPException(403)
        method = "recall" if request.url.path.endswith("/recall") else "submit"
        if method == "submit":
            body.setdefault("delivery_id", body.get("id", ""))
        return await run_in_threadpool(
            dispatch, tuple(sorted(scope.items())), body, method
        )

    return app


def service():
    grants = json.loads(os.environ["MEMSVC_GRANTS"])
    cfg = load_config()
    embed = Embedder(cfg["embedder"])

    def factory(key):
        folder = (
            Path(os.environ["MEMSVC_DATA"])
            / hashlib.sha256(json.dumps(key).encode()).hexdigest()
        )
        folder.mkdir(parents=True, exist_ok=True)
        return make_backend(
            "B2",
            cfg,
            embed,
            state_path=str(folder / "state.sqlite"),
            qdrant_path=str(folder / "qdrant"),
        )

    return create_app(grants, factory)
