"""Concurrent B2 ASGI measurements on fresh, synthetic scopes."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from kt4.api import create_app
from kt4.probe import probe_config
from kt4.report import percentile
from memsvc.backends import make_backend
from memsvc.embedder import Embedder


def measure(factory, clients, paced=False):
    scopes = {
        str(i): dict(tenant="test", subject=str(i), namespace="load")
        for i in range(clients)
    }
    grants = {hashlib.sha256(k.encode()).hexdigest(): v for k, v in scopes.items()}
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    app = create_app(grants, factory, provider)
    ready = Barrier(clients, timeout=30)

    def send(client, k, i):
        read = i % 2 == 1
        if read:
            body = dict(
                text="Какой код заявки?", now="2026-10-02T09:00:00Z", token_budget=256
            )
        else:
            body = dict(
                id=f"e{i//2}",
                op="ingest",
                channel="user",
                at="2026-10-01T09:00:00Z",
                text=f"Код заявки {i//2} — marker{k}.",
            )
        path = "/v1/recall" if read else "/v1/events"
        start = time.perf_counter()
        res = client.post(
            path,
            headers={"Authorization": "Bearer " + k},
            json=dict(body, scope=scopes[k]),
        )
        end = time.perf_counter()
        data = res.json()
        ctx = data.get("context", "")
        if any("marker" + j in ctx for j in scopes if j != k):
            raise ValueError("Cross-scope context")
        return dict(
            start=start,
            end=end,
            read=read,
            ms=(end - start) * 1000,
            ok=res.status_code == 200
            and data.get("status") == ("ok" if read else "accepted"),
            degraded=any(
                w["kind"] == "degraded_classification" for w in data.get("warnings", [])
            ),
            warned=bool(data.get("warnings")),
            own=read and "marker" + k in ctx,
            trace=res.headers["X-Trace-ID"],
        )

    def user(k):
        with TestClient(app) as client:
            ready.wait()
            return [send(client, k, i) for i in range(20)]

    try:
        if paced:
            # One request per slot. Each subject alternates writes and reads.
            with TestClient(app) as client, ThreadPoolExecutor(32) as pool:
                begin = time.perf_counter()
                pending = []
                for i in range(60):
                    time.sleep(max(0, begin + i / 3 - time.perf_counter()))
                    pending.append(
                        pool.submit(send, client, str(i % clients), i // clients)
                    )
                rows = [f.result() for f in pending]
        else:
            with ThreadPoolExecutor(clients) as pool:
                rows = [r for batch in pool.map(user, scopes) for r in batch]
        roots = [s for s in exporter.get_finished_spans() if s.parent is None]
    finally:
        provider.shutdown()
    ids = {x["trace"] for x in rows}
    if (
        len(ids) != len(rows)
        or len(roots) != len(rows)
        or {s.attributes["trace_id"] for s in roots} != ids
    ):
        raise ValueError("Missing or repeated request trace")
    peak = max(
        sum(t.start_time <= s.start_time < t.end_time for t in roots) for s in roots
    )
    elapsed = max(x["end"] for x in rows) - min(x["start"] for x in rows)
    out = dict(
        clients=clients,
        paced=paced,
        traces=len(ids),
        peak=peak,
        wall_s=round(elapsed, 3),
        completed_per_s=round(len(rows) / elapsed, 3),
    )
    if paced:
        out["max_start_lag_ms"] = round(
            max(x["start"] - begin - i / 3 for i, x in enumerate(rows)) * 1000, 2
        )
    for name in ("ingest", "recall"):
        batch = [r for r in rows if r["read"] == (name == "recall")]
        ms = [r["ms"] for r in batch]
        out[name] = dict(
            n=len(ms),
            errors=sum(not r["ok"] for r in batch),
            warnings=sum(r["warned"] for r in batch),
            p50_ms=round(percentile(ms, 0.5), 2),
            p95_ms=round(percentile(ms, 0.95), 2),
        )
    out["degraded"] = sum(r["degraded"] for r in rows)
    out["own_hits"] = sum(r["own"] for r in rows)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--embedder", type=Path, required=True)
    args = parser.parse_args()
    cfg = probe_config(args.config)
    embed = Embedder(
        dict(cfg["embedder"], model=str(args.embedder.resolve(strict=True)))
    )

    def factory(key):
        return make_backend("B2", cfg, embed)

    for rep in range(1, 4):
        for n in (1, 2, 4, 8):
            print(json.dumps(dict(rep=rep, **measure(factory, n))), flush=True)
    print(json.dumps(dict(rep=1, **measure(factory, 6, paced=True))), flush=True)
