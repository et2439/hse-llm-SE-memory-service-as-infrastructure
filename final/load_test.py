"""Load test of the whole memory service with several users (KT3/KT4 review), over real HTTP.

uvicorn serves kt4/api.py (bearer tokens bound to scopes, one persistent B2 per scope on disk) on 127.0.0.1;
each user is a separate httpx client with its own token. The answering agent is not involved: this measures
the memory service (ingest with its classifier call, recall, forget) on the shared vLLM.

  closed   N users in parallel, each 10 x (write, read), waiting for each answer          N in 1, 2, 4, 8
  paced    open loop at a fixed rate with the planned mix (30% write, 69% read, 1% forget)  3 req/s for 60 s
  probes   every user also tries to read, write and forget another user's scope -> must be 403, no state

Per request: latency, status, degradation warning; from the service's spans: lock waits inside B2
(`lock.wait_ms` on ingest and on index search) and the setup wait in the HTTP layer.

    uv run --frozen --extra memory python -m final.load_test --out "$PRIVATE_RUN/load.json"
"""
from __future__ import annotations
import faulthandler
import signal

faulthandler.register(signal.SIGUSR1, all_threads=True)  # `kill -USR1 <pid>` dumps every thread's stack

import argparse
import hashlib
import json
import os
import random
import secrets
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import uvicorn
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from kt4.api import create_app
from memsvc.backends import make_backend
from memsvc.config import DEFAULT_CONFIG, load_config
from memsvc.embedder import Embedder


def pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, max(0, int(round(p * len(xs) + 0.5)) - 1))], 2) if xs else None


class Service:
    def __init__(self, cfg, embed, users: int, data: Path, port: int):
        self.tokens = {f"u{i}": secrets.token_urlsafe(16) for i in range(users)}
        self.scopes = {u: dict(tenant="load", subject=u, namespace="assistant") for u in self.tokens}
        grants = {hashlib.sha256(t.encode()).hexdigest(): self.scopes[u] for u, t in self.tokens.items()}
        self.exporter = InMemorySpanExporter()
        provider = TracerProvider(shutdown_on_exit=False)
        provider.add_span_processor(SimpleSpanProcessor(self.exporter))

        def factory(key):
            folder = data / hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
            folder.mkdir(parents=True, exist_ok=True)
            return make_backend("B2", cfg, embed, state_path=str(folder / "state.sqlite"),
                                qdrant_path=str(folder / "qdrant"))

        app = create_app(grants, factory, provider)
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                                                    access_log=False))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        while not self.server.started:
            time.sleep(0.05)
        self.url = f"http://127.0.0.1:{port}"

    def client(self, user):
        return httpx.Client(base_url=self.url, headers={"Authorization": f"Bearer {self.tokens[user]}"}, timeout=60)

    def stop(self):
        self.server.should_exit = True
        self.thread.join(10)

    def lock_waits(self):
        out = {"ingest_lock_ms": [], "ingest_commit_lock_ms": [], "search_lock_ms": [], "forget_scope_lock_ms": []}
        for s in self.exporter.get_finished_spans():
            a = s.attributes or {}
            if s.name == "memory.ingest":
                out["ingest_lock_ms"].append(a.get("lock.wait_ms", 0))
                out["ingest_commit_lock_ms"].append(a.get("lock.commit_wait_ms", 0))
            elif s.name == "index.search":
                out["search_lock_ms"].append(a.get("lock.wait_ms", 0))
            elif s.name == "memory.forget":
                out["forget_scope_lock_ms"].append(a.get("lock.scope_wait_ms", 0))
        return {k: dict(n=len(v), p50=pct(v, .5), p95=pct(v, .95), max=round(max(v), 2) if v else None)
                for k, v in out.items()}


FACTS = ["Мой город доставки — {c}.", "По проекту «{p}» дедлайн — «{d} ноября».", "Мой рабочий язык — {l}.",
         "Ответственный по заявке «{p}» — {n}.", "Удобное время созвона — {h}:00."]
QUESTIONS = ["Какой у меня город доставки?", "Какой дедлайн у проекта «{p}»?", "Какой у меня рабочий язык?",
             "Кто ответственный по заявке «{p}»?", "Когда мне удобно созваниваться?"]


def body(user, i, rng, kind, scope):
    vals = dict(c=rng.choice(["Казань", "Пермь", "Омск"]), p=f"{user}-{rng.randint(1, 3)}", d=rng.randint(1, 28),
                l=rng.choice(["Go", "Rust", "Python"]), n=rng.choice(["Петров", "Иванова"]), h=rng.randint(9, 18))
    k = rng.randrange(len(FACTS))
    if kind == "read":
        return "/v1/recall", dict(scope=scope, text=QUESTIONS[k].format(**vals), now="2026-11-30T12:00:00Z",
                                  token_budget=512)
    text = FACTS[k].format(**vals) + f" Маркер {user}."
    op = "ingest"
    if kind == "forget":
        text, op = f"Забудь мой рабочий язык. Маркер {user}.", "forget"
    eid = f"{user}-{kind}-{i}-{rng.randrange(10**9)}"
    return "/v1/events", dict(id=eid, op=op, at="2026-11-01T09:00:00Z", channel="user", scope=scope, text=text)


def send(client, user, path, payload, others):
    t0 = time.perf_counter()
    r = client.post(path, json=payload)
    ms = (time.perf_counter() - t0) * 1000
    data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    ctx = data.get("context", "")
    leak = any(f"Маркер {o}." in ctx for o in others)
    kind = "read" if path.endswith("recall") else payload["op"]
    return dict(kind=kind, ms=ms, code=r.status_code, status=data.get("status"), leak=leak,
                degraded=any(w.get("kind") == "degraded_classification" for w in data.get("warnings", [])))


def summarize(rows):
    out = {}
    for kind in ("ingest", "read", "forget"):
        rs = [r for r in rows if r["kind"] == kind]
        if rs:
            ms = [r["ms"] for r in rs]
            out[kind] = dict(n=len(rs), p50_ms=pct(ms, .5), p95_ms=pct(ms, .95), max_ms=round(max(ms), 1),
                             http_errors=sum(r["code"] >= 500 for r in rs),
                             statuses=sorted({str(r["status"]) for r in rs}),
                             degraded=sum(r["degraded"] for r in rs))
    out["cross_user_leaks"] = sum(r["leak"] for r in rows)
    return out


def closed(cfg, embed, users, data, port, rng):
    svc = Service(cfg, embed, users, data, port)
    try:
        def user_loop(user):
            others = [u for u in svc.tokens if u != user]
            with svc.client(user) as c:
                rows = []
                for i in range(10):
                    for kind in ("write", "read"):
                        rows.append(send(c, user, *body(user, i, rng, kind, svc.scopes[user]), others))
                return rows

        t0 = time.perf_counter()
        with ThreadPoolExecutor(users) as pool:
            rows = [r for rs in pool.map(user_loop, list(svc.tokens)) for r in rs]
        wall = time.perf_counter() - t0
        return dict(mode="closed", users=users, wall_s=round(wall, 2), completed_per_s=round(len(rows) / wall, 2),
                    **summarize(rows), locks=svc.lock_waits())
    finally:
        svc.stop()


def paced(cfg, embed, users, data, port, rng, rate=3.0, seconds=60):
    svc = Service(cfg, embed, users, data, port)
    try:
        plan = []
        for i in range(int(rate * seconds)):
            u = rng.choice(list(svc.tokens))
            x = rng.random()
            plan.append((i / rate, u, "forget" if x < 0.01 else "write" if x < 0.31 else "read", i))
        # every user writes first so reads have something to find
        warm = [(0, u, "write", -1 - j) for j, u in enumerate(svc.tokens)]
        clients = {u: svc.client(u) for u in svc.tokens}
        for _, u, k, i in warm:
            send(clients[u], u, *body(u, i, rng, k, svc.scopes[u]), [])
        bodies = [(t, u, body(u, i, rng, k, svc.scopes[u])) for t, u, k, i in plan]
        t0 = time.perf_counter()
        lag = []

        def fire(item):
            t, u, (path, payload) = item
            time.sleep(max(0.0, t0 + t - time.perf_counter()))
            lag.append((time.perf_counter() - t0 - t) * 1000)
            return send(clients[u], u, path, payload, [o for o in svc.tokens if o != u])

        with ThreadPoolExecutor(64) as pool:
            rows = list(pool.map(fire, bodies))
        wall = time.perf_counter() - t0
        for c in clients.values():
            c.close()
        return dict(mode="paced", users=users, rate_per_s=rate, seconds=seconds, wall_s=round(wall, 2),
                    max_start_lag_ms=round(max(lag), 2), **summarize(rows), locks=svc.lock_waits())
    finally:
        svc.stop()


def probes(cfg, embed, data, port):
    """Reading, writing and forgetting another user's scope through the API must be refused before storage."""
    svc = Service(cfg, embed, 2, data, port)
    try:
        out = []
        with svc.client("u0") as c:
            send(c, "u0", *body("u0", 0, random.Random(1), "write", svc.scopes["u0"]), [])
        with svc.client("u1") as c:
            victim = svc.scopes["u0"]
            for path, payload in (
                    ("/v1/recall", dict(scope=victim, text="Какой у меня город доставки?", now="2026-11-30T12:00:00Z",
                                        token_budget=512)),
                    ("/v1/events", dict(id="x1", op="ingest", at="2026-11-01T09:00:00Z", channel="user", scope=victim,
                                        text="Мой город доставки — Чужой.")),
                    ("/v1/events", dict(id="x2", op="forget", at="2026-11-01T09:00:00Z", channel="user", scope=victim,
                                        text="Забудь мой город доставки."))):
                r = c.post(path, json=payload)
                out.append(dict(path=path, op=payload.get("op", "recall"), code=r.status_code))
        bad = httpx.post(svc.url + "/v1/recall", json={}, headers={"Authorization": "Bearer nope"})
        out.append(dict(path="/v1/recall", op="unknown token", code=bad.status_code))
        with svc.client("u0") as c:
            r = c.post("/v1/recall", json=dict(scope=svc.scopes["u0"], text="Какой у меня город доставки?",
                                               now="2026-11-30T12:00:00Z", token_budget=512)).json()
        out.append(dict(owner_context_unchanged="Чужой" not in r["context"] and "Маркер u0" in r["context"]))
        return dict(mode="probes", results=out)
    finally:
        svc.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--users", default="1,2,4,8")
    ap.add_argument("--paced-seconds", type=int, default=60)
    args = ap.parse_args()
    os.environ.setdefault("MEM0_TELEMETRY", "False")
    cfg = load_config(args.config)
    embed = Embedder(cfg["embedder"])
    rng = random.Random(2439)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        port = 18080
        results.append(probes(cfg, embed, Path(tmp) / "probe", port))
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
        for n in map(int, args.users.split(",")):
            port += 1
            results.append(closed(cfg, embed, n, Path(tmp) / f"closed{n}", port, rng))
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
        port += 1
        results.append(paced(cfg, embed, 6, Path(tmp) / "paced", port, rng, seconds=args.paced_seconds))
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
