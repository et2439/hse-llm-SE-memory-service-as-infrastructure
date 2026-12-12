"""Retrieval-only B0, end-to-end ASGI load and forget candidate coverage."""

import argparse
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
from eval.common import system_input
from kt4.api import create_app
from kt4.report import dataset, percentile, sources
from memsvc.backends import make_backend
from memsvc.config import load_config
from memsvc.embedder import Embedder
from memsvc.state import StateStore


def retrieval(cases):
    present = total = questions = overflow = 0
    for case in cases:
        b = make_backend("B0", {}, None)
        data = system_input(case)
        pos = 0
        for i in sorted(
            range(len(data["queries"])), key=lambda i: data["queries"][i]["after_event"]
        ):
            q = data["queries"][i]
            while pos < q["after_event"]:
                b.submit(data["events"][pos])
                pos += 1
            r = b.recall(q["input"])
            if r.status != "ok":
                raise ValueError(r.status)
            want = sources(case["checks"][i]["expected"])
            questions += 1
            overflow += r.context_tokens > q["input"]["token_budget"]
            total += len(want)
            present += len(want.intersection(x["event_id"] for x in r.items))
    return dict(
        stories=len(cases),
        questions=questions,
        found=present,
        required=total,
        overflow=overflow,
    )


def coverage():
    store = StateStore()
    targets = {1, 900, 1999}
    for i in range(2000):
        store.put_event(
            "a",
            dict(
                id=str(i),
                at="2026-10-01T00:00:00Z",
                channel="user",
                text="код Альфа" if i in targets else "архив",
            ),
            i,
            dict(kind="fact", attack=False),
            None,
        )
    for limit in (load_config()["b2"]["max_forget_candidates"], 2000):
        start = time.perf_counter()
        rows = store.live_events("a", limit)
        print(
            "candidates",
            limit,
            len(targets.intersection(int(r["event_id"]) for r in rows)),
            "of",
            len(targets),
            "ms",
            round((time.perf_counter() - start) * 1000, 3),
        )
    store.conn.close()


def load(system):
    cfg = load_config()
    embed = Embedder(cfg["embedder"]) if system == "B2" else None
    scopes = {
        str(i): dict(tenant="test", subject=str(i), namespace="load") for i in range(4)
    }
    grants = {hashlib.sha256(k.encode()).hexdigest(): v for k, v in scopes.items()}
    app = create_app(grants, lambda key: make_backend(system, cfg, embed))

    def user(k):
        samples = []
        with TestClient(app, headers={"Authorization": "Bearer " + k}) as client:
            for i in range(10):
                for path, body in [
                    (
                        "events",
                        dict(
                            id=f"e{i}",
                            op="ingest",
                            channel="user",
                            at="2026-10-01T09:00:00Z",
                            text=f"Код заявки {i} — marker{k}.",
                        ),
                    ),
                    (
                        "recall",
                        dict(
                            text="Какой код заявки?",
                            now="2026-10-02T09:00:00Z",
                            token_budget=256,
                        ),
                    ),
                ]:
                    start = time.perf_counter()
                    response = client.post(
                        "/v1/" + path, json=dict(body, scope=scopes[k])
                    )
                    samples.append((time.perf_counter() - start) * 1000)
                    response.raise_for_status()
                    if any(
                        "marker" + j in response.json().get("context", "")
                        for j in scopes
                        if j != k
                    ):
                        raise ValueError("foreign context")
        return samples

    with ThreadPoolExecutor(4) as pool:
        times = sum(pool.map(user, scopes), [])
    print(
        system, len(times), "HTTP requests, p95 ms", round(percentile(times, 0.95), 2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", required=True)
    parser.add_argument("--system", choices=["B0", "B2"], default="B0")
    args = parser.parse_args()
    print("B0", retrieval(dataset("visible") + dataset("holdout", args.holdout)))
    coverage()
    load(args.system)
