"""Retrieval-only B0, end-to-end ASGI load and forget candidate coverage."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from urllib.request import urlopen

from fastapi.testclient import TestClient
from eval.common import system_input
from kt4.api import create_app
from kt4.report import dataset, percentile, sources
from memsvc.backends import make_backend
from memsvc.backends.base import scope_key
from memsvc.config import KT3_CONFIG, load_config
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


def coverage(backend=None):
    store = backend.store if backend is not None else StateStore()
    scope = dict(tenant="test", subject="forget", namespace="scale")
    key = scope_key(scope)
    targets = {1, 900, 1999}
    size = 2000
    for i in range(size):
        store.put_event(
            key,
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

    def measure(limit):
        start = time.perf_counter()
        rows = store.live_events(key, limit)
        elapsed = (time.perf_counter() - start) * 1000
        hits = len(targets.intersection(int(r["event_id"]) for r in rows))
        return dict(
            candidates=len(rows),
            hits=hits,
            recall=hits / len(targets),
            selection_ms=elapsed,
        )

    result = dict(records=size, targets=len(targets))
    result.update(measure(load_config(KT3_CONFIG)["b2"]["max_forget_candidates"]))
    result["full_scan"] = measure(size)
    if backend is None:
        store.conn.close()
    else:
        op = backend.submit(
            dict(
                id="forget",
                delivery_id="forget",
                scope=scope,
                op="forget",
                channel="user",
                at="2026-10-02T09:00:00Z",
                text="Забудь код Альфа",
            )
        )
        usage = op.usage
        result.update(
            status=op.status,
            latency_ms=1000 * op.latency_s,
            deleted_targets=sum(store.tombstoned(key, str(i)) for i in targets),
            calls=usage["llm_calls"],
            errors=usage["llm_errors"],
            input_tokens=usage["prompt_tokens"],
            output_tokens=usage["completion_tokens"],
            usd_equivalent=(
                0.1 * usage["prompt_tokens"] + 0.5 * usage["completion_tokens"]
            )
            / 1e6,
        )
    return result


def load(system, cfg, embed):
    scopes = {
        str(i): dict(tenant="test", subject=str(i), namespace="load") for i in range(4)
    }
    grants = {hashlib.sha256(k.encode()).hexdigest(): v for k, v in scopes.items()}
    app = create_app(grants, lambda key: make_backend(system, cfg, embed))

    ready = Barrier(len(scopes), timeout=30)

    def user(k):
        samples = []
        with TestClient(app, headers={"Authorization": "Bearer " + k}) as client:
            ready.wait()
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
                    elapsed = (time.perf_counter() - start) * 1000
                    data = response.json()
                    success = response.status_code == 200 and data.get("status") == (
                        "ok" if path == "recall" else "accepted"
                    )
                    samples.append(
                        dict(
                            path=path,
                            ms=elapsed,
                            ok=success,
                            warning=bool(data.get("warnings")),
                            own=path == "recall"
                            and "marker" + k in data.get("context", ""),
                        )
                    )
                    if any(
                        "marker" + j in data.get("context", "")
                        for j in scopes
                        if j != k
                    ):
                        raise ValueError("foreign context")
        return samples

    with ThreadPoolExecutor(len(scopes)) as pool:
        samples = [x for batch in pool.map(user, scopes) for x in batch]
    result = {"system": system, "clients": len(scopes)}
    for path in ("events", "recall"):
        batch = [item for item in samples if item["path"] == path]
        times = [item["ms"] for item in batch]
        result[path] = dict(
            requests=len(times),
            errors=sum(not item["ok"] for item in batch),
            warnings=sum(item["warning"] for item in batch),
            p50_ms=percentile(times, 0.5),
            p95_ms=percentile(times, 0.95),
        )
    result["recall"]["own_marker_hits"] = sum(item["own"] for item in samples)
    return result


def probe_config(path):
    cfg = load_config(KT3_CONFIG)
    if path is not None:
        saved = json.loads(path.read_text())
        llm = saved["llm"]
        if (
            saved.get("_sha256") != cfg["_sha256"]
            or saved.get("pilot")
            or saved.get("config_version") != "kt4-ollama-1"
            or llm["base_url"] != "http://127.0.0.1:11439/v1"
            or llm["served_model_name"] != "qwen2.5:3b"
        ):
            raise ValueError("Expected the local full Ollama run")
        with urlopen("http://127.0.0.1:11439/api/tags", timeout=10) as response:
            if not any(
                m["name"] == llm["served_model_name"] and m["digest"] == llm["digest"]
                for m in json.load(response)["models"]
            ):
                raise ValueError("Model digest mismatch")
        cfg["llm"].update(
            {
                k: llm[k]
                for k in (
                    "base_url",
                    "served_model_name",
                    "model",
                    "server",
                    "timeout_s",
                )
            }
        )
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--holdout", help="Include the private split in the B0 retrieval check only"
    )
    parser.add_argument("--system", choices=["B0", "B2"], default="B0")
    parser.add_argument("--ollama-config", type=Path)
    parser.add_argument("--embedder", type=Path)
    args = parser.parse_args()
    cases = dataset("visible")
    if args.holdout:
        cases += dataset("holdout", args.holdout)
    cfg = probe_config(args.ollama_config)
    if args.embedder:
        cfg["embedder"]["model"] = str(args.embedder.resolve(strict=True))
    embed = Embedder(cfg["embedder"]) if args.system == "B2" else None
    backend = make_backend("B2", cfg, embed) if embed else None
    print(
        json.dumps(
            dict(
                b0_retrieval=retrieval(cases),
                forget=coverage(backend),
                asgi=load(args.system, cfg, embed),
            ),
            indent=2,
        )
    )
