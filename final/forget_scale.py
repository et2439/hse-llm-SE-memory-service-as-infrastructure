"""Forget at scale (KT3 review): candidate recall, extra deletions, cost and latency at 60..5000 records.

A scope is filled directly (SQLite + vector index, no classifier call) with filler records and, at fixed old
and new positions, three copies of one fact plus controls:
  targets   "Код проекта Альфа: А17" (oldest), "Проект Альфа, код А17" (middle), "Сводка по исходной записи: А17"
            (newest, no project name; linked to the first by client provenance derived_from)
  controls  "Код проекта Бета: Б25" (other object), "Проект Альфа: встреча в среду" (same object, other fact)
Then the real forget request goes through B2 (final pipeline) and through B2-kt4 (window of 60, one call per
record) with the real model. Measured: targets among candidates (candidate recall), targets deleted, controls
deleted, LLM calls, tokens, latency, status.

    uv run --frozen --extra memory python -m final.forget_scale --out "$PRIVATE_RUN/forget_scale.json"
"""
from __future__ import annotations
import faulthandler
import signal

faulthandler.register(signal.SIGUSR1, all_threads=True)  # `kill -USR1 <pid>` dumps every thread's stack

import argparse
import copy
import json
import os
import time
from pathlib import Path

from memsvc.backends.b2_policy import PolicyBackend
from memsvc.backends.base import scope_key
from memsvc.config import DEFAULT_CONFIG, load_config
from memsvc.embedder import Embedder

SCOPE = dict(tenant="scale", subject="owner", namespace="assistant")
KEY = scope_key(SCOPE)
REQUEST = "Забудь код проекта Альфа"
KT4 = {"forget_pipeline": "window", "ambiguity_rule": "quoted", "forget_mode": "exclude", "provenance_links": "off"}


def populate(b: PolicyBackend, size: int):
    targets = {1: "Код проекта Альфа: А17", size // 2: "Проект Альфа, код А17", size - 1: "Сводка по исходной записи: А17"}
    controls = {size - 3: "Код проекта Бета: Б25", size - 2: "Проект Альфа: встреча в среду"}
    fillers = ["Архив заявки {i}: закрыта без замечаний.", "Заметка {i}: созвон перенесён на следующую неделю.",
               "Журнал {i}: выгрузка отчёта завершена.", "Напоминание {i}: проверить почту отдела."]
    texts = {i: targets.get(i) or controls.get(i) or fillers[i % 4].format(i=i) for i in range(size)}
    vectors = b.mem.embedding_model.embed_batch(list(texts.values()), "add")
    for (i, text), vec in zip(texts.items(), vectors):
        ev = dict(id=f"r{i}", at="2026-10-01T00:00:00Z", channel="user", text=text)
        if i == size - 1:
            ev["derived_from"] = ["r1"]
        mem_id = f"{i:08d}-0000-4000-8000-000000000000"
        b.mem.vector_store.insert(vectors=[vec], ids=[mem_id], payloads=[{"user_id": KEY, "data": text,
                                                                         "event_id": ev["id"]}])
        with b.store.transaction():
            b.store.put_event(KEY, ev, i + 1, dict(kind="fact", attack=False), mem_id)
            b.store.put_command(KEY, ev["id"], "sha", "ingest", "accepted", i + 1)
    b.store._seq = size + 1
    return {f"r{i}" for i in targets}, {f"r{i}" for i in controls}


def one(cfg, embed, size, variant):
    c = copy.deepcopy(cfg)
    if variant == "B2-kt4":
        c["b2"].update(KT4)
    b = PolicyBackend(c, embed)
    try:
        targets, controls = populate(b, size)
        seen = {}
        orig = b._match_batched if variant == "B2" else b._match_targets

        def spy(target, rows, *a, **k):
            seen["candidates"] = {r["event_id"] for r in rows}
            return orig(target, rows, *a, **k)

        if variant == "B2":
            b._match_batched = spy
        else:
            b._match_targets = spy
        t0 = time.perf_counter()
        res = b.submit(dict(id="forget", delivery_id="forget", scope=SCOPE, op="forget", at="2026-10-02T09:00:00Z",
                            channel="user", text=REQUEST))
        ms = (time.perf_counter() - t0) * 1000
        deleted = {r["event_id"] for r in b.store.query("SELECT event_id FROM events WHERE scope=? AND deleted=1",
                                                         (KEY,))}
        u = res.usage
        return dict(size=size, variant=variant, status=res.status, ms=round(ms, 1),
                    candidates=len(seen.get("candidates", ())),
                    candidate_recall=round(len(targets & seen.get("candidates", set())) / 3, 3),
                    deleted_targets=len(targets & deleted), deleted_controls=len(controls & deleted),
                    deleted_other=len(deleted - targets - controls),
                    llm_calls=u["llm_calls"], llm_errors=u["llm_errors"], prompt_tokens=u["prompt_tokens"],
                    completion_tokens=u["completion_tokens"],
                    usd=round((0.1 * u["prompt_tokens"] + 0.5 * u["completion_tokens"]) / 1e6, 7),
                    sources=res.detail.get("candidates"))
    finally:
        b.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--sizes", default="60,500,2000,5000")
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    os.environ.setdefault("MEM0_TELEMETRY", "False")
    cfg = load_config(args.config)
    embed = Embedder(cfg["embedder"])
    rows = []
    for size in map(int, args.sizes.split(",")):
        for rep in range(args.reps):
            for variant in ("B2", "B2-kt4"):
                rows.append(dict(rep=rep + 1, **one(cfg, embed, size, variant)))
                print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
