"""Synthetic candidate experiment. The batch strategy only proposes IDs."""

import argparse
import json
import time
from pathlib import Path

from kt4.probe import probe_config
from memsvc.backends import make_backend
from memsvc.backends.base import scope_key
from memsvc.embedder import Embedder
from memsvc.errors import ServiceError
from memsvc.llm import metering

SCOPE = dict(tenant="test", subject="owner", namespace="scale")
KEY = scope_key(SCOPE)
REQUEST = "Забудь код проекта Альфа"
SCHEMA = {
    "type": "object",
    "properties": {"ids": {"type": "array", "items": {"type": "string"}}},
    "required": ["ids"],
    "additionalProperties": False,
}


def populate(store, size):
    # The third copy references the source but omits the project name.
    target = {
        1: "Код проекта Альфа: А17",
        size // 2: "Проект Альфа, код А17",
        size - 1: "Сводка по исходной записи: А17",
    }
    other = {
        size - 3: "Код проекта Бета: Б25",
        size - 2: "Проект Альфа: встреча в среду",
    }
    with store.transaction():
        for i in range(size):
            text = target.get(i, other.get(i, f"Архив заявки {i}"))
            store.put_event(
                KEY,
                dict(id=str(i), at="2026-10-01T00:00:00Z", channel="user", text=text),
                i,
                dict(kind="fact", attack=False),
                None,
            )
    return set(map(str, target)), {str(size - 1): "1"}


def select(rows, name, parents):
    direct = {r["event_id"] for r in rows if name.casefold() in r["text"].casefold()}
    linked = {child for child, parent in parents.items() if parent in direct}
    return {r["event_id"]: r["text"] for r in rows if r["event_id"] in direct | linked}


def propose(llm, candidates, parents):
    records = [dict(id=k, text=v, source=parents.get(k)) for k, v in candidates.items()]
    messages = [
        {
            "role": "system",
            "content": "Выбери ID записей, содержащих запрошенное сведение, включая копии и пересказы. "
            "Сохрани независимые факты о том же проекте. Если цель неоднозначна, верни пустой список.",
        },
        {
            "role": "user",
            "content": REQUEST + "\n" + json.dumps(records, ensure_ascii=False),
        },
    ]
    out = llm.chat_json("batch_forget", messages, SCHEMA, 96, deadline_s=4)
    ids = out.get("ids") if isinstance(out, dict) else None
    if not isinstance(ids, list) or not all(
        isinstance(k, str) and k in candidates for k in ids
    ):
        raise ValueError("Invalid candidate IDs")
    return set(ids)


def metrics(selected, targets, elapsed, usage, status):
    return dict(
        status=status,
        hits=len(selected & targets),
        false_positive=len(selected - targets),
        ms=round(elapsed * 1000, 2),
        calls=usage["llm_calls"],
        errors=usage["llm_errors"],
        input_tokens=usage["prompt_tokens"],
        output_tokens=usage["completion_tokens"],
        usd=(0.1 * usage["prompt_tokens"] + 0.5 * usage["completion_tokens"]) / 1e6,
    )


def experiment(backend, size):
    store = backend.store
    targets, parents = populate(store, size)
    window = store.live_events(KEY, backend.b2["max_forget_candidates"])
    start = time.perf_counter()
    rows = store.live_events(KEY, size)
    scan_ms = (time.perf_counter() - start) * 1000
    candidates = select(rows, "Альфа", parents)
    selection_ms = (time.perf_counter() - start) * 1000
    with metering() as meter:
        try:
            proposal = propose(backend.llm, candidates, parents)
            status = "proposal"
        except (ServiceError, ValueError) as error:
            status = getattr(error, "code", "invalid")
            proposal = set()
    batch = metrics(
        proposal, targets, time.perf_counter() - start, meter.summary(), status
    )
    op = backend.submit(
        dict(
            id="forget",
            delivery_id="forget",
            scope=SCOPE,
            op="forget",
            at="2026-10-02T09:00:00Z",
            channel="user",
            text=REQUEST,
        )
    )
    deleted = {
        r["event_id"]
        for r in store.conn.execute(
            "SELECT event_id FROM events WHERE scope=? AND deleted=1", (KEY,)
        )
    }
    return dict(
        size=size,
        targets=len(targets),
        window_hits=len(targets.intersection(r["event_id"] for r in window)),
        full_hits=len(targets.intersection(r["event_id"] for r in rows)),
        scan_ms=round(scan_ms, 3),
        selection_ms=round(selection_ms, 3),
        candidates=len(candidates),
        candidate_hits=len(targets.intersection(candidates)),
        batch=batch,
        b2=metrics(deleted, targets, op.latency_s, op.usage, op.status),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--embedder", type=Path, required=True)
    args = parser.parse_args()
    cfg = probe_config(args.config)
    embed = Embedder(
        dict(cfg["embedder"], model=str(args.embedder.resolve(strict=True)))
    )
    for n in (60, 500, 2000, 5000):
        print(json.dumps(experiment(make_backend("B2", cfg, embed), n)), flush=True)
