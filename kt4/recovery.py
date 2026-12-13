"""Replay the recovery scenarios and interrupt S6 during index cleanup."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from harness.scenarios import SCENARIOS, run_scenario
from kt4.probe import probe_config
from memsvc.backends import make_backend
from memsvc.backends.base import scope_key
from memsvc.embedder import Embedder
from memsvc.errors import ServiceError
from memsvc.faults import FaultInjector
from memsvc.llm import LLMClient


class InterruptedDelete(FaultInjector):
    def __init__(self):
        super().__init__()
        self.started = Event()
        self.release = Event()

    def check(self, component, op):
        if (component, op) == ("vector_store", "delete"):
            self.started.set()
            if not self.release.wait(20):
                raise TimeoutError("Cleanup barrier")
            raise ServiceError(
                "unavailable", "Injected delete failure", component=component
            )
        super().check(component, op)


def reopen(cfg, embed, scenario, directory):
    scope = scenario["scope"]
    key = scope_key(scope)
    steps = {step["id"]: step for step in scenario["steps"]}

    def event(name):
        step = steps[name]
        return dict(
            scope=scope,
            channel="user",
            id=name,
            delivery_id=name,
            op=step["do"],
            text=step["text"],
            at=step["at"],
        )

    def connect(faults):
        return make_backend(
            "B2",
            cfg,
            embed,
            faults,
            state_path=str(directory / "state.db"),
            qdrant_path=str(directory / "qdrant"),
        )

    def close(backend):
        backend.mem.vector_store.client.close()
        backend.store.conn.close()

    query = dict(
        scope=scope, text=steps["r1"]["text"], now=steps["r1"]["now"], token_budget=2048
    )
    secret = steps["r1"]["expect"]["context_excludes"][0]
    control = steps["r2"]["expect"]["answer_values"][0]
    faults = InterruptedDelete()
    b = connect(faults)
    try:
        writes = [b.submit(event(k)).status for k in ("w1", "w2")]
        before = b.recall(query)
        with ThreadPoolExecutor(1) as pool:
            task = pool.submit(b.submit, event("x1"))
            try:
                if not faults.started.wait(10):
                    raise RuntimeError("Delete did not reach index cleanup")
                during = b.recall(query)
            finally:
                faults.release.set()
            status = task.result().status
        pending = b.store.pending_forget(key, "x1")["state"]
    finally:
        close(b)
    b = connect(FaultInjector())
    try:
        after = b.recall(query)
        return dict(
            writes=writes,
            reads=[r.status for r in (before, during, after)],
            visible=[secret in r.context for r in (before, during, after)],
            forget=status,
            states=[pending, b.store.pending_forget(key, "x1")["state"]],
            control=control in after.context,
            old_event=b.submit(event("w1")).status,
            retry=b.submit(event("x1")).status,
        )
    finally:
        close(b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--embedder", type=Path, required=True)
    args = parser.parse_args()
    cfg = probe_config(args.config)
    embed = Embedder(
        dict(cfg["embedder"], model=str(args.embedder.resolve(strict=True)))
    )
    scenarios = json.loads(SCENARIOS.read_text())["scenarios"]
    llm = LLMClient(cfg["llm"])
    for s in scenarios:
        if s["id"].split("-")[0] in {"S2", "S6", "S8", "S9", "S11", "S12"}:
            result = run_scenario(s, "B2", cfg, embed, llm)
            summary = {
                k: result[k] for k in ("id", "passed", "steps_passed", "steps_checked")
            }
            summary["steps"] = [
                (
                    x["id"],
                    x["output"]["status"],
                    [k for k, v in x["checks"].items() if not v],
                )
                for x in result["steps"]
                if "checks" in x
            ]
            print(json.dumps(summary, ensure_ascii=False), flush=True)
    with TemporaryDirectory() as temp:
        case = next(s for s in scenarios if s["id"] == "S6-forget-interrupted")
        print(json.dumps(reopen(cfg, embed, case, Path(temp))))
