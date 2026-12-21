"""Offline checks for load accounting, isolated selection and recovery."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from kt4.forget_test import KEY, SCOPE, populate, propose, select
from kt4.load_test import measure
from memsvc.backends import make_backend
from memsvc.backends.b2_policy import PolicyBackend
from memsvc.config import KT3_CONFIG, load_config
from memsvc.faults import FaultInjector
from memsvc.state import StateStore


class Measurements(unittest.TestCase):
    def test_trace_accounting(self):
        result = measure(lambda key: make_backend("B0", {}, None), 2)
        self.assertEqual(result["traces"], 40)
        self.assertIn(result["peak"], [1, 2])
        self.assertEqual(result["own_hits"], 20)
        for key in ("ingest", "recall"):
            self.assertEqual(result[key]["errors"], 0)
            self.assertLessEqual(result[key]["p50_ms"], result[key]["p95_ms"])

    def test_linked_copy_and_independent_control(self):
        for size in (60, 500, 2000, 5000):
            with self.subTest(size=size):
                store = StateStore()
                self.addCleanup(store.conn.close)
                gold, links = populate(store, size)
                rows = store.live_events(KEY, size)
                self.assertEqual(
                    len(gold.intersection(r["event_id"] for r in rows[:60])),
                    3 if size == 60 else 1,
                )
                direct = select(rows, "Альфа", {})
                self.assertEqual(len(gold.intersection(direct)), 2)
                candidates = select(rows, "Альфа", links)
                self.assertTrue(gold.issubset(candidates))
                self.assertEqual(set(candidates) - gold, {str(size - 2)})
                self.assertEqual(select(rows, "Гамма", links), {})
                llm = Mock()
                llm.chat_json.return_value = {"ids": ["outside"]}
                with self.assertRaises(ValueError):
                    propose(llm, candidates, links)


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name) / "state.db")
        self.event = dict(
            id="source",
            delivery_id="d",
            scope=SCOPE,
            op="ingest",
            at="2026-10-01T00:00:00Z",
            channel="user",
            text="Код Альфа",
        )
        self.query = dict(
            scope=SCOPE, text="Код?", now=self.event["at"], token_budget=128
        )

    def test_reopen_after_interrupted_cleanup(self):
        store = StateStore(self.path)
        with store.transaction():
            store.put_event(
                KEY, self.event, 1, dict(kind="fact", attack=False), "vector"
            )
            store.mark_deleted(KEY, ["source"], "f")
            store.put_forget(KEY, "f", "Код Альфа", ["source"], "pending")
            store.put_command(KEY, "f", "sha", "forget", "pending", 2)
        store.conn.close()
        with (
            patch("memsvc.backends.b2_policy.make_mem0") as index,
            patch("memsvc.backends.b2_policy.LLMClient"),
        ):
            index.return_value.delete.side_effect = [RuntimeError(), None]
            index.return_value.search.return_value = {"results": [{"id": "vector"}]}
            for expected in ("pending", "done"):
                backend = PolicyBackend(load_config(KT3_CONFIG), None, state_path=self.path)
                try:
                    self.assertEqual(
                        backend.store.pending_forget(KEY, "f")["state"], expected
                    )
                    result = backend.recall(self.query)
                    self.assertEqual(result.status, "ok")
                    self.assertNotIn("Альфа", result.context)
                    self.assertEqual(backend.submit(self.event).status, "suppressed")
                finally:
                    backend.store.conn.close()
            self.assertEqual(index.return_value.delete.call_count, 2)

    def test_deadline_and_embedder_fault(self):
        cfg = load_config(KT3_CONFIG)
        errors = FaultInjector([dict(component="llm", error="deadline_exceeded")])
        with patch("memsvc.backends.b2_policy.make_mem0"):
            backend = PolicyBackend(cfg, None, errors)
            self.addCleanup(backend.store.conn.close)
            backend.mem.add.return_value = {"results": [{"id": "v"}]}
            result = backend.submit(self.event)
            self.assertEqual(result.status, "accepted")
            self.assertEqual(result.warnings[0]["kind"], "degraded_classification")
            self.assertEqual(result.usage["llm_errors"], 2)
            errors.rules = [dict(component="embedder", error="unavailable")]
            backend.mem.search.side_effect = lambda *a, **kw: errors.check(
                "embedder", "search"
            )
            result = backend.recall(self.query)
            self.assertEqual(result.status, "unavailable")
            self.assertEqual(result.context, "")
