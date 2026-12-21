import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kt4.finalize import check_meter, compare, evidence, vs_oracle
from kt4.probe import coverage, load, probe_config
from memsvc.backends.b2_policy import PolicyBackend
from memsvc.backends.base import scope_key
from memsvc.config import KT3_CONFIG, load_config


class Statistics(unittest.TestCase):
    @staticmethod
    def rep(success):
        # Four correlated variants per family, two families in the first class.
        return {
            "stories": [
                dict(
                    id=str(i),
                    category="a" if i < 8 else "b",
                    family_id=str(i // 4),
                    passed=success and i >= 8,
                )
                for i in range(12)
            ]
        }

    def test_paired_macro_averages_repeats_before_resampling(self):
        result = compare(
            {
                "B0": [self.rep(False)] * 3,
                "B2": [self.rep(True), self.rep(False), self.rep(True)],
            }
        )
        self.assertAlmostEqual(result["macro"]["B2"], 1 / 3)
        pair = result["paired"]["B2_vs_B0"]
        self.assertEqual((pair["diff"], pair["low"], pair["high"]), (0.3333,) * 3)
        self.assertEqual(
            (pair["families"], pair["seed"], pair["resamples"]), (3, 2439, 10000)
        )

    def test_reject_partial_or_misaligned_pairs(self):
        for change in ("drop", "duplicate", "family"):
            bad = self.rep(True)
            if change == "drop":
                bad["stories"].pop()
            elif change == "duplicate":
                bad["stories"][0] = bad["stories"][1]
            else:
                bad["stories"][0]["family_id"] = "other"
            with self.assertRaises(ValueError):
                compare(
                    {
                        "B0": [self.rep(False)] * 3,
                        "B2": [self.rep(True), bad, self.rep(True)],
                    }
                )

    def test_missing_source_and_oracle_are_distinct(self):
        exp = dict(required_facts=[dict(source_ids=["a", "b"])], conflict_source_ids=[])
        q = dict(
            score=dict(passed=False, leak_context=[]),
            recall=dict(error=None, items=[dict(event_id="b")]),
        )
        self.assertEqual(evidence(q, exp), "other_failure")
        exp["conflict_source_ids"] = ["a", "b"]
        self.assertEqual(evidence(q, exp), "missing_source_id")
        counts = vs_oracle(
            {
                1: {"B2": evidence(q, exp), "oracle": "passed"},
                2: {"B2": evidence(q, exp), "oracle": "other_failure"},
            }
        )
        self.assertEqual(
            counts["B2"]["missing_source_id"], {"oracle_passed": 1, "oracle_failed": 1}
        )

    def test_span_cost_and_usage(self):
        attrs = {
            "tokens.input": 10,
            "tokens.output": 2,
            "cost.usd_equivalent": 2e-6,
            "record": json.dumps(
                {"usage": {"prompt_tokens": 10, "completion_tokens": 2}}
            ),
        }
        span = {"name": "answer", "attributes": attrs}
        check_meter(span)
        for key in ("tokens.input", "tokens.output", "cost.usd_equivalent"):
            with self.assertRaises(ValueError):
                check_meter(dict(span, attributes={**attrs, key: 0}))


class Forget(unittest.TestCase):
    def setUp(self):
        with (
            patch("memsvc.backends.b2_policy.make_mem0"),
            patch("memsvc.backends.b2_policy.LLMClient"),
        ):
            self.backend = PolicyBackend(load_config(KT3_CONFIG), None)
        self.store = self.backend.store
        self.addCleanup(self.store.conn.close)
        self.scope = dict(tenant="test", subject="one", namespace="test")
        self.key = scope_key(self.scope)
        self.event = dict(
            scope=self.scope,
            id="source",
            delivery_id="d",
            channel="user",
            op="ingest",
            at="2026-10-01T00:00:00Z",
            text="Код Альфа",
        )
        self.backend.llm.chat_json.side_effect = lambda name, *a, **kw: (
            dict(target="код Альфа", ambiguous=False)
            if name == "resolve_forget"
            else dict(contains=False)
        )

    def test_window_and_full_scan_before_forget(self):
        result = coverage()
        self.assertEqual((result["records"], result["targets"]), (2000, 3))
        for sample, count, hits in ((result, 60, 1), (result["full_scan"], 2000, 3)):
            with self.subTest(candidates=count):
                self.assertEqual(sample["candidates"], count)
                self.assertEqual(sample["hits"], hits)
                self.assertEqual(sample["recall"], hits / 3)
                self.assertGreaterEqual(sample["selection_ms"], 0)

    def test_candidate_limit_misses_old_copies(self):
        result = coverage(self.backend)
        self.assertEqual(result["candidates"], 60)
        self.assertEqual(result["recall"], 1 / 3)
        self.assertEqual(result["full_scan"]["hits"], 3)
        self.assertEqual(result["deleted_targets"], 1)

    def test_pending_delete_hides_text_then_retries_cleanup(self):
        with self.store.transaction():
            self.store.put_event(
                self.key, self.event, 1, dict(kind="fact", attack=False), "vector"
            )
        self.backend.mem.delete.side_effect = [RuntimeError(), None]
        self.backend.mem.search.return_value = {"results": [{"id": "vector"}]}
        forget = dict(
            self.event,
            id="forget",
            delivery_id="f",
            op="forget",
            text="Забудь код Альфа",
        )
        self.assertEqual(self.backend.submit(forget).status, "unavailable")
        self.assertTrue(self.store.tombstoned(self.key, "source"))
        query = dict(
            scope=self.scope, text="Код?", now=self.event["at"], token_budget=128
        )
        result = self.backend.recall(query)
        self.assertEqual(result.status, "ok")
        self.assertNotIn("Альфа", result.context)
        self.assertEqual(
            self.store.pending_forget(self.key, "forget")["state"], "pending"
        )
        retry = self.backend.submit(forget)
        self.assertEqual(retry.status, "accepted")
        self.assertTrue(retry.detail["resumed"])
        row = self.store.events_by_ids(self.key, ["source"])["source"]
        self.assertIsNone(row["mem_id"])
        self.assertEqual(row["text"], self.event["text"])
        self.assertEqual(self.backend.submit(self.event).status, "suppressed")
        self.assertEqual(self.backend.submit(forget).status, "duplicate")


class Service(unittest.TestCase):
    def test_concurrent_scopes(self):
        result = load("B0", load_config(KT3_CONFIG), None)
        for path in ("events", "recall"):
            self.assertEqual(result[path]["requests"], 40)
            self.assertEqual(result[path]["errors"], 0)
            self.assertGreaterEqual(result[path]["p95_ms"], result[path]["p50_ms"])

        self.assertEqual(result["recall"]["own_marker_hits"], 40)

    def test_local_probe_pins_model(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("kt4.probe.urlopen") as request,
        ):
            p = Path(tmp) / "config.json"
            cfg = load_config(KT3_CONFIG)
            cfg["config_version"] = "kt4-ollama-1"
            cfg["llm"].update(
                server="ollama",
                base_url="http://127.0.0.1:11439/v1",
                model="qwen2.5:3b",
                served_model_name="qwen2.5:3b",
                digest="expected",
                timeout_s=120,
            )
            p.write_text(json.dumps(cfg))
            for digest in ("wrong", "expected"):
                data = {"models": [dict(name="qwen2.5:3b", digest=digest)]}
                request.return_value = io.StringIO(json.dumps(data))
                if digest == "wrong":
                    with self.assertRaises(ValueError):
                        probe_config(p)
                else:
                    self.assertEqual(
                        probe_config(p)["llm"]["base_url"], cfg["llm"]["base_url"]
                    )

    def test_reject_external_endpoint_before_network(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("kt4.probe.urlopen") as request,
        ):
            p = Path(tmp) / "config.json"
            cfg = load_config(KT3_CONFIG)
            cfg["config_version"] = "kt4-ollama-1"
            cfg["llm"]["base_url"] = "https://example.org"
            p.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                probe_config(p)
            request.assert_not_called()
