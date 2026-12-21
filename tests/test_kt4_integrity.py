import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from kt4.api import create_app
from kt4.finalize import audit, collect
from kt4.report import dashboard, dataset, percentile, summary
from kt4.run import run
from memsvc.backends.b0_log import LogSuffixBackend
from memsvc.config import KT3_CONFIG, load_config


class Integrity(unittest.TestCase):
    def setUp(self):
        self.case = dataset("visible")[0]
        self.provider = TracerProvider()
        self.sink = InMemorySpanExporter()
        self.provider.add_span_processor(SimpleSpanProcessor(self.sink))
        self.addCleanup(self.provider.shutdown)
        cfg = load_config(KT3_CONFIG)
        cfg["prompt_hash"] = "test"
        llm = Mock(model="fixture", cfg=cfg["llm"])
        llm.chat_json.return_value = dict(
            status="unknown", facts=[], answer_text="", conflict_source_ids=[]
        )
        tokenizer = Mock()
        tokenizer.encode.return_value = [1]
        self.row = run(
            self.case, "B0", cfg, None, llm, self.provider.get_tracer("test"), tokenizer
        )
        self.spans = [json.loads(s.to_json()) for s in self.sink.get_finished_spans()]

    def reject(self):
        with patch("kt4.finalize.read_jsonl", side_effect=[[self.row], self.spans]):
            with self.assertRaises(ValueError):
                audit(Path("B0_visible_r1"), [self.case], "B0")

    def test_missing_operation_and_trace(self):
        tid = self.row["ops"].pop(0)["trace_id"]
        self.spans = [s for s in self.spans if s["context"]["trace_id"] != "0x" + tid]
        self.reject()

    def test_reordered_operations(self):
        self.assertGreater(len(self.row["ops"]), 1)
        self.row["ops"].reverse()
        self.reject()

    def test_altered_event(self):
        span = next(s for s in self.spans if s["name"] == "memory.submit")
        data = json.loads(span["attributes"]["record"])
        data["input"]["id"] = "wrong"
        span["attributes"]["record"] = json.dumps(data)
        self.reject()

    def test_altered_latency(self):
        self.row["ops"][0]["latency_s"] += 1
        self.reject()

    def test_altered_usage(self):
        self.row["questions"][0]["answer_usage"]["prompt_tokens"] += 1
        self.reject()

    def test_security_score(self):
        self.row["security"]["unexpected"] = True
        self.reject()

    def test_filter_metrics(self):
        metrics = summary([self.row], [self.case])
        self.assertIsNone(metrics["Отсеяно по TTL, кандидатов"])
        self.row["questions"][0]["recall"]["items"].append(
            {"dropped": {"expired": 3, "deleted": 1}}
        )
        filtered = summary([self.row], [self.case])
        self.assertEqual(filtered["Отсеяно по TTL, кандидатов"], 3)
        self.assertEqual(filtered["Отсеяно после удаления, кандидатов"], 1)
        self.assertEqual(filtered["Усечения"], metrics["Усечения"])

    def test_repeat_aggregation(self):
        def fake_audit(folder, cases, system):
            row = copy.deepcopy(self.row)
            for item in row["ops"] + row["questions"]:
                item["trace_id"] += folder.name
            row["passed"] = folder.name.endswith("r1")
            return [row], {}

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("kt4.finalize.SIZES", {"visible": 1, "holdout": 1, "supplement": 1}),
            patch("kt4.finalize.SYSTEMS", ("B0",)),
            patch("kt4.finalize.dataset", return_value=[self.case]),
            patch("kt4.finalize.audit", side_effect=fake_audit) as reader,
            patch(
                "kt4.finalize.summary",
                side_effect=lambda rows, cases: {
                    "Успех, %": 100 * sum(r["passed"] for r in rows) / len(rows),
                    "count": len(rows),
                },
            ),
        ):
            for split in ("visible", "holdout", "supplement"):
                for i in range(1, 4):
                    folder = Path(tmp) / f"B0_{split}_r{i}"
                    folder.mkdir()
                    for name in ("stories.jsonl", "spans.jsonl"):
                        (folder / name).touch()
            result = collect(Path(tmp), None)["full"]["B0"]
            self.assertAlmostEqual(result["Успех, %"]["mean"], 100 / 3)
            self.assertEqual(result["count"]["max"], 2)
            reader.side_effect = lambda *args: ([self.row], {})
            with self.assertRaisesRegex(ValueError, "reused trace"):
                collect(Path(tmp), None)

    def test_duplicate_question(self):
        self.row["questions"] *= 2
        self.reject()


class Reporting(unittest.TestCase):
    def test_dashboard_comparison(self):
        page = dashboard(
            {"<run>": {"Успех, %": 10}},
            {"B0": {"Успех, %": {"mean": 10, "min": 9, "max": 11}}},
        )
        self.assertIn("10 [9…11]", page)
        self.assertIn("&lt;run&gt;", page)
        self.assertNotIn("<run>", page)
        self.assertIn("<td>—</td>", page)

    def test_nearest_rank(self):
        xs = list(range(20, 0, -1))
        self.assertEqual(percentile(xs, 0.5), 10)
        self.assertEqual(percentile(xs, 0.95), 19)
        self.assertIsNone(percentile([], 0.95))

    def test_incomplete_run(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("kt4.finalize.SIZES", {"visible": 120}),
        ):
            with self.assertRaisesRegex(ValueError, "Incomplete run"):
                collect(Path(tmp), None)

    def test_public_log_allowlist(self):
        scope = dict(
            tenant="tenant-secret", subject="private-subject", namespace="test"
        )
        token = "private-token"
        client = TestClient(
            create_app(
                {hashlib.sha256(token.encode()).hexdigest(): scope},
                lambda _: LogSuffixBackend(),
            )
        )
        with self.assertLogs("uvicorn.error", level="INFO") as logs:
            response = client.post(
                "/v1/recall",
                headers={"Authorization": "Bearer " + token},
                json=dict(
                    scope=scope,
                    text="private-message",
                    now="2026-10-05T00:00:00Z",
                    token_budget=128,
                ),
            )
        self.assertEqual(response.status_code, 200)
        (record,) = logs.records
        fields = json.loads(record.getMessage())
        self.assertEqual(set(fields), {"trace_id", "operation", "status", "elapsed_ms", "setup_wait_ms"})
        self.assertEqual(fields["trace_id"], response.headers["X-Trace-ID"])
        for secret in (token, scope["tenant"], scope["subject"], "private-message"):
            self.assertNotIn(secret, record.getMessage())
