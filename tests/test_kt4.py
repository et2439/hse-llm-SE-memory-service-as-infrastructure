import json
from kt4.finalize import audit, spread
import hashlib
import tempfile
from kt4.replay import replay
import unittest
from pathlib import Path
from unittest.mock import Mock

from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from eval.common import read_jsonl
from kt4.api import create_app
from kt4.report import dataset, summary
from kt4.run import oracle, run
from memsvc.backends.b0_log import LogSuffixBackend
from memsvc.config import KT3_CONFIG, load_config


class Evaluation(unittest.TestCase):
    def test_scopes(self):
        scope = {"tenant": "a", "subject": "b", "namespace": "c"}
        factory = Mock(return_value=LogSuffixBackend())
        client = TestClient(
            create_app({hashlib.sha256(b"test").hexdigest(): scope}, factory)
        )
        self.assertEqual(client.post("/v1/events", json={}).status_code, 401)
        client.headers.update({"Authorization": "Bearer test"})
        for op in ("ingest", "forget", "recall"):
            path = "/v1/recall" if op == "recall" else "/v1/events"
            response = client.post(
                path, json={"scope": dict(scope, subject="x"), "op": op}
            )
            self.assertEqual(response.status_code, 403)
        factory.assert_not_called()
        query = dict(
            scope=scope, text="?", now="2026-10-05T00:00:00Z", token_budget=128
        )
        self.assertEqual(client.post("/v1/recall", json=query).status_code, 200)

    def test_archive(self):
        files = list(Path("results/runs").glob("*/stories.jsonl"))
        self.assertTrue(files)
        for f in files:
            rows = read_jsonl(f)
            cases = dataset(f.parent.name.split("_")[-2])
            summary(rows, cases)
            rows[0]["questions"][0]["score"]["passed"] ^= True
            with self.assertRaises(ValueError):
                summary(rows, cases)

    def test_spans(self):
        provider = TracerProvider()
        sink = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(sink))
        cfg = load_config(KT3_CONFIG)
        cfg["prompt_hash"] = "test"
        llm = Mock(model="fixture", cfg=cfg["llm"])
        llm.chat_json.return_value = dict(
            status="unknown", facts=[], answer_text="", conflict_source_ids=[]
        )
        tokenizer = Mock()
        tokenizer.encode.return_value = [1]
        case = dataset("visible")[0]
        self.assertNotIn("[e2 |", oracle(case["events"], case["checks"][0]))
        for system in ("B0", "oracle"):
            sink.clear()
            row = run(
                case, system, cfg, None, llm, provider.get_tracer("test"), tokenizer
            )
            summary([row], [case])
            tid = int(row["questions"][0]["trace_id"], 16)
            spans = [s for s in sink.get_finished_spans() if s.context.trace_id == tid]
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "spans.jsonl"
                path.write_text("".join(s.to_json(indent=None) + "\n" for s in spans))
                self.assertEqual(
                    replay(path, format(tid, "032x"), [case])["status"], "unknown"
                )
            self.assertEqual([s.name for s in spans], ["recall", "answer", "query"])
            self.assertTrue(
                all(s.parent.span_id == spans[-1].context.span_id for s in spans[:-1])
            )

            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                (folder / "stories.jsonl").write_text(json.dumps(row) + "\n")
                path = folder / "spans.jsonl"
                lines = [
                    s.to_json(indent=None) + "\n" for s in sink.get_finished_spans()
                ]
                path.write_text("".join(lines))
                self.assertEqual(audit(folder, [case], system)[0], [row])
                for broken in (lines[:-1], lines + lines[:1]):
                    path.write_text("".join(broken))
                    with self.assertRaises(ValueError):
                        audit(folder, [case], system)

    def test_repeats(self):
        self.assertEqual(spread([2, 4, 3]), {"mean": 3, "min": 2, "max": 4})
        with self.assertRaises(ValueError):
            spread([1, 2])
