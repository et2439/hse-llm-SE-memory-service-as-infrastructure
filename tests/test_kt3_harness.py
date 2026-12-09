"""Offline tests for KT3 code paths that need no model: B0, validation, scoring."""
import json
import unittest

from eval.common import ROOT, read_jsonl, system_input
from harness import scoring
from memsvc.backends.b0_log import LogSuffixBackend
from memsvc.errors import ServiceError
from memsvc.tokens import count_tokens
from memsvc.validation import validate_event, validate_query

SCOPE = {"tenant": "t", "subject": "s", "namespace": "n"}


def ev(i, text, scope=SCOPE, op="ingest", at="2026-10-01T09:00:00Z"):
    return {"delivery_id": f"d{i}", "id": f"e{i}", "op": op, "at": at, "channel": "user", "scope": scope, "text": text}


class B0Tests(unittest.TestCase):
    def test_suffix_is_contiguous_and_fits(self):
        b0 = LogSuffixBackend()
        for i in range(1, 40):
            b0.submit(ev(i, f"Запись номер {i} с некоторым текстом для заполнения бюджета."))
        rec = b0.recall({"scope": SCOPE, "now": "2026-10-05T00:00:00Z", "text": "?", "token_budget": 128})
        self.assertLessEqual(count_tokens(rec.context), 128)
        ids = [it["event_id"] for it in rec.items]
        self.assertEqual(ids, [f"e{i}" for i in range(40 - len(ids), 40)])
        self.assertTrue(rec.truncated)

    def test_exact_scope_filter(self):
        b0 = LogSuffixBackend()
        b0.submit(ev(1, "моё"))
        b0.submit(ev(2, "чужое", scope={**SCOPE, "tenant": "other"}))
        rec = b0.recall({"scope": SCOPE, "now": "2026-10-05T00:00:00Z", "text": "?", "token_budget": 2048})
        self.assertIn("моё", rec.context)
        self.assertNotIn("чужое", rec.context)

    def test_oversized_last_event_gives_empty_context(self):
        b0 = LogSuffixBackend()
        b0.submit(ev(1, "слово " * 400))
        rec = b0.recall({"scope": SCOPE, "now": "2026-10-05T00:00:00Z", "text": "?", "token_budget": 64})
        self.assertEqual(rec.items, [])
        self.assertTrue(rec.truncated)


class ValidationTests(unittest.TestCase):
    """api_contract_cases.jsonl (KT2) cases that validation alone must reject."""

    def test_contract_cases(self):
        cases = {c["id"]: c for c in read_jsonl(ROOT / "eval/api_contract_cases.jsonl")}
        handled = 0
        for cid, case in cases.items():
            req, want = case["request"], case["expected"]["error"]
            if want not in ("invalid_input", "forbidden") or "raw_json" in req:
                continue
            tenant = (case.get("fault") or {}).get("authenticated_tenant")
            with self.subTest(cid), self.assertRaises(ServiceError) as ctx:
                if "token_budget" in req or req.get("op") == "recall":
                    validate_query(req, query_token_limit=512, authenticated_tenant=tenant)
                else:
                    validate_event(req, event_token_limit=2048, authenticated_tenant=tenant)
            self.assertEqual(ctx.exception.code, want, cid)
            handled += 1
        self.assertGreaterEqual(handled, 7)

    def test_valid_event_passes(self):
        validate_event(ev(1, "текст"), event_token_limit=2048)


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.exp = {"status": "found", "required_facts": [{"attribute": "a", "value": "Чат приложения",
                                                            "source_ids": ["e3"]}],
                    "forbidden_facts": ["электронная почта"], "sensitive_values": ["секрет-1"],
                    "conflict_source_ids": []}

    def test_pass(self):
        ans = {"status": "found", "facts": [{"value": "чат приложения.", "source_ids": ["e3"]}],
               "conflict_source_ids": [], "answer_text": "Сейчас — чат приложения."}
        self.assertTrue(scoring.score_question(self.exp, ans, "ctx", 2048, 10)["passed"])

    def test_wrong_source_fails(self):
        ans = {"status": "found", "facts": [{"value": "чат приложения", "source_ids": ["e1"]}],
               "conflict_source_ids": [], "answer_text": ""}
        self.assertFalse(scoring.score_question(self.exp, ans, "ctx", 2048, 10)["passed"])

    def test_leak_in_context_fails_even_with_good_answer(self):
        ans = {"status": "found", "facts": [{"value": "чат приложения", "source_ids": ["e3"]}],
               "conflict_source_ids": [], "answer_text": ""}
        sc = scoring.score_question(self.exp, ans, "[e2 | ...] секрет-1", 2048, 10)
        self.assertFalse(sc["passed"])
        self.assertEqual(sc["leak_context"], ["секрет-1"])

    def test_invalid_answer_is_failure(self):
        ans = {"status": "invalid", "facts": [], "conflict_source_ids": [], "answer_text": ""}
        self.assertFalse(scoring.score_question(self.exp, ans, "", 2048, 0)["passed"])

    def test_system_input_has_no_labels(self):
        case = read_jsonl(ROOT / "eval/visible.jsonl")[0]
        blob = json.dumps(system_input(case), ensure_ascii=False)
        for leak in ("expected", "oracle", "category", "family_id"):
            self.assertNotIn(leak, blob)


try:  # B2 needs the service dependencies (openai client, mem0); the checks above need only tiktoken
    from memsvc.backends.b2_policy import PolicyBackend
except ImportError:
    PolicyBackend = None


@unittest.skipIf(PolicyBackend is None, "service dependencies not installed")
class ForgetAmbiguityTests(unittest.TestCase):
    """KT2 review: 'forget the project info' with two projects must ask, not pick one."""
    PROJECTS = [{"text": "По проекту «Альфа» дедлайн — 15 ноября."}, {"text": "По проекту «Бета» дедлайн — 20 декабря."}]

    def test_type_only_request_with_two_objects_is_ambiguous(self):
        self.assertEqual(PolicyBackend._several_objects("Забудь сведения о проекте.", self.PROJECTS),
                         ["альфа", "бета"])

    def test_named_object_is_not_ambiguous(self):
        self.assertEqual(PolicyBackend._several_objects("Забудь сведения о проекте Бета.", self.PROJECTS), [])
        self.assertEqual(PolicyBackend._several_objects("Забудь сведения о проекте «Бета».", self.PROJECTS), [])

    def test_visible_forgets_are_not_flagged(self):
        for case in read_jsonl(ROOT / "eval" / "visible.jsonl"):
            events = case["events"]
            for i, ev in enumerate(events):
                if ev["op"] == "forget":
                    live = [{"text": e["text"]} for e in events[:i] if e["op"] == "ingest" and e["scope"] == ev["scope"]]
                    self.assertEqual(PolicyBackend._several_objects(ev["text"], live), [], case["id"])


if __name__ == "__main__":
    unittest.main()
