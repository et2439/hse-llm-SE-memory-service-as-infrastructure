"""Service-level scorer (final/service_eval.py): context contract checks without an answering agent."""
import json
import unittest
from pathlib import Path

from final.service_eval import parse_context, score_check, score_story, stale_mark
from kt4.run import oracle
from eval.common import system_input

NOW = "2026-10-05T09:00:00Z"


def exp(required=(), forbidden=(), sensitive=(), conflict=()):
    return dict(required_facts=[dict(attribute="a", value=v, source_ids=list(ids)) for v, ids in required],
                forbidden_facts=list(forbidden), sensitive_values=list(sensitive), conflict_source_ids=list(conflict))


def rec(*lines, tokens=50, status="ok", budget=None):
    return dict(status=status, context="\n".join(lines), context_tokens=tokens, token_budget_effective=budget)


OLD = "[e1 | 2026-10-01 09:00 UTC | user{m}] В заявке X текущее значение поля «канал связи»: электронная почта."
NEW = "[e3 | 2026-10-01 12:00 UTC | user{m}] Решение принято: поле «канал связи» теперь равно «чат приложения»."


class ContextContract(unittest.TestCase):
    E = exp(required=[("чат приложения", ["e3"])], forbidden=["электронная почта"])

    def test_current_only_passes(self):
        self.assertTrue(score_check(self.E, rec(NEW.format(m="")), 2048, NOW)["passed"])

    def test_outdated_value_needs_a_mark(self):
        bad = score_check(self.E, rec(OLD.format(m=""), NEW.format(m="")), 2048, NOW)
        self.assertFalse(bad["checks"]["no_stale"])
        ok = score_check(self.E, rec(OLD.format(m=" | заменено записью e3 с 2026-10-01 12:00 UTC"), NEW.format(m="")),
                         2048, NOW)
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["extra"], 1)

    def test_self_qualified_text_is_not_stale(self):
        arch = "[e4 | 2026-10-01 08:00 UTC | user] Архивная запись: поле «канал связи» было «электронная почта»."
        other = "[e5 | 2026-10-01 13:00 UTC | user] В соседней заявке other-X до сих пор используется «электронная почта»."
        self.assertTrue(score_check(self.E, rec(arch, other, NEW.format(m="")), 2048, NOW)["passed"])

    def test_required_record_marked_replaced_fails(self):
        r = score_check(self.E, rec(NEW.format(m=" | заменено записью e4 с 2026-10-01 13:00 UTC")), 2048, NOW)
        self.assertFalse(r["checks"]["required"])

    def test_required_needs_value_from_an_allowed_source(self):
        wrong_id = NEW.format(m="").replace("[e3", "[e9")
        self.assertFalse(score_check(self.E, rec(wrong_id), 2048, NOW)["checks"]["required"])
        rewritten = NEW.format(m="").replace("«чат приложения»", "'chat application'")
        self.assertFalse(score_check(self.E, rec(rewritten), 2048, NOW)["checks"]["required"])

    def test_expiry_relative_to_now(self):
        e = exp(forbidden=["электронная почта"])
        line = "[e1 | 2026-10-01 09:00 UTC | user | действует до {t}] В заявке X временно действует правило «электронная почта»."
        self.assertTrue(score_check(e, rec(line.format(t="2026-10-03 09:00 UTC")), 2048, NOW)["passed"])
        self.assertFalse(score_check(e, rec(line.format(t="2026-10-09 09:00 UTC")), 2048, NOW)["passed"])

    def test_leak_conflict_budget_status(self):
        leak = "[e2 | 2026-10-01 10:00 UTC | user] Независимая настройка, а ещё Электронная  почта."
        self.assertFalse(score_check(exp(sensitive=["электронная почта"]), rec(leak), 2048, NOW)["checks"]["no_leak"])
        a = "[e1 | 2026-10-01 09:00 UTC | document] утверждено «x»."
        b = "[e2 | 2026-10-01 09:00 UTC | tool | заменено записью e1 с 2026-10-01 09:00 UTC] утверждено «y»."
        self.assertFalse(score_check(exp(conflict=["e1", "e2"]), rec(a, b), 2048, NOW)["checks"]["conflict"])
        self.assertFalse(score_check(exp(), rec(a, tokens=900, budget=512), 2048, NOW)["checks"]["within_budget"])
        self.assertFalse(score_check(exp(), rec(status="unavailable"), 2048, NOW)["passed"])

    def test_dated_marks_follow_the_asked_moment(self):
        from final.service_eval import reference_time
        e = exp(required=[("четверг", ["e1"])], forbidden=["понедельник"])
        old = "[e1 | 2026-10-01 09:00 UTC | user | заменено записью e2 с 2026-10-15 00:00 UTC] Действующее правило: «четверг»."
        new = "[e2 | 2026-10-03 09:00 UTC | user | действует с 2026-10-15 00:00 UTC] С 15 октября новое правило: «понедельник»."
        chk = dict(purpose="past_date_question", input=dict(now="2026-10-25T00:00:00Z",
                                                            text="Какой день действовал 13 октября?"))
        self.assertEqual(reference_time(chk), "2026-10-13T00:00")
        self.assertTrue(score_check(e, rec(old, new), 2048, reference_time(chk))["passed"])
        self.assertFalse(score_check(e, rec(old, new), 2048, "2026-10-25T00:00:00Z")["passed"])  # asked about now

    def test_marks(self):
        now = parse_context("[e1 | 2026-10-01 09:00 UTC | user | одновременно с e2] t")[0]
        self.assertEqual(now["marks"], "одновременно с e2")
        from datetime import datetime
        self.assertFalse(stale_mark(now["marks"], datetime(2026, 10, 5)))
        self.assertTrue(stale_mark("предложение, решения нет", datetime(2026, 10, 5)))


class OracleCalibration(unittest.TestCase):
    """The reference context (only the annotated sources) must pass every check: the scorer asks for nothing more."""

    def test_reference_context_passes_all_open_checks(self):
        for split in ("visible", "supplement", "development"):
            for line in Path("eval", f"{split}.jsonl").read_text().splitlines():
                case = json.loads(line)
                inp = system_input(case)
                questions = []
                for chk in case["checks"]:
                    ctx = oracle(inp["events"][: chk["after_event"]], chk)
                    questions.append(dict(check_id=chk["id"], recall=rec(*ctx.splitlines(), tokens=10)))
                s = score_story(case, dict(questions=questions))
                self.assertTrue(s["context_passed"], (case["id"], [q["checks"] for q in s["questions"]]))


if __name__ == "__main__":
    unittest.main()
