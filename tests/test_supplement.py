"""Dataset 1.1.0 supplement: the generator is deterministic, matches the committed file and builds valid stories.
Standard library only, like the other KT2 checks."""
import json
import unittest

from eval.common import ROOT, read_jsonl
from eval.generate_supplement import OUTPUT, dumps, generate
from eval.validate import validate_case


class SupplementTests(unittest.TestCase):
    def test_committed_file_equals_generator(self):
        self.assertEqual(OUTPUT.read_text(encoding="utf-8"), dumps(generate()))

    def test_generation_is_deterministic(self):
        self.assertEqual(dumps(generate()), dumps(generate()))

    def test_every_story_is_valid(self):
        policy = json.loads((ROOT / "eval/source_policy.json").read_text())
        for case in generate():
            validate_case(case, policy)

    def test_holdout_mode_uses_other_entities(self):
        def texts(stories):
            return {e["text"] for s in stories for e in s["events"]}
        visible, holdout = generate(), generate("holdout", "any-secret")
        self.assertFalse({s["id"] for s in visible} & {s["id"] for s in holdout})
        self.assertFalse({s["family_id"] for s in visible} & {s["family_id"] for s in holdout})
        self.assertFalse(texts(visible) & texts(holdout))  # no event text is shared with the visible part

    def test_review_cases_are_present(self):
        rows = read_jsonl(OUTPUT)
        ops = [o["status"] for c in rows for o in c["oracle"]["operations"]]
        purposes = {q["purpose"] for c in rows for q in c["checks"]}
        self.assertIn("needs_clarification", ops)  # ambiguous forget
        self.assertIn("suppressed", ops)           # stale replay after forget
        self.assertIn("duplicate", ops)            # retry after a lost response
        self.assertTrue({"after_ambiguous_forget", "after_relearn", "at_boundary", "after_effective",
                         "historical_slice", "past_date_question"} <= purposes)


if __name__ == "__main__":
    unittest.main()
