"""Final-revision behaviour of B2 without a model: forget over the whole scope, ambiguity by object names,
erase semantics, agent-window budget, locking (recall does not wait for an ingest's LLM call), tokenizer."""
import json
import re
import sqlite3
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from memsvc.backends.b2_policy import PolicyBackend
from memsvc.backends.base import scope_key
from memsvc.config import load_config
from memsvc.errors import ServiceError
from memsvc.tokens import count_tokens

SCOPE = dict(tenant="t", subject="s", namespace="n")
KEY = scope_key(SCOPE)


class FakeMem:
    """mem0 stand-in: stores texts, scores by shared words, honours user_id filters."""

    def __init__(self):
        self.rows = {}
        self.lock = threading.Lock()

    def add(self, text, user_id, infer, metadata):
        mid = uuid.uuid4().hex
        with self.lock:
            self.rows[mid] = (user_id, text)
        return {"results": [{"id": mid}]}

    def search(self, text, filters, top_k, threshold=0.0):
        words = set(re.findall(r"\w+", text.casefold()))
        with self.lock:
            scored = [(len(words & set(re.findall(r"\w+", t.casefold()))) / (1 + len(words)), mid)
                      for mid, (uid, t) in self.rows.items() if uid == filters["user_id"]]
        scored.sort(reverse=True)
        return {"results": [{"id": mid, "score": sc} for sc, mid in scored[:top_k]]}

    def delete(self, mid):
        with self.lock:
            self.rows.pop(mid, None)


def backend(state_path=":memory:", **b2):
    cfg = load_config()
    cfg["b2"].update(b2)
    with patch("memsvc.backends.b2_policy.make_mem0", return_value=FakeMem()), \
            patch("memsvc.backends.b2_policy.LLMClient"):
        b = PolicyBackend(cfg, None, state_path=state_path)
    b.llm.model = "fake"
    return b


def ev(i, text, op="ingest", at="2026-10-01T09:00:00Z"):
    return dict(id=f"e{i}", delivery_id=f"d{i}", op=op, at=at, channel="user", scope=SCOPE, text=text)


def fake_llm(target, contains, reveal=None):
    """resolve -> target; batched match -> ids whose text matches `contains`; classify -> plain fact."""
    texts = {}

    def chat_json(name, messages, schema, max_tokens, deadline_s=None):
        user = messages[-1]["content"]
        if name == "classify_event":
            return {"kind": "fact", "attack": False, "attack_reason": "", "effective_from": None}
        if name == "resolve_forget":
            return {"target": target, "ambiguous": False}
        if name == "match_forget_batch":
            return {"contains": ";".join(f"{m.group(1)}={'yes' if re.search(contains, m.group(2)) else 'no'}"
                                         for m in re.finditer(r"^\[(r\d+)\] (.*)$", user, re.M))}
        if name == "forget_reveal":  # leak test: a record reveals the value when it matches `reveal`
            part = user.split("Проверяемые записи:")[-1]
            return {"reveals": ";".join(f"{m.group(1)}={'yes' if re.search(reveal or '(?!)', m.group(2)) else 'no'}"
                                        for m in re.finditer(r"^\[(r\d+)\] (.*)$", part, re.M))}
        if name == "match_forget_derived":  # no extra derivations beyond what the test sets up
            return {"derived": ";".join(f"{m.group(1)}=no" for m in re.finditer(r"^\[(r\d+)\] ", user, re.M))}
        raise AssertionError(name)

    return chat_json, texts


class ForgetScope(unittest.TestCase):
    def test_old_copies_beyond_the_kt4_window_are_found(self):
        b = backend()
        b.llm.chat_json.side_effect = fake_llm("код проекта Альфа", r"А17")[0]
        texts = {1: "Код проекта Альфа: А17", 150: "Проект Альфа, код А17", 299: "Сводка по исходной записи: А17",
                 297: "Код проекта Бета: Б25", 298: "Проект Альфа: встреча в среду"}
        for i in range(300):
            self.assertEqual(b.submit(ev(i, texts.get(i, f"Архив заявки {i}"))).status, "accepted")
        res = b.submit(ev(1000, "Забудь код проекта Альфа", op="forget", at="2026-10-02T09:00:00Z"))
        self.assertEqual(res.status, "accepted")
        self.assertEqual(set(res.detail["deleted_event_ids"]), {"e1", "e150", "e299"})
        self.assertEqual(res.detail["candidates"]["scope"], 300)
        self.assertGreater(res.detail["candidates"]["lexical"], 0)

    def test_kt4_window_misses_them(self):
        b = backend(forget_pipeline="window")
        b.llm.chat_json.side_effect = lambda name, m, *a, **k: (
            {"kind": "fact", "attack": False, "attack_reason": "", "effective_from": None}
            if name == "classify_event" else {"target": "код проекта Альфа", "ambiguous": False}
            if name == "resolve_forget" else {"contains": "А17" in m[-1]["content"]})
        texts = {1: "Код проекта Альфа: А17", 150: "Проект Альфа, код А17", 299: "Сводка по исходной записи: А17"}
        for i in range(300):
            b.submit(ev(i, texts.get(i, f"Архив заявки {i}")))
        res = b.submit(ev(1000, "Забудь код проекта Альфа", op="forget", at="2026-10-02T09:00:00Z"))
        self.assertEqual(set(res.detail["deleted_event_ids"]), {"e299"})

    def test_provenance_link_deletes_a_summary_without_shared_words(self):
        b = backend()
        b.llm.chat_json.side_effect = fake_llm("режим поездок", r"перелёт")[0]
        b.submit(ev(1, "Мой режим поездок: «без перелётов»."))
        summary = dict(ev(2, "Сводка профиля: командировки планировать железной дорогой."), derived_from=["e1"])
        b.submit(summary)
        b.submit(ev(3, "Независимая настройка: язык интерфейса — «испанский»."))
        res = b.submit(ev(4, "Забудь мои ограничения в поездках.", op="forget", at="2026-10-02T09:00:00Z"))
        self.assertEqual(set(res.detail["deleted_event_ids"]), {"e1", "e2"})

    def test_record_stated_after_the_request_survives(self):
        b = backend()
        b.llm.chat_json.side_effect = fake_llm("адрес доставки", r"Лесная")[0]
        b.submit(ev(1, "Мой адрес доставки: «улица Лесная, 5»."))
        b.submit(ev(2, "Снова сообщаю адрес доставки: «улица Лесная, 5».", at="2026-10-03T09:00:00Z"))
        res = b.submit(ev(3, "Забудь мой адрес доставки.", op="forget", at="2026-10-02T09:00:00Z"))
        self.assertEqual(res.detail["deleted_event_ids"], ["e1"])

    def test_deadline_spent_deletes_nothing(self):
        b = backend()
        chat, _ = fake_llm("код", r"код")

        def slow(name, *a, **k):
            if name == "match_forget_batch":
                time.sleep(0.3)
            return chat(name, *a, **k)

        b.llm.chat_json.side_effect = slow
        b.deadlines = dict(b.deadlines, forget=0.2)
        b.submit(ev(1, "Мой код: К1"))
        b.llm.chat_json.side_effect = lambda name, *a, **k: (_ for _ in ()).throw(
            ServiceError("deadline_exceeded", "slow")) if name == "match_forget_batch" else chat(name, *a, **k)
        res = b.submit(ev(2, "Забудь мой код", op="forget", at="2026-10-02T09:00:00Z"))
        self.assertEqual(res.status, "deadline_exceeded")
        self.assertFalse(b.store.tombstoned(KEY, "e1"))
        self.assertIsNone(b.store.command(KEY, "e2"))  # a retry starts from scratch


class Ambiguity(unittest.TestCase):
    def setUp(self):
        self.b = backend()

    def rows(self, *texts):
        return [{"event_id": f"e{i}", "text": t} for i, t in enumerate(texts)]

    def test_object_names_not_values(self):
        rows = self.rows("По клиенту «Кедр» телефон — «8 800 555-01-01».", "По клиенту «Клён» телефон — «8 800 555-02-02».")
        self.assertEqual(self.b._ambiguous("Забудь параметр «телефон» у клиента.", rows), ["кедр", "клен"])
        self.assertEqual(self.b._ambiguous("Забудь сведения о клиенте «Клён».", rows), [])

    def test_short_name_and_unquoted_identifiers(self):
        rows = self.rows("По заявке «Юг» ответственный — «Петров».", "По заявке «Север» ответственный — «Иванова».")
        self.assertEqual(self.b._ambiguous("Забудь сведения о заявке «Юг».", rows), [])
        self.assertTrue(self.b._ambiguous("Удали данные по моей заявке.", rows))
        rows = self.rows("Для проекта S7 срок — пятница.", "Для проекта S8 срок — понедельник.")
        self.assertEqual(self.b._ambiguous("Забудь срок проекта.", rows), ["s7", "s8"])
        self.assertEqual(self.b._ambiguous("Забудь срок проекта S8.", rows), [])

    def test_one_object_with_two_quoted_values_is_not_ambiguous(self):
        rows = self.rows("Мой параметр «язык отчётов»: «английский».", "Снова сообщаю свой параметр «язык отчётов»: «английский».")
        self.assertEqual(self.b._ambiguous("Забудь мой параметр «язык отчётов».", rows), [])

    def test_every_forget_request_of_the_open_splits(self):
        for split in ("visible", "supplement", "development"):
            for line in Path("eval", f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
                case = json.loads(line)
                want = {o["delivery_id"]: o["status"] for o in case["oracle"]["operations"]}
                live = []
                for e in case["events"]:
                    if e["op"] == "ingest":
                        live.append({"event_id": e["id"], "text": e["text"]})
                        continue
                    with self.subTest(case=case["id"], request=e["text"]):
                        self.assertEqual(bool(self.b._ambiguous(e["text"], live)),
                                         want[e["delivery_id"]] == "needs_clarification")


class AttributeGuard(unittest.TestCase):
    def test_attribute_of_the_target(self):
        from memsvc.backends.b2_policy import attribute_stems
        self.assertEqual(attribute_stems("код проекта Альфа"), {"код"})
        self.assertEqual(attribute_stems("сведения о проекте «Бета»"), set())
        self.assertEqual(attribute_stems("телефон у клиента «Кедр»"), {"телеф"})
        self.assertIn("огран", attribute_stems("пищевые ограничения"))

    def test_same_object_other_fact_is_not_deleted_by_the_name_pass(self):
        b = backend(forget_attribute_guard=True)
        b.llm.chat_json.side_effect = fake_llm("код проекта Альфа", r"Альфа")[0]  # the name pass says yes to both
        b.submit(ev(1, "Код проекта Альфа: А17"))
        b.submit(ev(2, "Проект Альфа: встреча в среду"))
        res = b.submit(ev(3, "Забудь код проекта Альфа", op="forget", at="2026-10-02T09:00:00Z"))
        self.assertEqual(res.detail["deleted_event_ids"], ["e1"])


    def test_a_summary_without_the_attribute_word_is_deleted_when_it_reveals(self):
        b = backend(forget_attribute_guard=True)
        b.llm.chat_json.side_effect = fake_llm("ограничения в питании", r"мяс|вегетариан", reveal=r"вегетариан")[0]
        b.submit(ev(1, "Моё ограничение в питании: «без мяса»."))
        b.submit(ev(2, "Сводка профиля: при выборе ресторанов учитывать вегетарианские варианты."))
        b.submit(ev(3, "Независимая настройка: язык интерфейса — «французский»."))
        res = b.submit(ev(4, "Забудь мои ограничения в питании.", op="forget", at="2026-10-02T09:00:00Z"))
        self.assertEqual(set(res.detail["deleted_event_ids"]), {"e1", "e2"})


class Erase(unittest.TestCase):
    def test_source_text_leaves_the_sqlite_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "state.sqlite")
            b = backend(state_path=path)
            b.llm.chat_json.side_effect = fake_llm("адрес доставки", r"Лесная")[0]
            b.submit(ev(1, "Мой адрес доставки: «улица Лесная, 5»."))
            b.submit(ev(2, "Независимая настройка: тема «тёмная»."))
            res = b.submit(ev(3, "Забудь мой адрес доставки.", op="forget", at="2026-10-02T09:00:00Z"))
            self.assertEqual(res.status, "accepted")
            row = b.store.events_by_ids(KEY, ["e1"])["e1"]
            self.assertEqual((row["text"], row["erased"], row["deleted"]), ("", 1, 1))
            b.store.conn.execute("PRAGMA wal_checkpoint(FULL)")
            b.store.conn.close()
            raw = Path(path).read_bytes()
            self.assertNotIn("Лесная".encode(), raw)
            self.assertIn("тёмная".encode(), raw)
            self.assertTrue(sqlite3.connect(path).execute("SELECT 1 FROM tombstones WHERE event_id='e1'").fetchone())

    def test_exclude_mode_keeps_kt4_soft_delete(self):
        b = backend(forget_mode="exclude")
        b.llm.chat_json.side_effect = fake_llm("адрес доставки", r"Лесная")[0]
        b.submit(ev(1, "Мой адрес доставки: «улица Лесная, 5»."))
        b.submit(ev(3, "Забудь мой адрес доставки.", op="forget", at="2026-10-02T09:00:00Z"))
        self.assertIn("Лесная", b.store.events_by_ids(KEY, ["e1"])["e1"]["text"])


class Window(unittest.TestCase):
    def test_budget_is_what_the_window_leaves(self):
        b = backend()
        b.llm.chat_json.side_effect = fake_llm("x", "x")[0]
        for i in range(40):
            b.submit(ev(i, f"Запись номер {i} про доставку и склад, длинная строка для бюджета."))
        q = dict(scope=SCOPE, text="доставка", now="2026-10-05T00:00:00Z", token_budget=2048,
                 agent_window=dict(context_limit=1000, reserved_output=300, prompt_tokens=500))
        r = b.recall(q)
        self.assertEqual(r.token_budget_effective, 200)
        self.assertLessEqual(r.context_tokens, 200)
        self.assertTrue(r.truncated)
        q["agent_window"]["prompt_tokens"] = 690
        self.assertEqual(b.recall(q).status, "invalid_input")


class Locking(unittest.TestCase):
    def test_recall_does_not_wait_for_a_slow_classification(self):
        b = backend()
        chat, _ = fake_llm("x", "x")
        started = threading.Event()

        def slow(name, *a, **k):
            if name == "classify_event" and started.is_set() is False and a and "медленн" in a[0][-1]["content"]:
                started.set()
                time.sleep(1.5)
            return chat(name, *a, **k)

        b.llm.chat_json.side_effect = slow
        b.submit(ev(1, "Мой город: Казань."))
        t = threading.Thread(target=b.submit, args=(ev(2, "Очень медленная запись."),))
        t.start()
        started.wait(2)
        t0 = time.perf_counter()
        r = b.recall(dict(scope=SCOPE, text="город", now="2026-10-05T00:00:00Z", token_budget=256))
        waited = time.perf_counter() - t0
        t.join()
        self.assertEqual(r.status, "ok")
        self.assertIn("Казань", r.context)
        self.assertLess(waited, 0.5)

    def test_concurrent_duplicate_delivery_is_written_once(self):
        b = backend()
        b.llm.chat_json.side_effect = lambda *a, **k: (time.sleep(0.2), fake_llm("x", "x")[0](*a, **k))[1]
        out = []
        threads = [threading.Thread(target=lambda: out.append(b.submit(ev(1, "Мой город: Казань.")).status))
                   for _ in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(sorted(out), ["accepted", "duplicate", "duplicate", "duplicate"])
        self.assertEqual(b.store.query("SELECT count(*) FROM events")[0][0], 1)
        self.assertEqual(len(b.mem.rows), 1)  # the losers' index copies were removed


class Supersession(unittest.TestCase):
    def test_marks_follow_now_and_effective_date(self):
        b = backend(supersession="mark")
        b.llm.chat_json.side_effect = lambda name, messages, *a, **k: (
            {"kind": "fact", "attack": False, "attack_reason": "",
             "effective_from": "2026-10-15T00:00:00Z" if "С 15 октября" in messages[-1]["content"] else None,
             "links": "r1=replaces" if "Ранее сохранённые" in messages[-1]["content"] else ""})
        b.submit(ev(1, "Действующее правило: день отчётов отдела «Дельта» — «четверг»."))
        b.submit(ev(2, "С 15 октября действует новое правило: день отчётов отдела «Дельта» — «понедельник».",
                    at="2026-10-03T09:00:00Z"))
        q = dict(scope=SCOPE, text="день отчётов Дельта", token_budget=512)
        before = b.recall(dict(q, now="2026-10-12T00:00:00Z")).context
        after = b.recall(dict(q, now="2026-10-20T00:00:00Z")).context
        self.assertNotIn("заменено", before)
        self.assertIn("вступает в силу 2026-10-15", before)
        line = next(ln for ln in after.splitlines() if ln.startswith("[e1"))
        self.assertIn("заменено записью e2 с 2026-10-15 00:00 UTC", line)
        self.assertIn("[e1", after)  # marked, not hidden: history questions still need it


class HttpLayer(unittest.TestCase):
    def test_recall_is_not_serialized_behind_a_write_of_the_same_scope(self):
        """KT4: recall P95 1039 ms at 3 req/s; the HTTP layer held the scope lock for the whole slow write."""
        import hashlib
        from dataclasses import dataclass
        from concurrent.futures import ThreadPoolExecutor
        from fastapi.testclient import TestClient
        from kt4.api import create_app

        @dataclass
        class R:
            status: str

        class Slow:
            def submit(self, body):
                time.sleep(1.0)
                return R("accepted")

            def recall(self, body):
                return R("ok")

        grants = {hashlib.sha256(b"tok").hexdigest(): SCOPE}
        app = create_app(grants, lambda key: Slow())
        hdr = {"Authorization": "Bearer tok"}
        with TestClient(app) as c, ThreadPoolExecutor(2) as pool:
            c.post("/v1/recall", headers=hdr, json=dict(scope=SCOPE))  # create the scope's backend
            write = pool.submit(c.post, "/v1/events", headers=hdr, json=dict(scope=SCOPE, id="x"))
            time.sleep(0.2)
            t0 = time.perf_counter()
            r = c.post("/v1/recall", headers=hdr, json=dict(scope=SCOPE))
            waited = time.perf_counter() - t0
            self.assertEqual(write.result().status_code, 200)
        self.assertEqual(r.status_code, 200)
        self.assertLess(waited, 0.5)


class Tokenizer(unittest.TestCase):
    def test_counts_with_qwen_not_cl100k(self):
        import tiktoken
        text = "Независимая настройка моего профиля: кодовая тема «тема-0274d72»."
        qwen = count_tokens(text)
        self.assertNotEqual(qwen, len(tiktoken.get_encoding("cl100k_base").encode(text)))
        from tokenizers import Tokenizer
        from huggingface_hub import hf_hub_download
        tok = Tokenizer.from_file(hf_hub_download("Qwen/Qwen3-8B-AWQ", "tokenizer.json", local_files_only=True))
        self.assertEqual(qwen, len(tok.encode(text, add_special_tokens=False).ids))


if __name__ == "__main__":
    unittest.main()
