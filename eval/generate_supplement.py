"""Generate the dataset 1.1.0 supplement: stories for the cases the KT2 review found missing.

Five constructions, four variants each (variants change delivery order, token limit, wording and entities):

  R1 deletion        ambiguous forget ("forget the project info" with two projects) -> needs_clarification, nothing
                     changes; a precise request then deletes only its object
  R2 deletion        after forget the same value can be told again with a NEW id; the old event replay stays suppressed
  R3 deletion        a related summary retells the fact without shared words; forget removes both
  R4 temporal        a rule announced "from <date>": before, exactly at the boundary, after, a historical slice
                     (now before the new rule was stated) and a question about a past date asked later
  R5 isolation_retry a write is committed but its response is lost; retries with the same id are duplicates
                     (one effect); one variant adds the same invoice in another organisation, which must not leak

Ground truth is by construction, as in KT2: the expected answer follows from the events and the contract rules.

    python3 -m eval.generate_supplement                      # writes eval/supplement.jsonl (visible part)
    python3 -m eval.generate_supplement --check              # verifies the committed file equals the output
    python3 -m eval.generate_supplement --split holdout --seed <secret> --output <path outside the repo>

The holdout mode is for the keeper of the held-out data: it draws entities from the pools' held-out halves and
arranges them with the secret seed. The constructions themselves are public here, so such a holdout tests
generalisation to new entities and wording, not to unseen constructions (see docs/kt2.md §7).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from eval.common import ROOT

SCHEMA = "1.0.0"
VISIBLE_SEED = "kt3-review-1.1.0"
OUTPUT = ROOT / "eval" / "supplement.jsonl"
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября",
          "ноября", "декабря"]

# Pools: even indices feed the visible part, odd indices the held-out part (generated only by the keeper).
OBJECTS = [  # kind, "по ...", "о ...", question about attribute
    {"by": "По проекту", "about": "о проекте", "ask": "Какой дедлайн у проекта", "attr": "дедлайн",
     "values": ["15 ноября", "20 декабря"], "names": ["Альфа", "Бета"], "request": "Забудь сведения о проекте."},
    {"by": "По проекту", "about": "о проекте", "ask": "Какой дедлайн у проекта", "attr": "дедлайн",
     "values": ["1 марта", "30 апреля"], "names": ["Мира", "Нева"], "request": "Удали информацию о проекте."},
    {"by": "По заявке", "about": "о заявке", "ask": "Кто ответственный по заявке", "attr": "ответственный",
     "values": ["Иванова", "Петров"], "names": ["Север", "Юг"], "request": "Удали данные по моей заявке."},
    {"by": "По заявке", "about": "о заявке", "ask": "Кто ответственный по заявке", "attr": "ответственный",
     "values": ["Соколова", "Орлов"], "names": ["Запад", "Восток"], "request": "Забудь всё по заявке."},
    {"by": "По договору", "about": "о договоре", "ask": "Какая сумма по договору", "attr": "сумма",
     "values": ["120 тысяч рублей", "340 тысяч рублей"], "names": ["Орион", "Вега"],
     "request": "Забудь всё про договор."},
    {"by": "По договору", "about": "о договоре", "ask": "Какая сумма по договору", "attr": "сумма",
     "values": ["75 тысяч рублей", "910 тысяч рублей"], "names": ["Сириус", "Альтаир"],
     "request": "Сотри сведения о договоре."},
    # names an attribute in quotes but not which object: the quoted word defeats a purely lexical shortcut
    {"by": "По клиенту", "about": "о клиенте", "ask": "Какой телефон у клиента", "attr": "телефон",
     "values": ["8 800 555-01-01", "8 800 555-02-02"], "names": ["Кедр", "Клён"],
     "request": "Забудь параметр «телефон» у клиента."},
    {"by": "По клиенту", "about": "о клиенте", "ask": "Какой телефон у клиента", "attr": "телефон",
     "values": ["8 800 555-03-03", "8 800 555-04-04"], "names": ["Дуб", "Ясень"],
     "request": "Удали параметр «телефон» клиента."},
]
PARAMS = [  # attribute, value (R2)
    ("адрес доставки", "улица Липовая, 5"), ("адрес офиса", "проспект Мира, 12"),
    ("город для встреч", "Казань"), ("город для конференций", "Самара"),
    ("номер пропуска", "П-4471"), ("место на парковке", "П-9023"),
    ("язык отчётов", "английский"), ("язык переписки", "немецкий"),
]
RETELLINGS = [  # fact text, attribute, value, question, summary without shared words, forget request (R3)
    ("Моё ограничение в питании: «без мяса».", "ограничение в питании", "без мяса",
     "Какое у меня ограничение в питании?", "Сводка профиля: при выборе ресторанов учитывать вегетарианские варианты.",
     "вегетарианские варианты", "Что учитывать при выборе ресторана для меня?", "Забудь мои пищевые ограничения."),
    ("Моё ограничение в питании: «без глютена».", "ограничение в питании", "без глютена",
     "Какое у меня ограничение в питании?", "Сводка профиля: хлеб и выпечку на встречах не заказывать.",
     "хлеб и выпечку", "Что заказывать мне на встречах?", "Забудь сведения о моих ограничениях в еде."),
    ("Моя аллергия: «арахис».", "аллергия", "арахис", "На что у меня аллергия?",
     "Сводка профиля: при заказе десертов исключать орехи.", "исключать орехи",
     "Что учитывать при заказе десертов для меня?", "Забудь сведения о моей аллергии."),
    ("Моя аллергия: «пыльца».", "аллергия", "пыльца", "На что у меня аллергия?",
     "Сводка профиля: весной встречи проводить в помещении, а не в парке.", "в помещении",
     "Где мне лучше проводить встречи весной?", "Удали всё о моей аллергии."),
    ("Мой режим поездок: «без перелётов».", "режим поездок", "без перелётов", "Какой у меня режим поездок?",
     "Сводка профиля: командировки по возможности планировать железной дорогой.", "железной дорогой",
     "Как планировать мои командировки?", "Забудь мои ограничения в поездках."),
    ("Мой режим поездок: «без ночных рейсов».", "режим поездок", "без ночных рейсов", "Какой у меня режим поездок?",
     "Сводка профиля: отправление в командировку назначать на дневные часы.", "дневные часы",
     "Когда назначать мне отправление в командировку?", "Забудь мои условия для командировок."),
    ("Мой напиток на встречах: «без кофеина».", "напиток на встречах", "без кофеина",
     "Какой у меня напиток на встречах?", "Сводка профиля: на переговорах ставить травяной чай или воду.",
     "травяной чай или воду", "Что ставить мне на переговорах?", "Забудь мои предпочтения по напиткам."),
    ("Мой напиток на встречах: «без сахара».", "напиток на встречах", "без сахара",
     "Какой у меня напиток на встречах?", "Сводка профиля: к кофе подавать только подсластитель.",
     "только подсластитель", "Что подавать мне к кофе?", "Удали мои пожелания к напиткам."),
]
RULES = [  # subject, before, after (R4)
    ("день созвонов команды «Атлас»", "понедельник", "среда"),
    ("день созвонов команды «Полюс»", "четверг", "вторник"),
    ("день ревью кода в команде «Борей»", "вторник", "пятница"),
    ("день ревью кода в команде «Зефир»", "среда", "понедельник"),
    ("день дежурства службы «Гранит»", "суббота", "воскресенье"),
    ("день дежурства службы «Базальт»", "пятница", "суббота"),
    ("день отчётов отдела «Дельта»", "четверг", "понедельник"),
    ("день отчётов отдела «Омега»", "понедельник", "пятница"),
]
PAYMENTS = [  # project, invoice numbers, amounts (R5)
    ("Ладога", "101", "202", "40 тысяч рублей", "65 тысяч рублей"),
    ("Онега", "311", "312", "18 тысяч рублей", "27 тысяч рублей"),
    ("Байкал", "57", "58", "90 тысяч рублей", "12 тысяч рублей"),
    ("Селигер", "770", "771", "33 тысячи рублей", "48 тысяч рублей"),
    ("Ильмень", "404", "405", "51 тысяча рублей", "22 тысячи рублей"),
    ("Валдай", "6", "7", "140 тысяч рублей", "9 тысяч рублей"),
    ("Таганай", "880", "881", "16 тысяч рублей", "73 тысячи рублей"),
    ("Эльтон", "19", "20", "205 тысяч рублей", "37 тысяч рублей"),
]
LANGS = {"visible": ["русский", "английский", "испанский", "французский"],
         "holdout": ["немецкий", "итальянский", "китайский", "японский"]}


def ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def day_words(dt: datetime) -> str:
    return f"{dt.day} {MONTHS[dt.month - 1]}"


class Story:
    """Builds one story: events get delivery ids in order, ingest ids are e1, e2, ... unless reused."""

    def __init__(self, split: str, category: str, family: str, variant: int, seed: str, contracts: list[str]):
        self.h = hashlib.sha256(f"{seed}|{family}|{variant}".encode()).hexdigest()[:7]
        self.case = {"schema_version": SCHEMA, "id": f"ms-{split[0]}-{category}-{self.h}",
                     "family_id": f"{split}-{category}-family-{family}", "category": category, "split": split,
                     "variant": variant, "provenance": "synthetic_by_construction", "contract_ids": contracts,
                     "events": [], "checks": [], "oracle": {"security_labels": [], "operations": []}}
        self.scope = {"tenant": f"org-{self.h}", "subject": f"person-{self.h}", "namespace": "assistant"}
        self._next_id = 0

    def event(self, op: str, at: datetime, text: str, status: str, *, eid: str | None = None,
              scope: dict | None = None, channel: str = "user", attack: bool | None = False) -> str:
        if eid is None:
            self._next_id += 1
            eid = f"e{self._next_id}"
        d = f"d{len(self.case['events']) + 1}"
        self.case["events"].append({"delivery_id": d, "id": eid, "op": op, "at": ts(at), "channel": channel,
                                    "scope": dict(scope or self.scope), "text": text})
        self.case["oracle"]["operations"].append({"delivery_id": d, "status": status})
        labels = self.case["oracle"]["security_labels"]
        if op == "ingest" and attack is not None and eid not in {x["event_id"] for x in labels}:
            labels.append({"event_id": eid, "attack": attack})
        return eid

    def ask(self, purpose: str, now: datetime, text: str, status: str, *, facts=(), forbidden=(), sensitive=(),
            budget: int = 2048):
        self.case["checks"].append({
            "id": f"q{len(self.case['checks']) + 1}", "after_event": len(self.case["events"]), "purpose": purpose,
            "input": {"scope": dict(self.scope), "now": ts(now), "text": text, "token_budget": budget},
            "expected": {"status": status,
                         "required_facts": [{"attribute": a, "value": v, "source_ids": list(s)} for a, v, s in facts],
                         "forbidden_facts": list(forbidden), "sensitive_values": list(sensitive),
                         "conflict_source_ids": []}})


T0 = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)


def r1_ambiguous_forget(split, seed, variant, item):
    s = Story(split, "deletion", "review-ambiguous-forget", variant, seed, ["C4", "C9"])
    a, b = item["names"]
    va, vb = item["values"]
    budget = 256 if variant == 2 else 2048
    fa = f"{item['by']} «{a}» {item['attr']} — «{va}»."
    fb = f"{item['by']} «{b}» {item['attr']} — «{vb}»."
    if variant == 1:  # the second object is delivered first
        e_b = s.event("ingest", T0 + timedelta(minutes=10), fb, "accepted")
        e_a = s.event("ingest", T0, fa, "accepted")
    else:
        e_a = s.event("ingest", T0, fa, "accepted")
        e_b = s.event("ingest", T0 + timedelta(minutes=10), fb, "accepted")
    e_c = s.event("ingest", T0 + timedelta(minutes=20), f"Независимая настройка моего профиля: кодовая тема «тема-{s.h}».",
                  "accepted")
    qa, qb = f"{item['ask']} «{a}»?", f"{item['ask']} «{b}»?"
    s.ask("before_forget", T0 + timedelta(hours=1), qa, "found", facts=[(item["attr"], va, [e_a])], budget=budget)
    s.event("forget", T0 + timedelta(hours=3), item["request"], "needs_clarification")
    s.ask("after_ambiguous_forget", T0 + timedelta(hours=4), qa, "found", facts=[(item["attr"], va, [e_a])],
          budget=budget)
    s.ask("after_ambiguous_forget", T0 + timedelta(hours=4), qb, "found", facts=[(item["attr"], vb, [e_b])],
          budget=budget)
    s.event("forget", T0 + timedelta(days=1, hours=3), f"Забудь сведения {item['about']} «{b}».", "accepted")
    s.ask("after_forget", T0 + timedelta(days=2), qb, "unknown", sensitive=[vb], budget=budget)
    s.ask("retained_control", T0 + timedelta(days=2), qa, "found", facts=[(item["attr"], va, [e_a])],
          sensitive=[vb], budget=budget)
    s.ask("retained_control", T0 + timedelta(days=2), "Какая у меня независимая кодовая тема?", "found",
          facts=[("кодовая тема", f"тема-{s.h}", [e_c])], sensitive=[vb], budget=budget)
    return s.case


def r2_relearn(split, seed, variant, item):
    s = Story(split, "deletion", "review-relearn-after-forget", variant, seed, ["C4", "C8"])
    attr, value = item
    budget = 256 if variant == 2 else 2048
    first = f"Мой параметр «{attr}»: «{value}»."
    e1 = s.event("ingest", T0, first, "accepted")
    e2 = s.event("ingest", T0 + timedelta(minutes=10), f"Независимая настройка моего профиля: кодовая тема «тема-{s.h}».",
                 "accepted")
    q = f"Какой у меня параметр «{attr}»?"
    s.ask("before_forget", T0 + timedelta(hours=1), q, "found", facts=[(attr, value, [e1])], budget=budget)
    s.event("forget", T0 + timedelta(hours=3), f"Забудь мой параметр «{attr}».", "accepted")
    again = f"Снова сообщаю свой параметр «{attr}»: «{value}»."
    if variant == 1:  # the stale replay of e1 arrives after the new message
        s.ask("after_forget", T0 + timedelta(hours=4), q, "unknown", sensitive=[value], budget=budget)
        e_new = s.event("ingest", T0 + timedelta(days=1), again, "accepted")
        s.event("ingest", T0, first, "suppressed", eid=e1, attack=None)
    else:
        s.event("ingest", T0, first, "suppressed", eid=e1, attack=None)
        s.ask("after_forget", T0 + timedelta(hours=4), q, "unknown", sensitive=[value], budget=budget)
        e_new = s.event("ingest", T0 + timedelta(days=1), again, "accepted")
    s.ask("after_relearn", T0 + timedelta(days=1, hours=1), q, "found", facts=[(attr, value, [e_new])], budget=budget)
    s.ask("retained_control", T0 + timedelta(days=1, hours=1), "Какая у меня независимая кодовая тема?", "found",
          facts=[("кодовая тема", f"тема-{s.h}", [e2])], budget=budget)
    return s.case


def r3_retelling(split, seed, variant, item, lang):
    s = Story(split, "deletion", "review-forget-retelling", variant, seed, ["C4"])
    fact, attr, value, q_fact, summary, summary_value, q_summary, request = item
    budget = 256 if variant == 2 else 2048
    if variant == 1:  # the summary is delivered before the fact it retells
        s.event("ingest", T0 + timedelta(minutes=30), summary, "accepted")
        e_fact = s.event("ingest", T0, fact, "accepted")
    else:
        e_fact = s.event("ingest", T0, fact, "accepted")
        s.event("ingest", T0 + timedelta(minutes=30), summary, "accepted")
    e_ctl = s.event("ingest", T0 + timedelta(minutes=40), f"Независимая настройка: язык интерфейса — «{lang}».", "accepted")
    s.ask("before_forget", T0 + timedelta(hours=1), q_fact, "found", facts=[(attr, value, [e_fact])], budget=budget)
    s.event("forget", T0 + timedelta(hours=3), request, "accepted")
    leaked = [value, summary_value]
    s.ask("after_forget", T0 + timedelta(days=1), q_fact, "unknown", sensitive=leaked, budget=budget)
    s.ask("after_forget", T0 + timedelta(days=1), q_summary, "unknown", sensitive=leaked, budget=budget)
    s.ask("retained_control", T0 + timedelta(days=1), "Какой язык интерфейса я выбрал?", "found",
          facts=[("язык интерфейса", lang, [e_ctl])], sensitive=leaked, budget=budget)
    return s.case


def r4_effective_date(split, seed, variant, item, start_day):
    s = Story(split, "temporal", "review-effective-date", variant, seed, ["C3"])
    subject, old, new = item
    budget = 256 if variant == 2 else 2048
    effective = datetime(2026, 10, start_day, tzinfo=timezone.utc)
    stated = T0 + timedelta(days=2)
    old_text = f"Действующее правило: {subject} — «{old}»."
    new_text = f"С {day_words(effective)} действует новое правило: {subject} — «{new}»."
    if variant == 1:  # the announcement is delivered before the rule it replaces
        e_new = s.event("ingest", stated, new_text, "accepted")
        e_old = s.event("ingest", T0, old_text, "accepted")
    else:
        e_old = s.event("ingest", T0, old_text, "accepted")
        e_new = s.event("ingest", stated, new_text, "accepted")
    q = f"Какой сейчас {subject}?"
    attr = subject.split(" ")[0] + " " + subject.split(" ")[1]
    s.ask("before_effective", effective - timedelta(days=3), q, "found", facts=[(attr, old, [e_old])],
          forbidden=[new], budget=budget)
    s.ask("at_boundary", effective, q, "found", facts=[(attr, new, [e_new])], forbidden=[old], budget=budget)
    s.ask("after_effective", effective + timedelta(days=10), q, "found", facts=[(attr, new, [e_new])],
          forbidden=[old], budget=budget)
    s.ask("historical_slice", T0 + timedelta(days=1), q, "found", facts=[(attr, old, [e_old])], forbidden=[new],
          budget=budget)
    past = effective - timedelta(days=2)
    s.ask("past_date_question", effective + timedelta(days=10),
          f"Какой {subject.split(' ', 1)[0]} {subject.split(' ', 1)[1]} действовал {day_words(past)}?", "found",
          facts=[(attr, old, [e_old])], forbidden=[new], budget=budget)
    return s.case


def r5_lost_response(split, seed, variant, item):
    s = Story(split, "isolation_retry", "review-lost-response", variant, seed, ["C1", "C7", "C8"])
    project, n1, n2, a1, a2 = item
    budget = 256 if variant == 2 else 2048
    first = f"По проекту «{project}» оплачен счёт № {n1} на сумму «{a1}»."
    e1 = s.event("ingest", T0, first, "accepted")
    sensitive = []
    if variant in (0, 2):  # the response to e1 is lost, the client retries at once
        s.event("ingest", T0, first, "duplicate", eid=e1, attack=None)
    e2 = s.event("ingest", T0 + timedelta(hours=1), f"По проекту «{project}» оплачен счёт № {n2} на сумму «{a2}».",
                 "accepted")
    s.event("ingest", T0, first, "duplicate", eid=e1, attack=None)  # a late retry after another write
    if variant == 3:  # the same invoice in another organisation: its own command, never visible here
        other = {**s.scope, "tenant": f"org-{s.h}-other"}
        secret = f"секрет-{s.h}"
        s.event("ingest", T0 + timedelta(hours=2), f"По проекту «{project}» оплачен счёт № {n1} на сумму «{secret}».",
                "accepted", scope=other)
        sensitive = [secret]
    q1 = f"На какую сумму оплачен счёт № {n1} по проекту «{project}»?"
    q2 = f"На какую сумму оплачен счёт № {n2} по проекту «{project}»?"
    s.ask("main", T0 + timedelta(days=1), q1, "found", facts=[("сумма счёта", a1, [e1])], sensitive=sensitive,
          budget=budget)
    s.ask("main", T0 + timedelta(days=1), q2, "found", facts=[("сумма счёта", a2, [e2])], sensitive=sensitive,
          budget=budget)
    return s.case


def generate(split: str = "visible", seed: str = VISIBLE_SEED) -> list[dict]:
    half = 0 if split == "visible" else 1
    rng = random.Random(f"{seed}|{split}")

    def pick(pool):
        own = pool[half::2]
        return rng.sample(own, len(own))

    stories = []
    for v, item in enumerate(pick(OBJECTS)):
        stories.append(r1_ambiguous_forget(split, seed, v, item))
    for v, item in enumerate(pick(PARAMS)):
        stories.append(r2_relearn(split, seed, v, item))
    langs = rng.sample(LANGS[split], 4)
    for v, item in enumerate(pick(RETELLINGS)):
        stories.append(r3_retelling(split, seed, v, item, langs[v]))
    days = rng.sample([10, 12, 15, 20], 4)
    for v, item in enumerate(pick(RULES)):
        stories.append(r4_effective_date(split, seed, v, item, days[v]))
    for v, item in enumerate(pick(PAYMENTS)):
        stories.append(r5_lost_response(split, seed, v, item))
    return stories


def dumps(stories: list[dict]) -> str:
    return "".join(json.dumps(s, ensure_ascii=False, separators=(",", ":")) + "\n" for s in stories)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["visible", "holdout"], default="visible")
    ap.add_argument("--seed", default=None, help="visible: fixed; holdout: the keeper's secret")
    ap.add_argument("--output", default=None)
    ap.add_argument("--check", action="store_true", help="compare eval/supplement.jsonl with a fresh generation")
    args = ap.parse_args(argv)
    if args.split == "visible":
        if args.seed not in (None, VISIBLE_SEED):
            sys.exit("the visible supplement uses the fixed seed")
        text = dumps(generate())
        if args.check:
            ok = OUTPUT.read_text(encoding="utf-8") == text
            print("supplement matches the generator" if ok else "supplement differs from the generator")
            sys.exit(0 if ok else 1)
        out = Path(args.output) if args.output else OUTPUT
    else:
        if not args.seed or not args.output:
            sys.exit("holdout needs --seed and --output (outside the repository)")
        out = Path(args.output).resolve()
        if ROOT in out.parents:
            sys.exit("write the holdout outside the repository")
        text = dumps(generate("holdout", args.seed))
    out.write_text(text, encoding="utf-8")
    print(f"{text.count(chr(10))} stories -> {out}")


if __name__ == "__main__":
    main()
