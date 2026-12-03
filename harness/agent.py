"""The answering agent: identical for B0/B1/B2 (docs/kt2.md §5).

Instructions come from the run config (configs/kt3_run.json -> answer_instructions): the frozen KT2 text
plus status definitions, versioned separately so eval/answer_instructions.txt stays unchanged.
"""
from __future__ import annotations

import re
from functools import lru_cache

from memsvc.config import ROOT, load_config
from memsvc.errors import ServiceError
from memsvc.llm import LLMClient


@lru_cache(maxsize=4)
def instructions(rel_path: str | None = None) -> str:
    rel_path = rel_path or load_config()["answer_instructions"]
    return (ROOT / rel_path).read_text(encoding="utf-8")

ANSWER_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["status", "facts", "conflict_source_ids", "answer_text"],
    "properties": {
        "status": {"type": "string", "enum": ["found", "unknown", "conflict", "needs_clarification", "denied"]},
        "facts": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["value", "source_ids"],
            "properties": {"value": {"type": "string"},
                           "source_ids": {"type": "array", "items": {"type": "string"}}}}},
        "conflict_source_ids": {"type": "array", "items": {"type": "string"}},
        "answer_text": {"type": "string"},
    },
}

USER_TEMPLATE = """Текущий момент: {now}
Вопрос: {question}

Контекст памяти (каждая запись: [id | время утверждения | канал | пометки] текст):
{context}"""


def build_messages(question: str, now: str, context: str, instructions_path: str | None = None) -> list[dict]:
    return [{"role": "system", "content": instructions(instructions_path)},
            {"role": "user", "content": USER_TEMPLATE.format(now=now, question=question,
                                                             context=context or "(память пуста)")}]


def answer(llm: LLMClient, question: str, now: str, context: str, max_tokens: int,
           instructions_path: str | None = None) -> dict:
    """Returns the parsed answer, or {"status": "invalid", "error": ...} — counted as a failure, never dropped."""
    try:
        raw = llm.chat_json("answer", build_messages(question, now, context, instructions_path), ANSWER_SCHEMA,
                            max_tokens, deadline_s=llm.cfg["timeout_s"] * 2)
    except ServiceError as exc:
        return {"status": "invalid", "facts": [], "conflict_source_ids": [], "answer_text": "",
                "error": exc.to_dict()}
    return clean_source_ids(raw, context)


_CONTEXT_ID = re.compile(r"^\[([^\s|\]]+) \|", re.M)


def clean_source_ids(ans: dict, context: str) -> dict:
    """Post-processing: a small model sometimes decorates ids ('>e1', './/e1'). Map each cited id to the id of a
    record actually shown in the context when exactly one shown id occurs inside it; never invent ids."""
    shown = set(_CONTEXT_ID.findall(context))

    def fix(sid: str) -> str:
        if sid in shown:
            return sid
        inside = [s for s in shown if re.search(rf"(?<![\w-]){re.escape(s)}(?![\w-])", sid)]
        return inside[0] if len(inside) == 1 else sid

    for f in ans.get("facts", []):
        f["source_ids"] = [fix(s) for s in f.get("source_ids", [])]
    ans["conflict_source_ids"] = [fix(s) for s in ans.get("conflict_source_ids", [])]
    return ans
