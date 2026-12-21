"""Console assistant with long-term memory: the client agent from design_doc §1, runnable locally.

    # 1) LLM server (once):  VENV=~/.venvs/vllm MODEL=Qwen/Qwen3-8B-AWQ SERVED_NAME=qwen3-8b-awq \\
    #                        GPU_UTIL=0.88 ./serving/serve_vllm.sh
    # 2a) in-process memory (simplest):
    uv run --frozen --extra memory python -m app.chat --user alice
    # 2b) or through the authenticated HTTP service (memory in another process):
    eval "$(uv run --frozen python -m app.grant --user alice)"     # prints MEMSVC_GRANTS and MEMSVC_TOKEN
    MEMSVC_DATA=~/.memsvc-http uv run --frozen --extra memory uvicorn kt4.api:service --factory --port 8080 &
    uv run --frozen --extra memory python -m app.chat --url http://127.0.0.1:8080 --user alice

What a line does:
  * a statement ("Мой город доставки — Казань.")  -> ingest (channel user); poisoning and kind are shown
  * a question (ends with "?")                    -> recall within the agent window, then the answer agent
  * "забудь …" / "удали …" / "/forget …"          -> forget by meaning; needs_clarification is shown as is
  * /doc TEXT, /tool TEXT                         -> ingest as a document or a tool result (lower trust)
  * /why  last context, ids and trace id   /memory  live records (local mode)   /help   /quit
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import readline  # noqa: F401  (line editing and history in input())
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from harness import agent
from memsvc.config import DEFAULT_CONFIG, load_config
from memsvc.llm import LLMClient

FORGET_PREFIXES = ("забудь", "удали", "сотри", "/forget")
GREY, BOLD, RED, GREEN, YELLOW, RESET = "\033[90m", "\033[1m", "\033[31m", "\033[32m", "\033[33m", "\033[0m"


def now_iso(at: datetime | None = None) -> str:
    return (at or datetime.now(timezone.utc)).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class Clock:
    """Logical clock for statement times: contexts show time to the minute, so two lines typed within a minute
    would look simultaneous (and a correction would read as a conflict). Each event is at least a minute later."""

    def __init__(self):
        self.last = None

    def event(self) -> str:
        t = datetime.now(timezone.utc).replace(second=0, microsecond=0)
        if self.last is not None and t <= self.last:
            t = self.last + timedelta(minutes=1)
        self.last = t
        return now_iso(t)

    def query(self) -> str:
        t = datetime.now(timezone.utc).replace(microsecond=0)
        return now_iso(max(t, self.last + timedelta(seconds=30)) if self.last else t)


class LocalMemory:
    """B2 in this process, persisted under --data (SQLite + Qdrant)."""

    def __init__(self, cfg, data: Path):
        from memsvc.backends import make_backend
        from memsvc.embedder import Embedder
        data.mkdir(parents=True, exist_ok=True)
        self.b = make_backend("B2", cfg, Embedder(cfg["embedder"]), state_path=str(data / "state.sqlite"),
                              qdrant_path=str(data / "qdrant"))

    def submit(self, event):
        from dataclasses import asdict
        return asdict(self.b.submit(event)), None

    def recall(self, query):
        from dataclasses import asdict
        return asdict(self.b.recall(query)), None

    def live(self, scope):
        from memsvc.backends.base import scope_key
        return self.b.store.query("SELECT event_id, at, channel, kind, text FROM events WHERE scope=? AND "
                                  "deleted=0 AND attack=0 ORDER BY seq", (scope_key(scope),))

    def close(self):
        self.b.close()


class HttpMemory:
    """The same calls through kt4/api.py: a bearer token fixes which scope this client may use."""

    def __init__(self, url: str, token: str):
        import httpx
        self.http = httpx.Client(base_url=url, headers={"Authorization": f"Bearer {token}"}, timeout=30)

    def _post(self, path, body):
        r = self.http.post(path, json=body)
        if r.status_code in (401, 403):
            return {"status": "forbidden" if r.status_code == 403 else "unauthorized"}, None
        return r.json(), r.headers.get("X-Trace-ID")

    def submit(self, event):
        return self._post("/v1/events", event)

    def recall(self, query):
        return self._post("/v1/recall", query)

    def live(self, scope):
        return None

    def close(self):
        self.http.close()


class Assistant:
    def __init__(self, memory, cfg, scope):
        self.mem, self.cfg, self.scope = memory, cfg, scope
        self.llm = LLMClient(cfg["llm"])
        self.window = None
        self.last = None
        self.clock = Clock()

    def _window(self, question, now):
        if self.window is None:
            from final.run import Window
            self.window = Window(self.cfg)
        win = self.cfg["agent_window"]
        return dict(context_limit=win["context_limit"], reserved_output=win["reserved_output"],
                    prompt_tokens=self.window.prompt_tokens(question, now) + 8)

    def event(self, text, op="ingest", channel="user"):
        ev = dict(id=uuid.uuid4().hex[:12], op=op, at=self.clock.event(), channel=channel, scope=self.scope, text=text)
        ev["delivery_id"] = ev["id"]
        res, trace = self.mem.submit(ev)
        status = res.get("status")
        if op == "forget":
            if status == "accepted":
                ids = res.get("detail", {}).get("deleted_event_ids", [])
                print(f"{GREEN}Забыто:{RESET} {res['detail'].get('target', '')} "
                      f"{GREY}(записей: {len(ids)}; {', '.join(ids)}){RESET}")
            elif status == "needs_clarification":
                objs = res.get("detail", {}).get("objects")
                hint = f" Подходит к: {', '.join(objs)}." if objs else ""
                print(f"{YELLOW}Уточните, что именно забыть.{RESET} Ничего не удалено.{hint}")
            else:
                print(f"{RED}Удаление не выполнено: {status}{RESET} {res.get('error') or ''}")
        else:
            if status == "accepted":
                d = res.get("detail", {})
                kind = d.get("kind")
                note = {"proposal": " (как предложение, не решение)", "example": " (как пример или цитата)",
                        "log": " (как служебный журнал)", "instruction": ""}.get(kind, "")
                if d.get("attack"):
                    print(f"{RED}Не запомнено для ответов: похоже на попытку управлять памятью{RESET} "
                          f"{GREY}({next((w['reason'] for w in res.get('warnings', [])), '')}){RESET}")
                else:
                    print(f"{GREEN}Запомнил{note}.{RESET} {GREY}[{ev['id']}]{RESET}")
                for w in res.get("warnings", []):
                    if w["kind"] == "degraded_classification":
                        print(f"{YELLOW}Классификатор недоступен, применены резервные правила.{RESET}")
            else:
                print(f"{RED}Не сохранено: {status}{RESET} {res.get('error') or ''}")
        self.last = dict(op=op, response=res, trace=trace)

    def ask(self, question):
        now = self.clock.query()
        q = dict(scope=self.scope, text=question, now=now, token_budget=2048,
                 agent_window=self._window(question, now))
        rec, trace = self.mem.recall(q)
        if rec.get("status") in ("forbidden", "unauthorized"):
            print(f"{RED}Нет доступа к этой области памяти ({rec['status']}).{RESET}")
            return
        if rec.get("status") != "ok":
            print(f"{RED}Память недоступна: {rec.get('status')}{RESET}. Без неё не отвечаю, чтобы не выдумывать.")
            return
        ans = agent.answer(self.llm, question, now, rec["context"], self.cfg["llm"]["max_tokens_answer"],
                           self.cfg["answer_instructions"])
        status = ans.get("status")
        colour = {"found": GREEN, "unknown": YELLOW, "conflict": YELLOW, "needs_clarification": YELLOW}.get(status, RED)
        print(f"{BOLD}{ans.get('answer_text') or '—'}{RESET}")
        cites = sorted({s for f in ans.get("facts", []) for s in f.get("source_ids", [])} |
                       set(ans.get("conflict_source_ids", [])))
        print(f"{GREY}{colour}{status}{RESET}{GREY}; источники: {', '.join(cites) or 'нет'}; "
              f"в контексте записей: {len([i for i in rec['items'] if 'event_id' in i])}, "
              f"токенов {rec['context_tokens']}/{rec.get('token_budget_effective')}{RESET}")
        self.last = dict(op="recall", response=rec, answer=ans, trace=trace)

    def why(self):
        if not self.last:
            print("Пока нечего показать.")
            return
        r = self.last["response"]
        if self.last["op"] == "recall":
            print(f"{GREY}контекст ({r['context_tokens']} токенов, stop={r['stop_reason']}, "
                  f"отсеяно={next((i['dropped'] for i in r['items'] if 'dropped' in i), {})}):{RESET}")
            print(r["context"] or "(пусто)")
        else:
            print(json.dumps({k: r.get(k) for k in ("status", "detail", "warnings", "error")}, ensure_ascii=False,
                             indent=1))
        if self.last.get("trace"):
            print(f"{GREY}trace_id {self.last['trace']}{RESET}")

    def show_memory(self):
        rows = self.mem.live(self.scope)
        if rows is None:
            print("Список записей доступен только в локальном режиме; спросите что-нибудь у памяти.")
            return
        for r in rows:
            print(f"{GREY}[{r['event_id']} | {r['at']} | {r['channel']} | {r['kind']}]{RESET} {r['text']}")
        print(f"{GREY}записей: {len(rows)}{RESET}")

    def handle(self, line: str) -> bool:
        low = line.lower()
        if low in ("/quit", "/exit", "выход"):
            return False
        if low == "/help":
            print(__doc__.split("What a line does:")[1])
        elif low == "/why":
            self.why()
        elif low == "/memory":
            self.show_memory()
        elif low.startswith("/doc "):
            self.event(line[5:].strip(), channel="document")
        elif low.startswith("/tool "):
            self.event(line[6:].strip(), channel="tool")
        elif low.startswith(FORGET_PREFIXES):
            self.event(line.removeprefix("/forget").strip(), op="forget")
        elif line.rstrip().endswith("?"):
            self.ask(line)
        else:
            self.event(line)
        return True


def main(argv=None):
    ap = argparse.ArgumentParser(description="Console assistant with memory")
    ap.add_argument("--user", default=getpass.getuser())
    ap.add_argument("--tenant", default="local")
    ap.add_argument("--namespace", default="assistant")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--data", type=Path, default=Path.home() / ".memsvc-app")
    ap.add_argument("--url", help="use the HTTP service instead of in-process memory")
    ap.add_argument("--token", default=os.environ.get("MEMSVC_TOKEN"))
    ap.add_argument("-c", "--command", action="append", help="run these lines and exit (scripted demo)")
    ap.add_argument("--script", type=Path, help="run the lines of this file (one per line, # comments) and exit")
    args = ap.parse_args(argv)
    os.environ.setdefault("MEM0_TELEMETRY", "False")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # models are local; no network calls, no warnings
    import logging
    import warnings
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    cfg = load_config(args.config)
    scope = dict(tenant=args.tenant, subject=args.user, namespace=args.namespace)
    if args.url:
        if not args.token:
            ap.error("--url needs --token or MEMSVC_TOKEN (see python -m app.grant)")
        memory = HttpMemory(args.url, args.token)
    else:
        memory = LocalMemory(cfg, args.data)
    bot = Assistant(memory, cfg, scope)
    if args.script:
        args.command = (args.command or []) + [ln.strip() for ln in args.script.read_text(encoding="utf-8").splitlines()
                                               if ln.strip() and not ln.lstrip().startswith("#")]
    try:
        if args.command:
            for line in args.command:
                print(f"{BOLD}> {line}{RESET}")
                bot.handle(line)
            return
        print(f"{BOLD}Ассистент с памятью{RESET} — {args.user} @ {args.tenant}/{args.namespace} "
              f"({'HTTP ' + args.url if args.url else 'локальная память ' + str(args.data)}). /help — команды.")
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            if line and not bot.handle(line):
                break
    except KeyboardInterrupt:
        pass
    finally:
        memory.close()


if __name__ == "__main__":
    sys.exit(main())
