"""KT3 multi-step scenarios S1–S12 (fault injection, retries, interrupted cleanup) on the final configuration.

Same scenarios and checks as harness/scenarios.py and kt4/recovery.py; B2 and B2-kt4 on the same generator, plus
the on-disk S6 variant (read during an interrupted cleanup, close, reopen, recover).

    uv run --frozen --extra memory python -m final.recovery --out "$PRIVATE_RUN/recovery.json"
"""
import faulthandler
import signal

faulthandler.register(signal.SIGUSR1, all_threads=True)  # `kill -USR1 <pid>` dumps every thread's stack
import argparse
import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from final.run import KT4_B2
from harness.scenarios import SCENARIOS, run_scenario
from kt4.recovery import reopen
from memsvc.config import DEFAULT_CONFIG, load_config
from memsvc.embedder import Embedder
from memsvc.llm import LLMClient


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args()
    os.environ.setdefault("MEM0_TELEMETRY", "False")
    cfg = load_config(args.config)
    kt4 = copy.deepcopy(cfg)
    kt4["b2"].update(KT4_B2)
    embed = Embedder(cfg["embedder"])
    llm = LLMClient(cfg["llm"])
    scenarios = json.loads(SCENARIOS.read_text())["scenarios"]
    results = []
    for label, c in (("B2", cfg), ("B2-kt4", kt4)):
        for s in scenarios:
            r = run_scenario(s, "B2", c, embed, llm)
            row = dict(system=label, id=r["id"], passed=r["passed"], steps_passed=r["steps_passed"],
                       steps_checked=r["steps_checked"],
                       failed_steps=[(x["id"], x["output"].get("status"), [k for k, v in x["checks"].items() if not v])
                                     for x in r["steps"] if "checks" in x and not all(x["checks"].values())])
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    with TemporaryDirectory() as tmp:
        case = next(s for s in scenarios if s["id"] == "S6-forget-interrupted")
        disk = reopen(cfg, embed, case, Path(tmp))
        results.append(dict(system="B2", id="S6-on-disk", **disk))
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
