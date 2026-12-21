"""Resumable local evaluation on Apple Silicon with Ollama."""

import argparse
import json
import os
from pathlib import Path
from urllib.request import urlopen

from kt4.run import (
    Embedder,
    LLMClient,
    TracerProvider,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    load_config,
    KT3_CONFIG,
    stream_client,
    run,
    scoring,
)
from kt4.report import dataset, dashboard, summary
from hashlib import sha256


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--embedder", required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--port", type=int, default=11439)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(Path.cwd().resolve()):
        parser.error("Use an external private directory")
    os.umask(0o077)
    cfg = load_config(KT3_CONFIG)
    base = f"http://127.0.0.1:{args.port}"
    with urlopen(base + "/api/tags", timeout=10) as response:
        (model,) = [
            m for m in json.load(response)["models"] if m["name"] == "qwen2.5:3b"
        ]
    cfg["llm"].update(
        base_url=base + "/v1",
        model=model["name"],
        served_model_name=model["name"],
        server="ollama",
        digest=model["digest"],
        timeout_s=120,
    )
    cfg["llm"].pop("why_this_model", None)
    cfg["config_version"] = "kt4-ollama-1"
    cfg["dataset_version"] = json.loads(Path("eval/manifest.json").read_text())[
        "dataset_version"
    ]
    cfg["prompt_hash"] = sha256(
        Path(cfg["answer_instructions"]).read_bytes()
    ).hexdigest()
    cfg["pilot"] = args.pilot
    cfg.pop("note", None)
    cfg["pricing"].pop("local_gpu", None)
    args.out.mkdir(parents=True, exist_ok=True)
    config = args.out / "config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError("Incompatible checkpoint")
    config.write_text(json.dumps(cfg, indent=2))
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    embed = Embedder(dict(cfg["embedder"], model=args.embedder))
    llm = stream_client(LLMClient(cfg["llm"]))
    sets = (
        {"development": dataset("development")[:1]}
        if args.pilot
        else {s: dataset(s, args.holdout) for s in ("visible", "holdout", "supplement")}
    )
    records = {}
    for rep in range(1, 2 if args.pilot else 4):
        for system in ("B0", "B2", "B1", "B1.1", "oracle"):
            full = []
            for split, cases in sets.items():
                name = f"{system}_{split}_r{rep}"
                folder = args.out / name
                folder.mkdir(exist_ok=True)
                rows = []
                for i, case in enumerate(cases):
                    part = folder / f"{i:04d}.json"
                    if not part.exists():
                        with (folder / f"{i:04d}.spans").open("w") as log:
                            provider = TracerProvider(shutdown_on_exit=False)
                            provider.add_span_processor(
                                SimpleSpanProcessor(
                                    ConsoleSpanExporter(
                                        out=log,
                                        formatter=lambda s: s.to_json(indent=None)
                                        + "\n",
                                    )
                                )
                            )
                            try:
                                row = run(
                                    case,
                                    system,
                                    cfg,
                                    embed,
                                    llm,
                                    provider.get_tracer("kt4"),
                                    tokenizer,
                                )
                            finally:
                                provider.shutdown()
                        if args.pilot:
                            print(
                                system,
                                [o["status"] for o in row["ops"]],
                                [
                                    (
                                        q["recall"]["status"],
                                        q["answer"]["status"],
                                        q["ttft_s"],
                                    )
                                    for q in row["questions"]
                                ],
                                flush=True,
                            )
                            if any(
                                q["ttft_s"] is None
                                or q["answer"]["status"] == "invalid"
                                or q["recall"]["error"]
                                for q in row["questions"]
                            ) or any(o["error"] for o in row["ops"]):
                                raise RuntimeError("Pilot failed")
                        part.with_suffix(".tmp").write_text(
                            json.dumps(row, ensure_ascii=False)
                        )
                        part.with_suffix(".tmp").replace(part)
                    row = json.loads(part.read_text())
                    if row["id"] != case["id"]:
                        raise ValueError("Story order changed")
                    rows.append(row)
                    print(name, i + 1, len(cases), flush=True)
                (folder / "stories.jsonl").write_text(
                    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
                )
                with (folder / "spans.jsonl").open("w") as dest:
                    for part in sorted(folder.glob("*.spans")):
                        dest.write(part.read_text())
                records[name] = summary(rows, cases)
                if split != "supplement":
                    full.extend(rows)
                if system != "oracle" and not args.pilot:
                    (folder / "metrics.json").write_text(
                        json.dumps(scoring.aggregate(rows), indent=2)
                    )
                (args.out / "dashboard.html").write_text(dashboard(records))
            if not args.pilot:
                key = f"{system}_full_r{rep}"
                records[key] = summary(full, sets["visible"] + sets["holdout"])
                if system != "oracle":
                    (args.out / (key + ".json")).write_text(
                        json.dumps(scoring.aggregate(full), indent=2)
                    )
                (args.out / "metrics.json").write_text(
                    json.dumps(records, ensure_ascii=False, indent=2)
                )
                (args.out / "dashboard.html").write_text(dashboard(records))


if __name__ == "__main__":
    main()
