#!/usr/bin/env bash
# Reproduce every KT3 number. Prerequisite: the LLM server is running (serving/serve_vllm.sh) and the
# models are in the local Hugging Face cache. Runs fully offline so a slow Hub cannot stall a run.
#   ./run_kt3.sh            # everything (~70 min on an RTX 4060 Laptop)
#   ./run_kt3.sh B2         # one system: 3 repetitions + its scenarios
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false MEM0_TELEMETRY=False
PY="${PY:-$HOME/.venvs/ml-general/bin/python}"
CONFIG="${CONFIG:-configs/kt3_run.json}"

run_system() {  # $1 system, $2 repetitions
  for r in $(seq 1 "$2"); do
    "$PY" -m harness.run --system "$1" --split visible --workers 8 --rep "$r" --config "$CONFIG"
    "$PY" -m harness.run --system "$1" --split supplement --workers 8 --rep "$r" --config "$CONFIG"  # dataset 1.1.0
  done
  "$PY" -m harness.scenarios --system "$1" --config "$CONFIG"
}

"$PY" -m unittest discover -s tests
"$PY" -m eval.validate > /dev/null
if [ $# -gt 0 ]; then run_system "$1" "${REPS:-3}"; else
  run_system B0 3; run_system B2 3; run_system B1 2   # B1: ~16 min per run (mem0 prompt is ~7.7k tokens)
  "$PY" -m serving.bench --concurrency 1 4 8 16 32 --requests 48
fi
"$PY" -m harness.report
