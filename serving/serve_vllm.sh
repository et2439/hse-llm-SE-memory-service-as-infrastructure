#!/usr/bin/env bash
# Start the local OpenAI-compatible LLM server used by every run (configs/kt3_run.json -> llm.*).
#
# Memory budget on an 8 GB RTX 4060 Laptop under WSL (≈1.7 GB already used by Windows):
#   0.72 * 8188 MiB ≈ 5.9 GB for vLLM = weights (~2.1 GB, AWQ 4-bit) + CUDA graphs/activations (~0.7 GB)
#   + KV cache (the rest, ~3 GB). Qwen2.5-3B KV = 2 (K,V) * 36 layers * 2 kv-heads * 128 dims * 2 bytes
#   ≈ 36.9 KB/token  ->  ~80k tokens in flight across all concurrent requests.
# max-model-len 16384: mem0's extraction prompt alone is ~7.7k tokens.
# Prefix caching: the same long system prompts (mem0, classifier, answer agent) are computed once and reused.
# Structured outputs pinned to xgrammar. disable_any_whitespace was tried and rejected: it made the answer agent
# return "facts": [] next to a correct answer_text. Final runs: VENV=~/.venvs/vllm MODEL=Qwen/Qwen3-8B-AWQ
# SERVED_NAME=qwen3-8b-awq GPU_UTIL=0.88 on an RTX 3060 12 GB.
# Metrics: Prometheus text format at http://127.0.0.1:8000/metrics (TTFT, ITL, queue time, KV usage).
set -euo pipefail

VENV="${VENV:-$HOME/.venvs/ml-general}"
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct-AWQ}"
SERVED_NAME="${SERVED_NAME:-qwen2.5-3b-awq}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.72}"
MAX_LEN="${MAX_LEN:-16384}"
MAX_SEQS="${MAX_SEQS:-32}"

exec "$VENV/bin/vllm" serve "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --host 127.0.0.1 --port "$PORT" \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-num-seqs "$MAX_SEQS" \
  --enable-prefix-caching \
  --generation-config vllm \
  --seed 2439 \
  --structured-outputs-config '{"backend": "xgrammar"}' \
  "$@"
