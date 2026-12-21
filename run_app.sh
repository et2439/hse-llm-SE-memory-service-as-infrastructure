#!/usr/bin/env bash
# Launch the console assistant with memory (app/chat.py) in one command.
#
#   ./run_app.sh                                   # chat as $USER, memory in ~/.memsvc-app
#   ./run_app.sh --user alice                      # any app.chat options are passed through
#   ./run_app.sh --user demo --data /tmp/memsvc-demo --script app/demo.txt   # scripted demo
#   ./run_app.sh --stop-server                     # stop the model server and free the GPU
#
# What it does:
#   1. finds a Python environment with the project's dependencies: $MEMSVC_PYTHON, ~/.venvs/memsvc,
#      ./.venv, or `uv run` if uv is installed;
#   2. checks the model server at 127.0.0.1:8000; if it is not running, starts serving/serve_vllm.sh in the
#      background (vLLM from $VLLM_VENV, default ~/.venvs/vllm; log in ~/.cache/memsvc/vllm.log) and waits
#      until it answers;
#   3. starts the chat with mem0 telemetry off.
set -euo pipefail
cd "$(dirname "$0")"

URL="http://127.0.0.1:${PORT:-8000}/v1/models"
VLLM_VENV="${VLLM_VENV:-$HOME/.venvs/vllm}"
LOG_DIR="$HOME/.cache/memsvc"
LOG="$LOG_DIR/vllm.log"

server_up() { curl -s -m 3 "$URL" >/dev/null 2>&1; }

if [[ "${1:-}" == "--stop-server" ]]; then
  if pkill -f "vllm serve"; then echo "Model server stopped."; else echo "Model server was not running."; fi
  exit 0
fi

# 1. Python environment
if [[ -n "${MEMSVC_PYTHON:-}" ]]; then
  PY=("$MEMSVC_PYTHON")
elif [[ -x "$HOME/.venvs/memsvc/bin/python" ]]; then
  PY=("$HOME/.venvs/memsvc/bin/python")
elif [[ -x ".venv/bin/python" ]]; then
  PY=(".venv/bin/python")
elif command -v uv >/dev/null 2>&1; then
  PY=(uv run --frozen --extra memory python)
else
  cat >&2 <<'EOF'
No Python environment with the project's dependencies was found. Create one, for example:
  curl -LsSf https://astral.sh/uv/install.sh | sh      # install uv
  uv sync --frozen --extra memory                     # creates ./.venv from uv.lock
or point MEMSVC_PYTHON at an existing interpreter.
EOF
  exit 1
fi

# 2. Model server
if ! server_up; then
  if [[ ! -x "$VLLM_VENV/bin/vllm" ]]; then
    echo "The model server is not running and vLLM was not found in $VLLM_VENV." >&2
    echo "Install it (python3 -m venv $VLLM_VENV && $VLLM_VENV/bin/pip install vllm) or set VLLM_VENV." >&2
    exit 1
  fi
  if pgrep -f "vllm serve" >/dev/null; then
    echo "The model server is starting (another launch is in progress)..."
  else
    mkdir -p "$LOG_DIR"
    echo "Starting the model server (Qwen3-8B on vLLM), log: $LOG"
    VENV="$VLLM_VENV" MODEL="${MODEL:-Qwen/Qwen3-8B-AWQ}" SERVED_NAME="${SERVED_NAME:-qwen3-8b-awq}" \
      GPU_UTIL="${GPU_UTIL:-0.88}" nohup ./serving/serve_vllm.sh >"$LOG" 2>&1 &
  fi
  printf "Waiting for the model server"
  for _ in $(seq 1 60); do
    if server_up; then break; fi
    if ! pgrep -f "vllm serve" >/dev/null; then
      echo; echo "The model server exited. Last lines of $LOG:" >&2; tail -n 20 "$LOG" >&2; exit 1
    fi
    printf "."; sleep 5
  done
  echo
  server_up || { echo "The model server did not become ready in 5 minutes, see $LOG" >&2; exit 1; }
fi

# 3. Chat
export MEM0_TELEMETRY="${MEM0_TELEMETRY:-False}"
exec "${PY[@]}" -m app.chat "$@"
