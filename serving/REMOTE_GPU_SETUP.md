# Running the LLM on a second PC (RTX 3060 12 GB) for the final runs

The harness stays on this laptop; only the LLM server moves. Nothing else changes: every run records which
server, model and vLLM version answered (`results/runs/*/meta.json -> llm_server`).

## Why

| | RTX 4060 Laptop (8 GB, ~6 GB free) | RTX 3060 (12 GB) |
|---|---|---|
| Model that fits mem0's ~10k-token prompts | Qwen2.5-3B-Instruct-AWQ | Qwen2.5-7B-Instruct-AWQ |
| Weights / KV cache | 1.95 GiB / 3.1 GiB (88k tokens) | ~5.6 GiB / ~4 GiB (~70k tokens at 57 KB/token) |

## On the 3060 PC (once, ~30 min)

1. Install WSL2 with Ubuntu (PowerShell as admin): `wsl --install -d Ubuntu-24.04`, reboot, create a user.
2. Check the GPU is visible inside Ubuntu: `nvidia-smi` (needs a current NVIDIA Windows driver; no CUDA install in WSL).
3. Install vLLM:
   ```bash
   sudo apt update && sudo apt install -y python3-venv
   python3 -m venv ~/vllm && ~/vllm/bin/pip install -U pip && ~/vllm/bin/pip install vllm==0.34.0
   ```
4. Start the server (first start downloads ~5.6 GB):
   ```bash
   ~/vllm/bin/vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --served-model-name qwen2.5-7b-awq \
     --host 0.0.0.0 --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.85 \
     --max-num-seqs 32 --enable-prefix-caching --generation-config vllm --seed 2439 \
     --api-key "<pick-a-long-random-string>"
   ```
   If the 3060 also drives a monitor and startup fails with out-of-memory, lower `--gpu-memory-utilization` to 0.80.
5. Let the laptop reach it. WSL2 hides behind NAT, so forward the port on the 3060 PC (PowerShell as admin):
   ```powershell
   $ip = (wsl hostname -I).Split(" ")[0]
   netsh interface portproxy add v4tov4 listenport=8000 listenaddress=0.0.0.0 connectport=8000 connectaddress=$ip
   New-NetFirewallRule -DisplayName "vLLM 8000 (LAN)" -Direction Inbound -LocalPort 8000 -Protocol TCP -Action Allow -Profile Private
   ```
   Keep this on your home network only (firewall profile Private). The `--api-key` stops anyone else on the LAN from using it.
   Remove later with `netsh interface portproxy delete v4tov4 listenport=8000 listenaddress=0.0.0.0` and
   `Remove-NetFirewallRule -DisplayName "vLLM 8000 (LAN)"`.

## On this laptop

1. Find the 3060 PC's LAN address (on that PC: `ipconfig` -> IPv4, e.g. 192.168.1.42).
2. Copy `configs/kt3_run.json` to `configs/kt3_run_7b.json` and change: `base_url` -> `http://192.168.1.42:8000/v1`,
   `model` -> `Qwen/Qwen2.5-7B-Instruct-AWQ`, `served_model_name` -> `qwen2.5-7b-awq`, `config_version` -> `kt3-1.1-7b`.
3. Set the key for the client: `export MEMSVC_LLM_API_KEY=<the same string>` (LLM client, mem0 and the benchmark all read it).
4. Run as usual with `--config configs/kt3_run_7b.json`. The preflight check refuses to start if the server
   does not serve the configured model.
