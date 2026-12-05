#!/usr/bin/env bash
# Tier 1: 1x RTX 3090 (24 GB SM86) - Strata (qwen4-opt) UD-IQ4_XS, 256K int8 KV + CPU Vision + Q4_0 MTP
# Verified: 330.1 code / 260.5 tech / 241.8 prose tok/s, 36/36 (100%) 240K recall, 99.01% GSM8K, 87.20% HumanEval+, 8/8 CRUD-Bench
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
STRATA_DIR="${STRATA_DIR:-/path/to/strata-qwen4}"
MODELS_DIR="${MODELS_DIR:-/path/to/models/qwen4-gguf}"
CONFIG_DIR="${CONFIG_DIR:-$(cd "$(dirname "$0")/../configs" && pwd)}"
LOGS_DIR="${LOGS_DIR:-/path/to/logs}"
PORT="${PORT:-8014}"

mkdir -p "$LOGS_DIR"

docker run -d --name qwen4-1x-strata \
  --gpus "device=${GPU_ID}" \
  --network host \
  --ipc=host \
  --ulimit memlock=-1 \
  --entrypoint "" \
  -w /src/terminal \
  -e STRATA_VERIFY_DEVICE_HITS=1 \
  -v "${STRATA_DIR}:/src" \
  -v "${MODELS_DIR}:/models:ro" \
  -v "${CONFIG_DIR}:/cfg:ro" \
  -v "${LOGS_DIR}:/logs" \
  vllm/vllm-openai:qwen4 \
  python3 -m serve.server \
    --engine strata \
    --config /cfg/strata-qwen4-1x.json \
    --host 127.0.0.1 \
    --port "${PORT}"
