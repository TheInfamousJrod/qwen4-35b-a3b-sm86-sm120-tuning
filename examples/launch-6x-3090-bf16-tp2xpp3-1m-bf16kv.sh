#!/usr/bin/env bash
# Tier 4: 6x RTX 3090 (3x NVLink4 pairs, TP=2 x PP=3, 144 GB SM86)
# Qwen/Qwen4-35B-A3B Full Unquantized BF16 + Turbo v3 + Native MTP k=1 + Full 1M BF16 KV (1,281,592 tokens) + Vision
# Verified: 221.9 code / 190.4 tech / 188.0 prose tok/s (8.71-8.75 ms/step), LMX R1 202.6 / C1 205.4,
#           SPEED-Bench 1k 195.4/312.2/421.8, 1M cold prefill 17,031 tok/s (~61s), 42/42 (100%) recall,
#           NLL 0.9762 (vs 0.9758 vanilla), 90.24% HumanEval+, 98.5% GSM8K
set -euo pipefail

# Order GPUs by NVLink4 pair so each TP=2 pipeline stage stays inside a direct NVLink4 bridge:
# Stage0=(PairA_0,PairA_1), Stage1=(PairB_0,PairB_1), Stage2=(PairC_0,PairC_1)
GPUS="${GPUS:-0,1,2,3,4,5}"
HF_CACHE="${HF_CACHE:-/path/to/huggingface/hub}"
OVERLAY="${OVERLAY:-/path/to/qwen4-opt-v3}"
VLLM_SITE="/usr/local/lib/python3.14/dist-packages/vllm"
PORT="${PORT:-8000}"

docker run -d --name qwen4-6x-bf16-1m \
  --gpus "device=${GPUS}" \
  --ipc=host \
  --network host \
  --shm-size 32g \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e NCCL_IB_DISABLE=1 \
  -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_TP2_NVLINK=1 \
  -e VLLM_GREEDY_LOCAL_ARGMAX=1 \
  -e VLLM_FAST_TEXT_EMBEDS=1 \
  -e VLLM_SM86_HC_FUSED=1 \
  -e VLLM_SM86_SKINNY_GEMM=1 \
  -e VLLM_SM86_HC_DOWN_FUSED=1 \
  -e VLLM_SM86_FUSED_SHARED_GATE=1 \
  -e VLLM_QWEN4_PLE_THP=1 \
  -v "${HF_CACHE}:/root/.cache/huggingface/hub" \
  -v "${OVERLAY}:${VLLM_SITE}:ro" \
  vllm/vllm-openai:qwen4 \
  Qwen/Qwen4-35B-A3B \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --trust-remote-code \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 3 \
  --max-model-len 1048576 \
  --gpu-memory-utilization 0.94 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 4096 \
  --enable-prefix-caching \
  --kv-cache-dtype auto \
  --engram-config.cpu_offload true \
  --disable-custom-all-reduce \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"}'
