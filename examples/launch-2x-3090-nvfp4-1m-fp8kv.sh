#!/usr/bin/env bash
# Tier 2B: 2x RTX 3090 NVLink4 (48 GB SM86) - Full Native 1M Context (1,061,083 FP8 KV tokens, text-only)
# Drops 0.83 GiB vision encoder via --language-model-only to unlock full 1,048,576 context on 2x 24 GB GPUs.
# Verified: 338.4 tok/s LMX code-v1 (peak 388.4), 293.7 tok/s LMX reasoning-v1
set -euo pipefail

GPUS="${GPUS:-0,1}"
HF_CACHE="${HF_CACHE:-/path/to/huggingface/hub}"
OVERLAY="${OVERLAY:-/path/to/qwen4-opt-v3}"
VLLM_SITE="/usr/local/lib/python3.14/dist-packages/vllm"
PORT="${PORT:-8000}"

docker run -d --name qwen4-2x-nvfp4-1m \
  --gpus "device=${GPUS}" \
  --ipc=host \
  --network host \
  --shm-size 32g \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e NCCL_IB_DISABLE=1 \
  -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_TP2_NVLINK=1 \
  -e VLLM_DFLASH_LM_HEAD_QUANT=nvfp4 \
  -e VLLM_GREEDY_LOCAL_ARGMAX=1 \
  -e VLLM_FUSED_TOPK_AG=1 \
  -e VLLM_FAST_TEXT_EMBEDS=1 \
  -e VLLM_TRITON_SWA_3D=1 \
  -e VLLM_SM86_HC_FUSED=1 \
  -e VLLM_SM86_SKINNY_GEMM=1 \
  -e VLLM_SM86_HC_DOWN_FUSED=1 \
  -e VLLM_SM86_FUSED_SHARED_GATE=1 \
  -e VLLM_QWEN4_PLE_THP=1 \
  -v "${HF_CACHE}:/root/.cache/huggingface/hub" \
  -v "${OVERLAY}:${VLLM_SITE}:ro" \
  vllm/vllm-openai:qwen4 \
  RadixArk/Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --trust-remote-code \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --language-model-only \
  --max-model-len 1048576 \
  --block-size 1152 \
  --gpu-memory-utilization 0.96 \
  --max-num-seqs 2 \
  --max-num-batched-tokens 4096 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --engram-config.cpu_offload true \
  --disable-custom-all-reduce \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"dflash","model":"RadixArk/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16"}'
