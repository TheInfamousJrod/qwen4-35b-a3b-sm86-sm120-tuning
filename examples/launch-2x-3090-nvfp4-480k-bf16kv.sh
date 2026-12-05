#!/usr/bin/env bash
# Tier 2A: 2x RTX 3090 NVLink4 (48 GB SM86) - RadixArk/Qwen4-35B-A3B-NVFP4 + Turbo v3 + DFlash2 k=7
# 480K unquantized BF16 KV (505,946 KV tokens) + Vision
# Verified: 559.6 code / 232.5 tech / 218.3 prose tok/s, SPEED-Bench 1k 277.7/466.4/652.9, 16k 188.7,
#           39/39 (100%) 464K recall, 89.63% HumanEval+, 99.0% GSM8K, 8/8 (100%) CRUD-Bench
set -euo pipefail

GPUS="${GPUS:-0,1}"
HF_CACHE="${HF_CACHE:-/path/to/huggingface/hub}"
OVERLAY="${OVERLAY:-/path/to/qwen4-opt-v3}"
VLLM_SITE="/usr/local/lib/python3.14/dist-packages/vllm"
PORT="${PORT:-8000}"

# For non-NVLink 2x PCIe rigs, replace VLLM_TP2_NVLINK=1 with VLLM_PCIE_COMM=1
docker run -d --name qwen4-2x-nvfp4-480k \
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
  --max-model-len 491520 \
  --gpu-memory-utilization 0.94 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 4096 \
  --enable-prefix-caching \
  --kv-cache-dtype bfloat16 \
  --engram-config.cpu_offload true \
  --disable-custom-all-reduce \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"dflash","model":"RadixArk/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7}'
