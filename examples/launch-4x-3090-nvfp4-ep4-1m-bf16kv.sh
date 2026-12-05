#!/usr/bin/env bash
# Tier 3 Champion: 4x RTX 3090 (2x NVLink4 pairs over PCIe, 96 GB SM86)
# RadixArk/Qwen4-35B-A3B-NVFP4 + EP=4 + Turbo v3 + DFlash2 k=7 + Full Native 1M Unquantized BF16 KV + Vision
# Verified: 619.3 code (quick) / 252.0 tech / 237.1 prose tok/s (8.70-8.76 ms/step),
#           SPEED-Bench 1k 310.2/508.3/679.9, 16k 190.9, LMX R1 351.5 (mean 367.2) / C1 364.9,
#           1M cold prefill 8,414 tok/s, 1M decode 284.4 tok/s, warm 1M TTFT 0.307s,
#           1,075,390 BF16 KV tokens, 42/42 (100%) 1M recall, 89.63% HumanEval+, 98.0% GSM8K, 93.75% CRUD-Bench
set -euo pipefail

# Order GPUs as PairA_0,PairA_1,PairB_0,PairB_1 for NVLink4 hierarchical collectives.
# For non-NVLink 4x PCIe rigs, replace VLLM_TP4_* flags with VLLM_PCIE_COMM=1.
GPUS="${GPUS:-0,1,2,3}"
HF_CACHE="${HF_CACHE:-/path/to/huggingface/hub}"
OVERLAY="${OVERLAY:-/path/to/qwen4-opt-v3}"
VLLM_SITE="/usr/local/lib/python3.14/dist-packages/vllm"
PORT="${PORT:-8000}"

docker run -d --name qwen4-4x-nvfp4-ep4-1m \
  --gpus "device=${GPUS}" \
  --ipc=host \
  --network host \
  --shm-size 32g \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e NCCL_IB_DISABLE=1 \
  -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_TP4_HIERAR=1 \
  -e VLLM_TP4_HIER=1 \
  -e VLLM_TP4_HIER2SM=1 \
  -e VLLM_TP4_BLOCKS_H2SM=2 \
  -e VLLM_TP4_HIER_CE=1 \
  -e VLLM_TP4_CE_MIN_BYTES=262144 \
  -e VLLM_TP4_AG_CE=1 \
  -e VLLM_TP4_AG_CE_MIN_BYTES=262144 \
  -e VLLM_TP4_BLOCKS_AG=8 \
  -e VLLM_TP4_BLOCKS_HIER=32 \
  -e VLLM_DFLASH_LM_HEAD_QUANT=fp8 \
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
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --max-model-len 1048576 \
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
