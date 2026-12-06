#!/usr/bin/env bash
# Wave 2 SM86 Champion: 4x RTX 3090 (2x NVLink4 pairs, 96 GB SM86, 330 W/card)
# RadixArk/Qwen4-35B-A3B-NVFP4 + EP=4 + SM86 Turbo v4 (INT8 w8dense + hcfuse + hc_combine_norm v2 + gdn86 + qsa86)
# + DFlash2 k=7 (mix tap + SM86 Humming W8A16 FP8 draft head) + 1M Lossless BF16 KV (1,134,607 tokens) + Vision
# Verified: 7.73-7.87 ms/step, 634.3 code (probe 680.1), SB 334.1/542.0/706.4/206.2,
#           LMX APPROVED 367.5 R1 / 439.8 C1, 84/84 (100%) 1M recall (398.8 dec, 0.366s warm TTFT),
#           73.86% MMLU, 98.5% GSM8K, 91.46% HumanEval+ (150/164), 4/4 agentic+vision, 75 C max
set -euo pipefail

GPUS="${GPUS:-0,1,2,3}"
HF_CACHE="${HF_CACHE:-/path/to/huggingface/hub}"
OVERLAY="${OVERLAY:-/path/to/qwen4-opt-v4}"
VLLM_SITE="/usr/local/lib/python3.14/dist-packages/vllm"
PORT="${PORT:-8000}"

docker run -d --name qwen4-4x-nvfp4-ep4-v4-1m \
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
  -e QWEN4_DFLASH_TAP=mix \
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
  -e QWEN4_SKINNY86=1 \
  -e QWEN4_W8=gdn,qsa,hc,shared,mtpfc \
  -e QWEN4_HCFUSE=1 \
  -e VLLM_QWEN4_HC_COMBINE_NORM_V2=1 \
  -e QWEN4_GDN86=1 \
  -e QWEN4_QSA86=1 \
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
