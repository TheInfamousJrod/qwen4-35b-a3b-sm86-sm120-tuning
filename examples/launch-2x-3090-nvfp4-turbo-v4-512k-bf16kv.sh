#!/usr/bin/env bash
# Wave 2 SM86 2x Champion: 2x RTX 3090 NVLink4 (48 GB SM86, 330 W/card)
# RadixArk/Qwen4-35B-A3B-NVFP4 + SM86 Turbo v4 (INT8 w8dense + hcfuse + hc_combine_norm v2 + gdn86 + qsa86 + moefast)
# Unlocks FULL 512K Lossless BF16 KV (601,998 tokens, 1.15x @ 512K) + Vision + DFlash2 k=7 (up from 480K)
# Verified: 7.84-8.04 ms/step, SB 339.8/526.9/679.0/208.4, LMX APPROVED 370.0 R1 / 411.0 C1,
#           78/78 (100%) 496K recall (385.6 tok/s, 0.231s warm TTFT), 74.30% MMLU, 99.0% GSM8K, 68 C max
set -euo pipefail

GPUS="${GPUS:-0,1}"
HF_CACHE="${HF_CACHE:-/path/to/huggingface/hub}"
OVERLAY="${OVERLAY:-/path/to/qwen4-opt-v4}"
VLLM_SITE="/usr/local/lib/python3.14/dist-packages/vllm"
PORT="${PORT:-8000}"

docker run -d --name qwen4-2x-nvfp4-v4-512k \
  --gpus "device=${GPUS}" \
  --ipc=host \
  --network host \
  --shm-size 32g \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e NCCL_IB_DISABLE=1 \
  -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_TP2_NVLINK=1 \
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
  -e QWEN4_MOEFAST=1 \
  -v "${HF_CACHE}:/root/.cache/huggingface/hub" \
  -v "${OVERLAY}:${VLLM_SITE}:ro" \
  vllm/vllm-openai:qwen4 \
  RadixArk/Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --trust-remote-code \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --max-model-len 524288 \
  --gpu-memory-utilization 0.95 \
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
