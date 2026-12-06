#!/usr/bin/env bash
# Wave 2 SM86 4x Unquantized BF16 Champion: 4x RTX 3090 (2x NVLink4 pairs, 96 GB SM86, 330 W/card)
# Qwen/Qwen4-35B-A3B (100% unquantized BF16 target weights, NO QWEN4_W8, NO HiSparse) + EP=4 + lossless v4 kernels
# Clean OOM-free 64K Lossless BF16 KV (73,777 tokens, 1.13x @ 64K) + Vision + DFlash2 k=7 (SM86 Humming FP8 draft head)
# Verified: 10.41-10.82 ms/step, 475.4 code, SB 242.5/381.7/360.7/156.2 (0 fails),
#           LMX APPROVED 288.1 R1 / 288.3 C1, 48/48 (100%) 48K recall, NLL 0.9790 (96.27% top-1), 68 C max
set -euo pipefail

GPUS="${GPUS:-0,1,2,3}"
HF_CACHE="${HF_CACHE:-/path/to/huggingface/hub}"
OVERLAY="${OVERLAY:-/path/to/qwen4-opt-v4}"
VLLM_SITE="/usr/local/lib/python3.14/dist-packages/vllm"
PORT="${PORT:-8000}"

docker run -d --name qwen4-4x-bf16-ep4-64k \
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
  -e VLLM_QWEN4_HC_COMBINE_NORM_V2=1 \
  -e QWEN4_GDN86=1 \
  -e QWEN4_QSA86=1 \
  -v "${HF_CACHE}:/root/.cache/huggingface/hub" \
  -v "${OVERLAY}:${VLLM_SITE}:ro" \
  vllm/vllm-openai:qwen4 \
  Qwen/Qwen4-35B-A3B \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --trust-remote-code \
  --dtype bfloat16 \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.98 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 4096 \
  --compilation-config.max_cudagraph_capture_size=32 \
  --enable-prefix-caching \
  --kv-cache-dtype bfloat16 \
  --engram-config.cpu_offload true \
  --disable-custom-all-reduce \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"dflash","model":"RadixArk/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7}'
