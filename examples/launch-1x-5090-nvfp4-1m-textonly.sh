#!/usr/bin/env bash
# SM120 Blackwell Text-Only 1M Headroom Variant: 1x RTX 5090 (32 GB, <= 575 W)
# Drops 0.83 GiB vision encoder via --language-model-only -> 1,351,198 NVFP4 QSA KV tokens (1.29x @ 1M)
set -euo pipefail

VENV="${VENV:-/path/to/qwen4-5090/.venv-qwen4}"
OVERLAY="${OVERLAY:-/path/to/overlay_sm120_turbo}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8014}"

SITE="$VENV/lib/python3.12/site-packages"
export CUDA_HOME="$SITE/nvidia/cu13"
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$(find "$SITE/nvidia" -maxdepth 2 -type d -name lib | paste -sd: -)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$OVERLAY"

export FLASHINFER_CUDA_ARCH_LIST="12.0f"
export TORCH_CUDA_ARCH_LIST="12.0"
export FLASHINFER_DISABLE_VERSION_CHECK=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENGINE_READY_TIMEOUT_S=900
export VLLM_NO_USAGE_STATS=1
export VLLM_USE_DEEP_GEMM=0
export VLLM_MOE_USE_DEEP_GEMM=0
export VLLM_USE_RUST_FRONTEND=1

export QWEN4_DFLASH_TAP=mix
export VLLM_DFLASH2_FP8_DENSE=1
export VLLM_FP8_TRITON_W8A16_MAX_M=24
export VLLM_UVA_EMBED_TOKENS=1
export VLLM_UVA_DFLASH2_SELECTOR=1

exec "$VENV/bin/python" -m vllm.entrypoints.openai.api_server \
  --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --served-model-name RadixArk/Qwen4-35B-A3B-NVFP4 \
  --host "$HOST" --port "$PORT" \
  --trust-remote-code \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --quantization modelopt_mixed \
  --moe-backend marlin \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --mamba-ssm-cache-dtype bfloat16 \
  --engram-config '{"cpu_offload":true,"use_thp":true}' \
  --language-model-only \
  --max-model-len 1048576 \
  --gpu-memory-utilization 0.975 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 4096 \
  --enable-prefix-caching \
  --disable-extensible-kv-cache \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --enable-prompt-tokens-details \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --cudagraph-capture-sizes 1 2 4 8 16 24 32 40 48 56 64 \
  --quantization-config '{"targets":{"*lm_head":"fp8_per_channel","*linear_attn.in_proj_qkvz":"fp8_per_channel","*linear_attn.out_proj":"fp8_per_channel","*self_attn.qkv_proj":"fp8_per_channel","*indexer.index_qk_proj":"fp8_per_channel","*self_attn.o_proj":"fp8_per_channel","*ple.kv_proj":"fp8_per_channel"}}' \
  --speculative-config '{"method":"dflash","model":"RadixArk/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16"}'
