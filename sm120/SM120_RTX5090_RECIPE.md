# Qwen4-35B-A3B SM120 Blackwell (1x RTX 5090 32 GB) Tuning & Launch Recipe

Reproducible bare-metal serving recipe for `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` on a single 32 GB NVIDIA RTX 5090 (SM120 Blackwell) with full **1,048,576-token (1M) context and native Vision enabled** (`1,117,967` KV tokens, `1.07x` 1M headroom) at **639.4 tok/s** LocalMaxxing `reasoning-v1` (verified), **691.7 tok/s** code archetype, **1,029.5 tok/s** SPEED-Bench `1k c4`, **1,418.5 tok/s** LocalMaxxing `code-v1 c4`, **100% (84/84)** cold and warm recall through `1,008K`, and **0.9776 NLL** (`+0.0018` vs 6x unquantized BF16 `0.9758`).

---

## 1. Hardware & Memory Boundaries

- **GPU:** 1x NVIDIA GeForce RTX 5090 (32,607 MiB GDDR7, SM120 Blackwell, power cap strictly `<= 575 W`, thermal guard `<= 80 C`).
- **Host RAM:** Minimum 32 GB free DDR4/DDR5 (128 GB recommended) to hold the `19.07 GiB` FP8 Per-Layer Embedding (PLE) table in Transparent Huge Pages (`use_thp: true`), plus bit-exact UVA host-mapped `embed_tokens` and DFlash2 `candidate_selector`. Set `ulimit -l unlimited` so `mlock` / pinned UVA buffers do not fail.
- **Why NVFP4 instead of official FP8 on 1x 32 GB GPU:** `Qwen/Qwen4-35B-A3B-FP8` totals `56.025 GiB` minus `19.074 GiB` FP8 PLE = `36.95 GiB` GPU weights (`36.12 GiB` text-only without the `0.83 GiB` Vision encoder), exceeding 32 GB VRAM by `4.3` to `5.1 GiB` before KV cache or CUDA graphs. `RadixArk/Qwen4-35B-A3B-NVFP4` reduces GPU weights to `22.97 GiB` with Vision (`22.14 GiB` text-only), fitting cleanly alongside online FP8 dense projections, DFlash2, and a 1.12M-token NVFP4 QSA KV cache.

---

## 2. Core SM120 Findings

1. **`--moe-backend marlin` (W4A16) beats `flashinfer_b12x` (W4A4) on 1x RTX 5090 in both decode speed and quality:**
   At `c=1..4` decode (`M=8..32`), 256-expert MoE processes ~1 token per active expert and is strictly memory-bandwidth bound. Marlin W4A16 skips FP4 activation quantization and routing overhead, cutting verifier step time from `5.68 ms` to `5.26 ms` (`+7.8%`), reducing board power by `~35 W`, lifting DFlash2 acceptance length by `+10.5%` (`3.32 -> 3.67`, since BF16 activations match the DFlash2 training target), and slashing NLL drift by `12x` (`0.9970 -> 0.9776`, only `+0.0018` above 6x BF16 `0.9758`). Use `flashinfer_b12x` only if long-prompt cold prefill throughput (`35.6K` vs `24.9K tok/s`) is your sole priority.
2. **RadixArk `mix` DFlash2 tap (`block_input.clone()`) vs `_hc_stream_mean`:**
   Capturing the fused hyperconnection input (`QWEN4_DFLASH_TAP=mix`) instead of averaging across streams boosts code decode from `348.3` to `720.8 tok/s` (`+107%`), technical analysis `+82.6%`, prose `+29.6%`, and `c=4` aggregate `+168.8%` at identical step latency.
3. **Full 1M Context + Vision on 32 GB (`vllm#72087` + `vllm#72097` + online FP8 `s6`):**
   Combining the native SM120 Triton NVFP4 QSA KV kernel (`6.9 us/layer`), the `customize_spec` KV page-size fix (eliminating `43.75%` padding waste), and online per-channel FP8 `s6` quantization on dense attention/output projections unlocks `1,117,967` KV tokens (`1.07x` @ 1M) with Vision ON (`1,351,198` KV tokens / `1.29x` @ 1M text-only). Without online FP8 `s6`, pure BF16 dense caps at `511K` tokens.
4. **DFlash2 `k=7` vs `k=8` and BF16 vs FP8 Hyperconnections:**
   `k=7` (the trained block size) strictly beats `k=8` (`5.26` vs `5.86 ms/step`, avoiding `c=4` collapse). Keeping Hyperconnection weights in CuTe-DSL BF16 (`VLLM_QWEN4_HC_FP8_WEIGHTS=0`) beats 2-kernel Triton FP8 HC on code throughput and latency.

---

## 3. Bare-Metal Python Environment

```bash
python3.12 -m venv /path/to/qwen4-5090/.venv-qwen4
source /path/to/qwen4-5090/.venv-qwen4/bin/activate

# Verified SM120 stack (CUDA 13.x / Driver 595.99.02+)
# torch==2.14.0+cu132, vllm==0.35.0rc1.dev318+g281bfa5e3, transformers==5.25.1
# flashinfer-python==0.7.6.post1, flashinfer-cubin==0.7.6.post1
# flashinfer-jit-cache-sm120f==0.7.6.post1+cu130
# nvidia-cutlass-dsl==4.8.0, triton==3.8.0, humming-kernels==0.1.20, quack-kernels==0.6.5
vllm download-kernels
```

Download checkpoints to your Hugging Face cache:

```bash
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2
```

---

## 4. SM120 Turbo Marlin Overlay Patch Stack

Copy `site-packages/vllm` to `/path/to/overlay_sm120_turbo/vllm` (leaving stock `site-packages` untouched) and apply these non-overlapping changes via `PYTHONPATH=/path/to/overlay_sm120_turbo`:

1. **DFlash2 RadixArk `mix` tap + SM120 DFlash2 FP8 dense body + UVA selector (`vllm/models/qwen4_exp/nvidia/model.py`, `vllm/model_executor/models/qwen3_dflash.py`, `vllm/v1/worker/gpu/spec_decode/dflash/{config,utils}.py`):**
   - Default hidden-state tap to `block_input.clone()` (`QWEN4_DFLASH_TAP=mix`).
   - Enable `VLLM_DFLASH2_FP8_DENSE=1` and bit-exact UVA host offload for `embed_tokens` (`VLLM_UVA_EMBED_TOKENS=1`) and DFlash2 `candidate_selector` (`VLLM_UVA_DFLASH2_SELECTOR=1`).
2. **Native SM120 Triton NVFP4 QSA KV (`vllm#72087`, `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py`, `vllm/models/qwen4_exp/nvidia/qsa.py`, `vllm/models/qwen4_exp/amd/qsa.py`, `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py`):**
   - Adds the `6.9 us/layer` SM120 Triton NVFP4 QSA cache-update and attention path.
3. **NVFP4 QSA KV Page-Size Alignment Fix (`vllm#72097`, `vllm/models/qwen4_exp/nvidia/qsa.py`):**
   - Implements `Qwen4ExpQSABackend.customize_spec` and registers the QSA KV owner before the indexer, eliminating `43.75%` KV memory padding overhead.
4. **Hybrid Online FP8 `s6` Linear (`vllm/model_executor/layers/quantization/online/fp8.py`, `_fp8_w8a16_triton.py`, `vllm/envs.py`):**
   - Uses custom Triton W8A16 for decode (`M <= 24`, controlled by `VLLM_FP8_TRITON_W8A16_MAX_M=24`) and Cutlass W8A8 for prefill (`M > 24`), reclaiming ~2.45 GiB VRAM with negligible latency overhead.
5. **SM120 CuTe-DSL `SkinnyGemm` + `HcUp`/`HcDownSilu` Split-K=2 (`vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`, `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py`):**
   - Adds empirically cold-L2 CUDA-graph tuned `(2048, 512)` `shared_expert.down_proj` SM120 plan (`4.01 -> 2.91 us` at M=8) alongside `HcUp`/`HcDownSilu` split-K=2 tuning.
6. **PLE Transparent Huge Pages (`vllm/models/qwen4_exp/common/ngram_embedding.py`):**
   - Backs the `19.07 GiB` CPU-pinned FP8 PLE buffer with 2 MB THP (`madvise(MADV_HUGEPAGE)`) when `--engram-config '{"cpu_offload":true,"use_thp":true}'` is passed.
7. **Upstream FlashInfer SM120 Fixes (applied in `.venv-qwen4` `flashinfer` headers):**
   - `flashinfer#10427` (SM12x NVFP4 Q0 route out-of-bounds fix) and `flashinfer#10423` (3 `nvfp4_attention_sm120` header fixes).

---

## 5. Champion Launch Command (1M Context + Vision ON)

```bash
export VENV=/path/to/qwen4-5090/.venv-qwen4
export OVERLAY=/path/to/overlay_sm120_turbo
export SITE="$VENV/lib/python3.12/site-packages"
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

"$VENV/bin/python" -m vllm.entrypoints.openai.api_server \
  --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --served-model-name RadixArk/Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 8014 \
  --trust-remote-code \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --quantization modelopt_mixed \
  --moe-backend marlin \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --mamba-ssm-cache-dtype bfloat16 \
  --engram-config '{"cpu_offload":true,"use_thp":true}' \
  --max-model-len 1048576 \
  --gpu-memory-utilization 0.975 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 4096 \
  --limit-mm-per-prompt '{"image": 2, "video": 0}' \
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
```

### Text-Only 1M Headroom Variant (`1,351,198` KV Tokens / `1.29x` @ 1M)

Replace `--limit-mm-per-prompt '{"image": 2, "video": 0}'` with `--language-model-only` to reclaim `0.83 GiB` from the Vision encoder and expand the NVFP4 QSA KV pool to `1,351,198` tokens (`8.39 GiB` KV).

---

## 6. Optional Water-Cooled Overclock & ECC Jitter Check

Always keep the RTX 5090 power cap at or below the factory `575 W` limit (`nvidia-smi -pl 575`) and enforce an `80 C` thermal ceiling:

- **Verified Water-Cooled Profile:** `gpc=+300 MHz`, `mem=+5500` (`16,551 MHz` GDDR7, `1,813.7 GB/s` 512 MB streaming copy vs `1,525.6 GB/s` stock, `+18.9%`), locked graphics clock window `nvidia-smi -lgc 2400,3400`, power limit `575 W`.
- **Sustained GDDR7 ECC Replay Gate:** Always validate memory OC under real sustained decode (8 consecutive 384-token greedy decodes), not just a brief bandwidth microbenchmark. On our verified card, `champ_marlin_1m_vision_oc` held `189.95 steps/s` median with **`1.08 steps/s` (`0.57%`) total spread** at `41 C` (`52 C` max across the full 1M recall + SPEED-Bench + MMLU + GSM8K battery), proving zero silent GDDR7 ECC retries.
