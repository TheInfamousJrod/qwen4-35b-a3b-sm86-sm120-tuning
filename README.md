# Qwen4-35B-A3B Tuning Toolkit (SM86 RTX 3090 & SM120 RTX 5090)

First-principles vLLM optimization overlay (`Turbo v3`), multi-tier serving recipes, and verified speed + quality benchmarks for **Qwen4-35B-A3B** across consumer Ampere (`1x`, `2x`, `4x`, and `6x RTX 3090`) and Blackwell (`1x RTX 5090`) workstations.

Every kernel in `build_qwen4_overlay_v3.py` is env-var-gated, CUDA-graph safe, and leaves target weights and target logits untouched. On `4x RTX 3090`, `RadixArk/Qwen4-35B-A3B-NVFP4` (`EP=4` + Turbo v3 + `DFlash2 k=7`) reaches **`581.0 tok/s`** on code (`8.64-8.80 ms/step`), **`685.2 tok/s`** aggregate on `SPEED-Bench 1k c4`, **`8,365 tok/s`** 1M cold prefill, **`0.318s`** warm 1M TTFT, and holds **`1,072,039`** unquantized BF16 KV tokens with Vision loaded, matching unquantized `6x BF16` quality (`89.63%` HumanEval+, `98.0%` GSM8K, `93.75%` CRUD-Bench, `100%` 1M needle recall).

---

## Multi-Tier Benchmark Summary (RTX 3090 SM86)

Reference test host: Threadripper PRO 3955WX, 256 GB 8-channel Registered ECC DDR4 @ 2667 MT/s (`~170.7 GB/s`), 6x RTX 3090 24 GB arranged in 3 direct NVLink4 pairs bridged over PCIe Gen4 (`iommu=pt pcie_aspm=off`), thermal ceiling `80 C` (highest measured peak: `75 C`).

### 1. Speed, Concurrency & Long-Context Scaling

| Configuration (GPUs / Engine / Quant / KV / Max Ctx) | KV Pool (Tokens) | Archetypes Code / Tech / Prose (tok/s) | Step Time (ms) | SPEED-Bench 1k c1 / c2 / c4 (tok/s) | SPEED-Bench 16k c1 (tok/s) | LMX R1 / C1 (tok/s) | 10K Prefill (tok/s) | Max-Ctx Prefill / Decode / Warm TTFT | Cold & Warm Recall | Max Temp |
|---|---|---|---|---|---|---|---|---|---|---|
| **1x RTX 3090 Strata `UD-IQ4_XS`** (256K int8 KV + CPU Vision + Q4_0 MTP) | 262,144 | 330.1 / **260.5** / **241.8** | 3.03* | 1-slot FIFO | 3,660 pf (16K) | 298.2 / 296.5 (pk 322.8) | 3,135 | 240K: 2,874 / 224.8 / **0.094s** | 36/36 (100%) | 64 C |
| **2x RTX 3090 vLLM `NVFP4` v3** (480K BF16 KV + Vision + DF2 k=7) | 505,946 | 559.6 / 232.5 / 218.3 | 9.52-9.77 | 277.7 / **466.4** / 652.9 | **188.7** | 333.2 / 326.5 | 13,334 | 464K: 10,559 / **316.3** / 0.184s | 39/39 (100%) | 67 C |
| **2x RTX 3090 vLLM `NVFP4` v3** (1M FP8 KV, text-only + DF2 k=7) | 1,061,083 | - | - | - | - | 293.7 / 338.4 (pk 388.4) | - | 1M fit (`1.01x`) | - | 56 C |
| **4x RTX 3090 vLLM `NVFP4` EP=4 v3** (1M BF16 KV + Vision + DF2 k=7) | 1,072,039 | **581.0** / 232.6 / 236.4 | **8.64-8.80** | **296.9** / 463.3 / **685.2** | 184.8 | **351.5** / 347.0 (probe 446.6) | 12,906 | 1M: 8,365 / 272.1 / **0.318s** | 42/42 (100%) | 75 C |
| **4x RTX 3090 vLLM `FP8` EP=4 v3** (512K BF16 KV + Vision + DF2 k=7) | 743,328 | 579.4 / 209.1 / 214.4 | 9.33-9.57 | 279.7 / 440.5 / 646.2 | 174.8 | 327.3 / **347.5** | 12,421 | 496K: 10,078 / 213.1 / 0.211s | 39/39 (100%) | 72 C |
| **4x RTX 3090 vLLM `FP8` EP=4 v3** (1M FP8 KV + Vision + DF2 k=7) | 1,404,284 | 518.7 / 198.9 / 203.1 | 9.85-10.05 | 274.8 / 444.4 / 623.0 | 183.5 | 282.8 / 321.2 (pk 362.2) | 13,122 | 1M: 8,609 / 254.5 / 0.388s | 42/42 (100%) | 74 C |
| **6x RTX 3090 vLLM `BF16` v3** (TP2xPP3, 1M BF16 KV + Vision + MTP k=1) | 1,281,592 | 221.9 / 190.4 / 188.0 | 8.71-8.75 | 195.4 / 312.2 / 421.8 | 159.5 | 202.6 / 205.4 (pk 212.4) | **15,741** | 1M: **17,031** / 168.2 / 1.208s | 42/42 (100%) | 72 C |

*For Strata, `3.03 ms` is effective per-output-token latency including native MTP acceptance; all vLLM rows show verifier step time (`ms/step`).
*Vanilla vLLM baselines (no spec, stock collectives, no Turbo v3): `4x-FP8` (`146.0 tok/s`, `6.84 ms/step`, `SB 1k=138.9/236.2/413.3`), `2x-NVFP4` (`142.1 tok/s`, `7.04 ms/step`), `6x-BF16` (`122.1 tok/s`, `8.19 ms/step`, `SB 1k=116.7/210.5/322.0`).
*DFlash2 tap note: All SM86 numbers above were measured with `QWEN4_DFLASH_TAP=mix` (default in `patches/qwen4_dflash2_taps.diff`). Upstream `vllm#66787` showed that setting `QWEN4_DFLASH_TAP=streams_mean` (averaging HyperConnection streams before tapping) raises DFlash2 acceptance length by 25-35%; users can test `QWEN4_DFLASH_TAP=streams_mean` directly via env var without rebuilding the overlay.
*`1x RTX 5090 (SM120 Blackwell)` Qwen4-35B-A3B tuning recipes and verified benchmark rows will be added in a follow-up commit once validation completes.*

### 2. Precision Ladder & Quality Gate

| Configuration | Precision (Weights / KV) | Mean NLL (vs 6x BF16) | MMLU-1140 | GSM8K-200 / LMX Shard | HumanEval+ (164Q) | CRUD-Bench | Goldens | Tool / Parallel / JSON / Vision |
|---|---|---|---|---|---|---|---|---|
| **6x Qwen4 `BF16` Vanilla (Ref)** | BF16 / BF16 | **0.9758** (ref) | 72.89% (831/1140) | 97.5% (LMX 97.06%) | 147/164 (89.63%) | - | 14/14 | PASS / PASS / PASS / PASS |
| **6x Qwen4 `BF16` Turbo v3** | BF16 / BF16 | **0.9762** (+0.0004) | 72.72% (829/1140) | 98.5% (LMX 97.06%) | **148/164 (90.24%)** | - | 14/14 (v3 13/14) | PASS / PASS / PASS / PASS |
| **4x Qwen4 `FP8` EP=4 v3 (512K)** | FP8 / BF16 | 0.9795 (EP4 0.9852) | **73.16%** (834/1140) | 98.0% (LMX 99.01%) | 146/164 (89.02%) | 7/8 (87.5%) | 14/14 | PASS / PASS / PASS / PASS |
| **4x Qwen4 `FP8` EP=4 v3 (1M)** | FP8 / FP8 | 0.9849 (EP4 0.9933) | 72.46% (826/1140) | 97.0% | 145/164 (88.41%) | - | 14/14 (v3 13/14) | PASS / PASS / PASS / PASS |
| **4x Qwen4 `NVFP4` EP=4 v3 (1M)** | NVFP4* / BF16 | 0.9825 (+0.0067) | 72.46% (826/1140) | 98.0% | 147/164 (89.63%) | **15/16 (93.75%)** | 13/14 | PASS / PASS / PASS / PASS |
| **2x Qwen4 `NVFP4` v3 (480K)** | NVFP4* / BF16 | 0.9833 (+0.0075) | 72.72% (829/1140) | **99.0%** (0 invalid) | 147/164 (89.63%) | **8/8 (100.0%)** | 14/14 | PASS / PASS / PASS / PASS |
| **1x Qwen4 `Strata` `UD-IQ4_XS`** | IQ4_XS / int8 | n/a (no `/completions`) | n/a | **99.01%** (100/101) | 143/164 (87.20%) | **8/8 (100.0%)** | 14/14 | PASS / PASS / PASS / PASS |

*`RadixArk/Qwen4-35B-A3B-NVFP4` quantizes only the 256 routed MoE experts (`16.88 GiB`, `group_size=16`) while keeping all attention (Gated DeltaNet + QSA), embeddings, `lm_head`, HyperConnections, router, and shared expert in unquantized BF16 (`5.26 GiB`). On SM86, Marlin runs W4A16 with full 16-bit activations, which is why NVFP4 matches 6x BF16 across HumanEval+, MMLU-1140, and GSM8K.

---

## First-Principles SM86 Profiling & Turbo v3 Kernels

Live `torch.profiler` traces on `2x RTX 3090 NVFP4 + DFlash2 k=7` showed `98.7%` GPU utilization (`10.06 / 10.19 ms/step`), with four clear SM86 bottlenecks:

1. **Small-M cuBLAS BF16 GEMMs (`48.0%` of GPU time):** At `M=1..16`, cuBLAS picks poor tile shapes for Qwen4's narrow GDN, QSA, router, shared-expert, and `lm_head` projections. Upstream vLLM ships CuTe-DSL `ShapeDynamicSkinnyGemm`, gated to SM90+ only because of a single `with cute.arch.elect_one():` line.
   - **Fix (`VLLM_SM86_SKINNY_GEMM=1`):** Replace `with cute.arch.elect_one():` with `if (tidx & 31) == 0:` in `_skinny_gemm.py` and register empirically benchmarked RTX 3090 plans in `low_latency_gemm.py` (only shapes that beat cuBLAS inside CUDA graphs: `GDN_ba -50% to -85%`, `GDN/QSA out_proj -18% to -34%`, `Router/Shared -15% to -38%`, `LM_head -10% to -11%`).
2. **80x unfused HyperConnection `down + inject + SiLU` calls (`0.90 ms/step`):** Upstream's CuTe-DSL `hc_down_silu` uses Hopper PDL instructions and is gated to SM90+.
   - **Fix (`VLLM_SM86_HC_DOWN_FUSED=1`):** Two-regime custom op (`torch.ops.vllm.sm86_hc_down_silu`, CUDA-graph safe):
     * `1 <= M <= 4`: PDL-free CuTe-DSL `HcDownSiluFmaSM86` (`-50.2%` at `M=1`, `-32.6%` at `M=2`).
     * `5 <= M <= 32`: Triton split-K Tensor-Core fused `hc_down_silu` (`-16%` at `M=8`, `-44.7%` at `M=32`), preserving padded `N_full=272` (`stride(0) % 8 == 0`).
3. **40x unfused `shared_expert_gate + sigmoid + mul` sequences (`0.58 ms/step`):** Launches 4 tiny kernels per layer (dot + 1-block reduce + sigmoid + mul), competing for SMs alongside parallel Marlin MoE.
   - **Fix (`VLLM_SM86_FUSED_SHARED_GATE=1`):** Single Triton custom op `sm86_fused_shared_gate_mul`, cutting 120 kernel launches/step and removing Marlin SM contention.
4. **4 KB page allocation on the 20-40 GB CPU-pinned PLE table (`21.4s` startup stall + TLB pressure):**
   - **Fix (`VLLM_QWEN4_PLE_THP=1`):** Wires `mmap + MADV_HUGEPAGE + cudaHostRegister` into `Qwen4ExpPLEPinnedHostEmbedding`, dropping host allocation from `21.4s` to `1.9s` (`11x` faster boot) with 2 MB hugepage backing (`AnonHugePages: 20 GB`).

**Leave-one-in ablation on `2x RTX 3090 NVFP4`:** Every single kernel improved step latency monotonically: `10.28 -> 10.15 -> 9.94 -> 9.91 ms/step`, while `c4` aggregate jumped `+94 tok/s` to `954.3 tok/s`.

---

## Cross-Tier Backports

| Discovery | Source Tier | Backport Target | Measured Gain | Status |
|---|---|---|---|---|
| **`--enable-expert-parallel` (`EP=4`)** (64 full 512-col Marlin experts/GPU vs 128-col `TP=4` slice) | `4x NVFP4` (`+32.2%` C1) | `4x Official FP8` (512K BF16 KV & 1M FP8 KV) | 512K: `+15.3%` C1 (`301.5 -> 347.5`), `+6.2%` code (`545.5 -> 579.4`). 1M: `+19.1%` C1 (`269.6 -> 321.2`), `+12.0%` code (`463.1 -> 518.7`). | Kept |
| **Turbo v3 SM86 Kernels** (`SKINNY_GEMM`, `HC_DOWN_FUSED`, `FUSED_SHARED_GATE`, `PLE_THP`) | `2x NVFP4` profiling | `6x Unquantized BF16` (`TP=2 x PP=3`, `MTP k=1`) | Step time `9.45 -> 8.71-8.75 ms` (`-7.8%`), tech `+12.5%` (`169.3 -> 190.4`), prose `+9.7%`, code `+7.5%`, `LMX R1` `+9.3%`, `SB c2` `+11.4%`. | Kept |
| **DDR4 CPU-UVA PLE (`--engram-config.cpu_offload true`)** vs NVMe offload | `4x FP8` + 8-ch DDR4 audit | All vLLM tiers (`2x`, `4x`, `6x`) & Strata `--ple-io ram` | `+3.8%` decode, `+20.3%` 16K prefill vs NVMe offload; zero SSD wear on token path. | Universal default |
| **`--language-model-only`** (drop `0.83 GiB` Vision encoder) | `2x NVFP4` 1M probe | `2x NVFP4` text-only | Fits full native **1M FP8 KV (`1,061,083` tokens)** on `2x RTX 3090` (`338.4` C1). | Optional 2x 1M recipe |

---

## Abandoned Levers (Do Not Retry on SM86)

- `--kv-cache-dtype nvfp4`: SM89+ only (`NotImplementedError` on SM86).
- `enable_adaptive_verification=true`: unsupported by `PleShortConvAttentionBackend`.
- `VLLM_DFLASH_FC_QUANT=nvfp4` and `VLLM_DFLASH_LAYERS_QUANT=nvfp4`: degrade DFlash2 acceptance by ~20%. Quantize **only** `VLLM_DFLASH_LM_HEAD_QUANT=nvfp4` (leaves target `lm_head` BF16).
- `4x BF16 HiSparse 1M`: runs short/medium context (`278.5/260.6 tok/s`, `NLL 0.9873`) but OOMs on 1M prefill (`gather_resident_rows` 922 MiB spike).
- `RadixArk/Qwen4-35B-A3B-NVFP4` on `1x RTX 3090`: `22.93 GiB` text-only weights OOM by `768 MiB` during Marlin scale repack (use Strata `UD-IQ4_XS` on 1x 24 GB).
- `EP=2` on `2x RTX 3090` NVLink4: slower than `TP=2` (`10.07` vs `9.91 ms/step`, since 256 cols/GPU already saturates Marlin).
- Strata `--draft dflash2` on `q4_lite` (asserts Qwen3.8-Flash-Next geometry), Strata `--spec 5/6` and `--lookup-chain 2` (slower than `--spec 4 --spec-min-p 0.35`).
- `--compile-mode 0` on Qwen4, `VLLM_TP4_HIER_CE=0`, `--enable-batch-sharded-sampling`, `VLLM_SM86_QSA_FP8_WIDE=1`, DFlash2 on `PP=3`.

---

## Quickstart

### 1. Build the Standalone Turbo v3 Overlay

Clone this repo (and optionally [`TheInfamousJrod/vllm-nvlink-pair-comm`](https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm) for 2x/4x/6x user-space collectives):

```bash
git clone https://github.com/TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning.git
git clone https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm.git

python3 qwen4-35b-a3b-sm86-sm120-tuning/build_qwen4_overlay_v3.py \
  --from-image vllm/vllm-openai:qwen4 \
  --out /path/to/qwen4-opt-v3 \
  --nvlink-repo ./vllm-nvlink-pair-comm
```

If you already extracted `/usr/local/lib/python3.14/dist-packages/vllm` to disk, pass `--src /path/to/stock/vllm` instead of `--from-image`.

### 2. Launch Your Hardware Tier

All launch scripts live under [`examples/`](./examples/) and use placeholder paths (`HF_CACHE`, `OVERLAY`, `GPUS`, `PORT`) that you can override via environment variables:

| Script | Tier | Model & Quant | Context / KV | Vision |
|---|---|---|---|---|
| [`examples/launch-1x-3090-strata-iq4xs.sh`](./examples/launch-1x-3090-strata-iq4xs.sh) | `1x RTX 3090` | Strata `UD-IQ4_XS` + Q4_0 MTP | 256K `int8` KV | CPU (`strata-vision`) |
| [`examples/launch-2x-3090-nvfp4-480k-bf16kv.sh`](./examples/launch-2x-3090-nvfp4-480k-bf16kv.sh) | `2x RTX 3090` | `RadixArk/Qwen4-35B-A3B-NVFP4` + DF2 k=7 | 480K `BF16` KV | Yes |
| [`examples/launch-2x-3090-nvfp4-1m-fp8kv.sh`](./examples/launch-2x-3090-nvfp4-1m-fp8kv.sh) | `2x RTX 3090` | `RadixArk/Qwen4-35B-A3B-NVFP4` + DF2 k=7 | **1M** `FP8` KV | Text-only |
| [`examples/launch-4x-3090-nvfp4-ep4-1m-bf16kv.sh`](./examples/launch-4x-3090-nvfp4-ep4-1m-bf16kv.sh) | `4x RTX 3090` | `RadixArk/Qwen4-35B-A3B-NVFP4` (`EP=4`) + DF2 k=7 | **1M** `BF16` KV | Yes |
| [`examples/launch-4x-3090-fp8-ep4-512k-bf16kv.sh`](./examples/launch-4x-3090-fp8-ep4-512k-bf16kv.sh) | `4x RTX 3090` | `Qwen/Qwen4-35B-A3B-FP8` (`EP=4`) + DF2 k=7 | 512K `BF16` KV | Yes |
| [`examples/launch-4x-3090-fp8-ep4-1m-fp8kv.sh`](./examples/launch-4x-3090-fp8-ep4-1m-fp8kv.sh) | `4x RTX 3090` | `Qwen/Qwen4-35B-A3B-FP8` (`EP=4`) + DF2 k=7 | **1M** `FP8` KV | Yes |
| [`examples/launch-6x-3090-bf16-tp2xpp3-1m-bf16kv.sh`](./examples/launch-6x-3090-bf16-tp2xpp3-1m-bf16kv.sh) | `6x RTX 3090` | `Qwen/Qwen4-35B-A3B` (`TP=2 x PP=3`) + MTP k=1 | **1M** `BF16` KV | Yes |

*Bridgeless PCIe rigs:* Replace `VLLM_TP4_HIERAR=1 ...` or `VLLM_TP2_NVLINK=1` with `VLLM_PCIE_COMM=1` (or leave `VLLM_PCIE_FALLBACK=1` enabled so `vllm-nvlink-pair-comm` falls back to Copy-Engine DMA automatically).

---

## Companion Repositories

- **User-space NVLink-pair & Pure-PCIe collectives (`TP2`/`TP4`/`TP8`, PP-safe):** [`TheInfamousJrod/vllm-nvlink-pair-comm`](https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm)
- **End-to-end speed, long-context & quality benchmark harness:** [`TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests`](https://github.com/TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests)
- **Inkling-2-Mini SM86 (RTX 3090) lossless tuning:** [`TheInfamousJrod/inkling2-sm86-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning)
- **Inkling-2-Mini SM120 (RTX 5090) lossless tuning:** [`TheInfamousJrod/inkling2-sm120-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm120-lossless-tuning)
- **Inkling-2-Mini DFlash2 vLLM patches:** [`TheInfamousJrod/inkling2-dflash2-vllm`](https://github.com/TheInfamousJrod/inkling2-dflash2-vllm)
- **Qwen3.8-27B SM86 (RTX 3090) tuning:** [`TheInfamousJrod/qwen38-27b-sm86-tuning`](https://github.com/TheInfamousJrod/qwen38-27b-sm86-tuning)

## License

Apache 2.0 (matching vLLM).
