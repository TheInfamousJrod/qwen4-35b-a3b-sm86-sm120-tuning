# Qwen4-35B-A3B Tuning Toolkit (SM86 RTX 3090 & SM120 RTX 5090)

First-principles vLLM optimization overlay (`Turbo v3`), multi-tier serving recipes, and verified speed + quality benchmarks for **Qwen4-35B-A3B** across consumer Ampere (`1x`, `2x`, `4x`, and `6x RTX 3090`) and Blackwell (`1x RTX 5090`) workstations.

Every kernel in `build_qwen4_overlay_v3.py` is env-var-gated, CUDA-graph safe, and leaves target weights and target logits untouched.

- **On `1x RTX 5090 (SM120 Blackwell, water-cooled, <= 575 W)`:** `RadixArk/Qwen4-35B-A3B-NVFP4` (`--moe-backend marlin` W4A16 + `vllm#72087/#72097` NVFP4 QSA KV + online FP8 `s6` + THP UVA + `DFlash2 k=7` RadixArk `mix` tap + Vision ON) hits **`639.4 tok/s`** verified `LMX reasoning-v1` (`3.76x` stock vanilla), **`538.9 tok/s`** `LMX code-v1`, **`1,418.5 tok/s`** `LMX code-v1 c4`, **`691.7 tok/s`** code archetype (`5.20-5.38 ms/step`), **`480.3 / 737.5 / 1,029.5 tok/s`** on `SPEED-Bench 1k c1/c2/c4` (`334.9` on `16k c1`), **`19,572 tok/s`** 1M cold prefill, **`492.6 tok/s`** 1M decode, **`84/84` (100%)** 1M recall, **`1,117,967`** KV tokens (`1.07x` @ 1M with Vision ON), **`0.9776` NLL** (`+0.0018` vs 6x BF16), and **`90.24%` HumanEval+** at `52 C` peak.
- **On `4x RTX 3090 (SM86 Ampere, 2x NVLink4 pairs)`:** `RadixArk/Qwen4-35B-A3B-NVFP4` (`EP=4` + Turbo v3 + `DFlash2 k=7` + SM86 Humming W8A16 FP8 `draft_lm_head`) reaches **`619.3 tok/s`** quick-probe code (`8.70-8.76 ms/step`), **`310.2 / 508.3 / 679.9 tok/s`** on `SPEED-Bench 1k c1/c2/c4` (`190.9` on `16k c1`), **`364.9 tok/s`** `LMX code-v1` (`351.5` p50 / `367.2` mean `LMX reasoning-v1`), **`8,414 tok/s`** 1M cold prefill, **`284.4 tok/s`** 1M decode, **`0.307s`** warm 1M TTFT, and holds **`1,075,390`** unquantized BF16 KV tokens with Vision loaded (`89.63%` HumanEval+, `98.0%` GSM8K, `93.75%` CRUD-Bench, `100%` 1M recall).

---

## Multi-Tier Benchmark Summary (RTX 3090 SM86 & RTX 5090 SM120)

Reference test platforms:
- **SM86 (RTX 3090 tiers):** Threadripper PRO 3955WX, 256 GB 8-channel Registered ECC DDR4 @ 2667 MT/s (`~170.7 GB/s`), 6x RTX 3090 24 GB arranged in 3 direct NVLink4 pairs bridged over PCIe Gen4 (`iommu=pt pcie_aspm=off`), thermal ceiling `80 C` (peak measured: `76 C`).
- **SM120 (RTX 5090 tier):** AMD EPYC 7532, 128 GB DDR4 (`ulimit -l unlimited`), 1x water-cooled RTX 5090 32 GB (`<= 575 W` power cap, verified ECC-clean `+300 MHz` core / `+5500` mem OC, `1,813.7 GB/s` copy, peak measured: `52 C`).

### 1. Speed, Concurrency & Long-Context Scaling

| Configuration (GPUs / Engine / Quant / KV / Max Ctx) | KV Pool (Tokens) | Archetypes Code / Tech / Prose (tok/s) | Step Time (ms) | SPEED-Bench 1k c1 / c2 / c4 (tok/s) | SPEED-Bench 16k c1 (tok/s) | LMX R1 / C1 (tok/s) | 10K Prefill (tok/s) | Max-Ctx Prefill / Decode / Warm TTFT | Cold & Warm Recall | Max Temp |
|---|---|---|---|---|---|---|---|---|---|---|
| **1x RTX 5090 vLLM `NVFP4` Marlin SM120** (1M NVFP4 QSA KV + Vision + DF2 k=7) | **1,117,967** | **691.7** / **362.9** / **374.2** | **5.20-5.38** | **480.3** / **737.5** / **1,029.5** | **334.9** | **639.4** / **538.9** (c4: 1,418.5) | **23,418** | 1M: **19,572** / **492.6** / 0.637s | 84/84 (100%) | **52 C** |
| **1x RTX 3090 Strata `UD-IQ4_XS`** (256K int8 KV + CPU Vision + Q4_0 MTP) | 262,144 | 330.1 / 260.5 / 241.8 | 3.03* | 1-slot FIFO | 3,660 pf (16K) | 298.2 / 296.5 (pk 322.8) | 3,135 | 240K: 2,874 / 224.8 / **0.094s** | 36/36 (100%) | 64 C |
| **2x RTX 3090 vLLM `NVFP4` v3** (480K BF16 KV + Vision + DF2 k=7 + FP8 head) | 502,854 | 559.6 / 232.5 / 222.0 | 9.52-9.88 | 298.8 / 466.4 / 658.4 | 188.7 | 352.5 / 326.5 | 13,334 | 464K: 10,559 / 316.3 / 0.182s | 39/39 (100%) | 69 C |
| **2x RTX 3090 vLLM `NVFP4` v3** (1M FP8 KV, text-only + DF2 k=7) | 1,061,083 | - | - | - | - | 293.7 / 338.4 (pk 388.4) | - | 1M fit (`1.01x`) | - | 56 C |
| **4x RTX 3090 vLLM `NVFP4` EP=4 v3** (1M BF16 KV + Vision + DF2 k=7 + FP8 head) | 1,075,390 | 619.3* / 252.0 / 237.1 | 8.70-8.76 | 310.2 / 508.3 / 679.9 | 190.9 | 351.5 (mean 367.2) / 364.9 | 12,906 | 1M: 8,414 / 284.4 / 0.307s | 42/42 (100%) | 76 C |
| **4x RTX 3090 vLLM `FP8` EP=4 v3** (512K BF16 KV + Vision + DF2 k=7 + FP8 head) | 747,123 | 581.4 / 231.4 / 216.0 | 9.15-9.35 | 279.7 / 440.5 / 646.2 | 174.8 | 327.3 / 362.8 | 12,421 | 496K: 10,078 / 213.1 / 0.211s | 39/39 (100%) | 72 C |
| **4x RTX 3090 vLLM `FP8` EP=4 v3** (1M FP8 KV + Vision + DF2 k=7 + FP8 head) | 1,410,831 | 526.2 / 198.9 / 213.6 | 9.68-9.99 | 274.8 / 444.4 / 623.0 | 183.5 | 303.1 (mean 339.6) / 321.2 | 13,122 | 1M: 8,609 / 254.5 / 0.388s | 42/42 (100%) | 74 C |
| **6x RTX 3090 vLLM `BF16` v3** (TP2xPP3, 1M BF16 KV + Vision + MTP k=1) | 1,281,592 | 221.9 / 190.4 / 188.0 | 8.71-8.75 | 195.4 / 312.2 / 421.8 | 159.5 | 202.6 / 205.4 (pk 212.4) | 15,741 | 1M: 17,031 / 168.2 / 1.208s | 42/42 (100%) | 72 C |

*For Strata, `3.03 ms` is effective per-output-token latency including native MTP acceptance; all vLLM rows show verifier step time (`ms/step`). On `4x RTX 3090 NVFP4`, `619.3` is the quick A/B code probe (`581.0` full-suite code baseline).
*Vanilla vLLM baselines (no spec, stock collectives, stock clocks): `1x 5090 NVFP4` (`170.1 tok/s`, `5.88 ms/step`, `184K` BF16 KV), `4x 3090 FP8` (`146.0 tok/s`, `6.84 ms/step`, `SB 1k=138.9/236.2/413.3`), `2x 3090 NVFP4` (`142.1 tok/s`, `7.04 ms/step`), `6x 3090 BF16` (`122.1 tok/s`, `8.19 ms/step`, `SB 1k=116.7/210.5/322.0`).
*DFlash2 tap note: Keep `QWEN4_DFLASH_TAP=mix` (`block_input`) for `RadixArk/Qwen4-35B-A3B-Dflash2` on BOTH SM86 and SM120. Live A/B testing proved that `streams_mean` (`vllm#66787`, trained for `Qwen3.8-Flash-Next`) regresses `RadixArk` Qwen4 DFlash2 by 16-28% on SM86 and by >50% on SM120 (`720.8 -> 348.3 tok/s` code).

### 2. Precision Ladder & Quality Gate

| Configuration | Precision (Weights / KV) | Mean NLL (vs 6x BF16) | MMLU-1140 | GSM8K-200 / LMX Shard | HumanEval+ (164Q) | CRUD-Bench | Goldens | Tool / Parallel / JSON / Vision |
|---|---|---|---|---|---|---|---|---|
| **6x 3090 `BF16` Vanilla (Ref)** | BF16 / BF16 | **0.9758** (ref) | 72.89% (831/1140) | 97.5% (LMX 97.06%) | 147/164 (89.63%) | - | 14/14 | PASS / PASS / PASS / PASS |
| **6x 3090 `BF16` Turbo v3** | BF16 / BF16 | **0.9762** (+0.0004) | 72.72% (829/1140) | 98.5% (LMX 97.06%) | **148/164 (90.24%)** | - | 14/14 (v3 13/14) | PASS / PASS / PASS / PASS |
| **1x 5090 `NVFP4` Marlin SM120 (1M)** | NVFP4*+FP8s6 / NVFP4 | **0.9776** (+0.0018) | **74.91%** (854/1140) | 98.0% (LMX 97.03%) | **148/164 (90.24%)** | n/a (bare-metal) | **14/14** | PASS / PASS / PASS / PASS |
| **4x 3090 `FP8` EP=4 v3 (512K)** | FP8 / BF16 | 0.9795 (EP4 0.9856) | 73.16% (834/1140) | 98.0% (LMX 99.01%) | 146/164 (89.02%) | 7/8 (87.5%) | 14/14 | PASS / PASS / PASS / PASS |
| **4x 3090 `FP8` EP=4 v3 (1M)** | FP8 / FP8 | 0.9844 | 72.46% (826/1140) | 97.0% | 145/164 (88.41%) | - | 14/14 | PASS / PASS / PASS / PASS |
| **4x 3090 `NVFP4` EP=4 v3 (1M)** | NVFP4* / BF16 | 0.9805 (+0.0047) | 72.46% (826/1140) | 98.0% | 147/164 (89.63%) | **15/16 (93.75%)** | **14/14** | PASS / PASS / PASS / PASS |
| **2x 3090 `NVFP4` v3 (480K)** | NVFP4* / BF16 | 0.9833 (+0.0075) | 72.72% (829/1140) | **99.0%** (0 invalid) | 147/164 (89.63%) | **8/8 (100.0%)** | 14/14 | PASS / PASS / PASS / PASS |
| **1x 3090 `Strata` `UD-IQ4_XS`** | IQ4_XS / int8 | n/a (no `/completions`) | n/a | **99.01%** (100/101) | 143/164 (87.20%) | **8/8 (100.0%)** | 14/14 | PASS / PASS / PASS / PASS |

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
5. **SM86 W8A16 Humming FP8 `draft_lm_head` (`VLLM_DFLASH_LM_HEAD_QUANT=fp8`):** Stock vLLM `online/lm_head.py` rejected `fp8` on SM86 because `Fp8PtpcOnlineLinearMethod` defaulted to SM89+ per-token FP8 activations, and weight-only `activation_quant_key=None` hit an upstream transpose stride bug in `online/fp8.py` (missing `layer.processed_weight_dims = (0, 1)` for `HummingFP8ScaledMMLinearKernel`).
   - **Fix (built into `build_qwen4_overlay_v3.py`):** Fixes both upstream bugs (7 lines total), unlocking W8A16 FP8 `draft_lm_head` on RTX 3090. Compared to 4-bit `nvfp4` draft head and shared BF16 head, it matches `nvfp4` step latency (`8.70-8.76` vs `8.89-8.98 ms/step` shared BF16), eliminates 4-bit draft head acceptance drag (`+4.5%` to `+9.7%` on `SPEED-Bench 1k c1/c2`, `+5.2%` `LMX code-v1` on `4x NVFP4`, `+5.8%` `LMX reasoning-v1` on `2x NVFP4` to `352.5 tok/s`), and frees `+3.4K` to `+6.5K` KV tokens on 4x setups while leaving target weights and logits untouched (`NLL 0.9805`).

**Leave-one-in ablation on `2x RTX 3090 NVFP4`:** Every single kernel improved step latency monotonically: `10.28 -> 10.15 -> 9.94 -> 9.91 ms/step`, while `c4` aggregate jumped `+94 tok/s` to `954.3 tok/s`.

---

## First-Principles SM120 Blackwell (1x RTX 5090) Engineering

Full step-by-step bare-metal instructions live in [`sm120/SM120_RTX5090_RECIPE.md`](./sm120/SM120_RTX5090_RECIPE.md). Four findings explain how `1x RTX 5090` hits `639.4 tok/s` LMX `reasoning-v1` and full `1M` context with Vision ON:

1. **`--moe-backend marlin` (W4A16) beats `flashinfer_b12x` (W4A4) at decode (`c=1..4`):** With 256 routed experts (~1 token/expert at low batch), decode is strictly memory-bandwidth bound. Marlin W4A16 skips FP4 activation quantization and routing overhead, cutting verifier step time (`5.68 -> 5.26 ms`), dropping power (`-35 W`), lifting DFlash2 acceptance (`+10.5%`, since BF16 activations match the drafter's training target), and slashing NLL drift `12x` (`0.9970 -> 0.9776`, only `+0.0018` above `6x BF16`).
2. **RadixArk `mix` tap (`block_input.clone()`) vs `_hc_stream_mean`:** Fixing the tap from `streams_mean` to `mix` jumped SM120 code decode from `348.3` to `720.8 tok/s` (`+107%`) and `c=4` aggregate by `+168.8%` at identical step latency.
3. **1M Context + Vision on 32 GB (`1,117,967` KV tokens):** Combining `vllm#72087` (SM120 Triton NVFP4 QSA KV), `vllm#72097` (`customize_spec` fixing `43.75%` KV page padding waste), hybrid online FP8 `s6` dense projections (Triton W8A16 for `M <= 24`, Cutlass W8A8 for prefill), and bit-exact THP UVA offload (`19.07 GiB` PLE + `embed_tokens` + DFlash2 selector) fits `1,117,967` KV tokens with Vision ON (`1,351,198` KV tokens text-only). By contrast, official `Qwen/Qwen4-35B-A3B-FP8` requires `36.12-36.95 GiB` of GPU weights after CPU PLE offload and overflows a 32 GB card before KV cache.
4. **ECC-Clean Overclock Validation (`tools/tune_5090_clocks.py` + `tools/check_sustained_jitter.py`):** On a water-cooled card capped strictly at `<= 575 W`, `+300 MHz` core / `+5500` GDDR7 (`1,813.7 GB/s` vs `1,525.6 GB/s` stock) held `189.95 steps/s` median across 8x384 sustained greedy decodes with `1.08 st/s` (`0.57%`) total spread at `41-52 C`, proving zero silent GDDR7 ECC replays.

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
| [`examples/launch-1x-5090-nvfp4-1m-vision.sh`](./examples/launch-1x-5090-nvfp4-1m-vision.sh) | `1x RTX 5090` | `RadixArk/Qwen4-35B-A3B-NVFP4` (Marlin + FP8 `s6` + DF2 k=7) | **1M** `NVFP4` QSA KV | Yes |
| [`examples/launch-1x-5090-nvfp4-1m-textonly.sh`](./examples/launch-1x-5090-nvfp4-1m-textonly.sh) | `1x RTX 5090` | `RadixArk/Qwen4-35B-A3B-NVFP4` (Marlin + FP8 `s6` + DF2 k=7) | **1M** (`1.35M` pool) `NVFP4` KV | Text-only |
| [`examples/launch-1x-3090-strata-iq4xs.sh`](./examples/launch-1x-3090-strata-iq4xs.sh) | `1x RTX 3090` | Strata `UD-IQ4_XS` + Q4_0 MTP | 256K `int8` KV | CPU (`strata-vision`) |
| [`examples/launch-2x-3090-nvfp4-480k-bf16kv.sh`](./examples/launch-2x-3090-nvfp4-480k-bf16kv.sh) | `2x RTX 3090` | `RadixArk/Qwen4-35B-A3B-NVFP4` + DF2 k=7 | 480K `BF16` KV | Yes |
| [`examples/launch-2x-3090-nvfp4-1m-fp8kv.sh`](./examples/launch-2x-3090-nvfp4-1m-fp8kv.sh) | `2x RTX 3090` | `RadixArk/Qwen4-35B-A3B-NVFP4` + DF2 k=7 | **1M** `FP8` KV | Text-only |
| [`examples/launch-4x-3090-nvfp4-ep4-1m-bf16kv.sh`](./examples/launch-4x-3090-nvfp4-ep4-1m-bf16kv.sh) | `4x RTX 3090` | `RadixArk/Qwen4-35B-A3B-NVFP4` (`EP=4`) + DF2 k=7 | **1M** `BF16` KV | Yes |
| [`examples/launch-4x-3090-fp8-ep4-512k-bf16kv.sh`](./examples/launch-4x-3090-fp8-ep4-512k-bf16kv.sh) | `4x RTX 3090` | `Qwen/Qwen4-35B-A3B-FP8` (`EP=4`) + DF2 k=7 | 512K `BF16` KV | Yes |
| [`examples/launch-4x-3090-fp8-ep4-1m-fp8kv.sh`](./examples/launch-4x-3090-fp8-ep4-1m-fp8kv.sh) | `4x RTX 3090` | `Qwen/Qwen4-35B-A3B-FP8` (`EP=4`) + DF2 k=7 | **1M** `FP8` KV | Yes |
| [`examples/launch-6x-3090-bf16-tp2xpp3-1m-bf16kv.sh`](./examples/launch-6x-3090-bf16-tp2xpp3-1m-bf16kv.sh) | `6x RTX 3090` | `Qwen/Qwen4-35B-A3B` (`TP=2 x PP=3`) + MTP k=1 | **1M** `BF16` KV | Yes |

*Bridgeless PCIe rigs:* Replace `VLLM_TP4_HIERAR=1 ...` or `VLLM_TP2_NVLINK=1` with `VLLM_PCIE_COMM=1` (or leave `VLLM_PCIE_FALLBACK=1` enabled so `vllm-nvlink-pair-comm` falls back to Copy-Engine DMA automatically).

---

## Companion Repositories & Mirrors

- **Interactive Hardware x Model Benchmark Hub:** [GitHub Repo](https://github.com/TheInfamousJrod/local-llm-hardware-benchmarks) | [Live GitHub Pages](https://theinfamousjrod.github.io/local-llm-hardware-benchmarks/) | [Live HF Space](https://huggingface.co/spaces/ronburgundyswanson/local-llm-hardware-benchmarks) | [HF Benchmark Dataset](https://huggingface.co/datasets/ronburgundyswanson/local-llm-hardware-benchmarks-data)
- **Hugging Face Mirror & Collection:** [`ronburgundyswanson/qwen4-35b-a3b-sm86-sm120-tuning`](https://huggingface.co/datasets/ronburgundyswanson/qwen4-35b-a3b-sm86-sm120-tuning) | [Full Toolkit Collection](https://huggingface.co/collections/ronburgundyswanson/local-llm-hardware-benchmarks-and-vllm-tuning-toolkits-6b1474aa4df96aab3c8ed7f6)
- **User-space NVLink-pair & Pure-PCIe collectives (`TP2`/`TP4`/`TP8`, PP-safe):** [`TheInfamousJrod/vllm-nvlink-pair-comm`](https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm)
- **End-to-end speed, long-context & quality benchmark harness:** [`TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests`](https://github.com/TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests)
- **Inkling-2-Mini SM86 (RTX 3090) lossless tuning:** [`TheInfamousJrod/inkling2-sm86-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning)
- **Inkling-2-Mini SM120 (RTX 5090) lossless tuning:** [`TheInfamousJrod/inkling2-sm120-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm120-lossless-tuning)
- **Inkling-2-Mini DFlash2 vLLM patches:** [`TheInfamousJrod/inkling2-dflash2-vllm`](https://github.com/TheInfamousJrod/inkling2-dflash2-vllm)
- **Qwen3.8-27B SM86 (RTX 3090) tuning:** [`TheInfamousJrod/qwen38-27b-sm86-tuning`](https://github.com/TheInfamousJrod/qwen38-27b-sm86-tuning)

## License

Apache 2.0 (matching vLLM).
