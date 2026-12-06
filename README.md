# Qwen4-35B-A3B Tuning Toolkit (SM86 RTX 3090 & SM120 RTX 5090)

First-principles vLLM optimization overlays (`Turbo v4` + `Turbo v3` for SM86, Marlin + NVFP4 QSA KV + THP UVA for SM120), multi-tier serving recipes, and verified speed + quality benchmarks for **Qwen4-35B-A3B** across consumer Ampere (`1x`, `2x`, `4x`, and `6x RTX 3090`) and Blackwell (`1x RTX 5090`) workstations.

Every kernel in `build_qwen4_overlay_v4.py` and `build_qwen4_overlay_v3.py` is env-var-gated and CUDA-graph safe, keeping the target `lm_head` and KV cache unquantized BF16 on SM86 while scaling cleanly from `1x` to `6x` GPUs.

- **On `1x RTX 5090 (SM120 Blackwell, water-cooled, <= 575 W, +300 MHz / +5500 GDDR7)`:** `RadixArk/Qwen4-35B-A3B-NVFP4` (`--moe-backend marlin` W4A16 + `vllm#72087/#72097` NVFP4 QSA KV + online FP8 `s6` + THP UVA + `DFlash2 k=7` RadixArk `mix` tap + Vision ON) hits **`639.4 tok/s`** verified `LMX reasoning-v1` (`3.76x` stock vanilla), **`615.8 tok/s`** `LMX code-v1`, **`1,420.1 tok/s`** `LMX code-v1 c4`, **`691.7 tok/s`** code archetype (`5.25-5.26 ms/step`), **`511.1 / 737.5 / 1,029.5 tok/s`** on `SPEED-Bench 1k c1/c2/c4` (`349.7` on `16k c1`), **`19,572 tok/s`** 1M cold prefill, **`492.6 tok/s`** 1M decode (`433.3` LMX `1,008K` KV), **`84/84` (100%)** 1M recall, **`1,137,242`** KV tokens (`1.08x` @ 1M with Vision ON), **`0.9740-0.9776` NLL** (matching 6x BF16 `0.9758`), and **`90.24%` HumanEval+** at `40-52 C` peak. Daily `450 W eff` undervolt (`+350/3000`) retains `99.5%` of `575 W` `R4` speed at `-65 to -81 W`.
- **On `4x RTX 3090 (SM86 Ampere, 2x NVLink4 pairs, Zagitta/gpu-unlock + Wave 2 Turbo v4 + OC +120/+2200)`:** `RadixArk/Qwen4-35B-A3B-NVFP4` (`EP=4` + Turbo v4 `w8dense` INT8 + single-launch `hcfuse` + `hc_combine_norm v2` + `gdn86/qsa86` + SM86 Humming W8A16 FP8 `draft_lm_head` + `DFlash2 k=7`) hits **`7.35-7.40 ms/step`** (`7.73-7.87 ms` stock clocks), delivering **`634.3 tok/s`** full-suite code (`680.1` probe), **`362.2 / 581.9 / 765.5 tok/s`** on `SPEED-Bench 1k c1/c2/c4` (`212.8` on `16k c1`), APPROVED LocalMaxxing **`398.5 tok/s` `reasoning-v1`** / **`455.1 tok/s` `code-v1`** / **`1,054.0 tok/s` `code-v1 c4`**, **`398.8 tok/s`** 1M decode (`0.366s` warm 1M TTFT), **`1,134,607`** lossless BF16 KV tokens with Vision loaded, **`73.86%` MMLU-1140**, **`98.5%` GSM8K-200**, **`91.46%` HumanEval+ (`150/164`)**, and **`84/84` (100%)** 1M recall (`69 C` core / `84 C` BAR0 GDDR6X junction, `0` Xids).
- **On `2x RTX 3090 (SM86 Ampere, 1x NVLink4 pair, Zagitta/gpu-unlock + Wave 2 Turbo v4 + OC +120/+2200)`:** Unlocks full **`512K` lossless BF16 KV (`601,998` tokens, `1.15x` @ 512K) + Vision ON** at **`7.44-7.58 ms/step`**, APPROVED LocalMaxxing **`394.9 R1 / 417.6 C1 / 948.0 C4`**, **`358.1 / 543.7 / 676.7 tok/s`** `SPEED-Bench 1k c1/c2/c4` (`220.9` on `16k c1`), **`385.6 tok/s`** 496K decode (`0.231s` warm TTFT), **`74.30%` MMLU-1140**, **`99.0%` GSM8K-200**, and **`78/78` (100%)** 496K recall (`62 C` core / `86 C` BAR0 junc, `0` Xids).
- **On `4x RTX 3090 Unquantized BF16 (Wave 2 Turbo v4 + OC +120/+2200, 0 target quant)`:** Runs official `Qwen/Qwen4-35B-A3B` completely unquantized with **`64K` lossless BF16 KV (`73,777` tokens) + Vision ON + DFlash2** and zero OOMs, hitting **`475.4+ tok/s`** code (`9.79-10.10 ms/step`), APPROVED **`343.5 R1 (+19.2%) / 342.6 C1 (+18.8%)`**, **`0.9790-0.9817` NLL**, and **`48/48` (100%)** 48K recall (`67 C` core / `82 C` BAR0 junc).

---

## Multi-Tier Benchmark Summary (RTX 3090 SM86 & RTX 5090 SM120)

Reference test platforms:
- **SM86 (RTX 3090 tiers):** Threadripper PRO 3955WX, 256 GB 8-channel Registered ECC DDR4 @ 2667 MT/s (`~170.7 GB/s`), 6x RTX 3090 24 GB arranged in 3 direct NVLink4 pairs bridged over PCIe Gen4 (`iommu=pt pcie_aspm=off`), `Zagitta/gpu-unlock` (142 TFLOPS BF16), thermal ceiling `80 C` (peak measured: `75 C` in Wave 2).
- **SM120 (RTX 5090 tier):** AMD EPYC 7532, 128 GB DDR4 (`ulimit -l unlimited`), 1x water-cooled RTX 5090 32 GB (`<= 575 W` power cap, verified ECC-clean `+300 MHz` core / `+5500` mem OC, `1,813.7 GB/s` copy, peak measured: `52 C`).

### 1. Speed, Concurrency & Long-Context Scaling

| Configuration (GPUs / Engine / Quant / KV / Max Ctx) | KV Pool (Tokens) | Archetypes Code / Tech / Prose (tok/s) | Step Time (ms) | SPEED-Bench 1k c1 / c2 / c4 (tok/s) | SPEED-Bench 16k c1 (tok/s) | LMX R1 / C1 (tok/s) | 10K Prefill (tok/s) | Max-Ctx Prefill / Decode / Warm TTFT | Cold & Warm Recall | Max Temp |
|---|---|---|---|---|---|---|---|---|---|---|
| **1x RTX 5090 vLLM `NVFP4` Marlin SM120** (1M NVFP4 QSA KV + Vision + DF2 k=7) | **1,117,967** | **691.7** / **362.9** / **374.2** | **5.20-5.38** | **480.3** / **737.5** / **1,029.5** | **334.9** | **639.4** / **538.9** (c4: 1,418.5) | **23,418** | 1M: **19,572** / **492.6** / 0.637s | 84/84 (100%) | **52 C** |
| **4x RTX 3090 vLLM `NVFP4` EP=4 Turbo v4** (1M BF16 KV + Vision + DF2 k=7) | **1,134,607** | **634.3** / 247.5 / 263.0 | **7.73-7.87** | **334.1** / **542.0** / **706.4** | **206.2** | **367.5** / **439.8** (APPROVED) | 12,451 | 1M: 8,146 / **398.8** / 0.366s | **84/84 (100%)** | 75 C |
| **2x RTX 3090 vLLM `NVFP4` Turbo v4** (512K BF16 KV + Vision + DF2 k=7) | **601,998** | 571.4 / 259.1 / 258.9 | 7.84-8.04 | **339.8** / 526.9 / 679.0 | **208.4** | **370.0** / **411.0** (APPROVED) | 12,593 | 496K: 9,949 / 385.6 / 0.231s | **78/78 (100%)** | 68 C |
| **4x RTX 3090 vLLM `BF16` EP=4 Turbo v4** (64K BF16 KV + Vision + DF2 k=7) | 73,777 | 475.4 / 194.8 / 189.3 | 10.41-10.82 | 242.5 / 381.7 / 360.7 | 156.2 | 288.1 / 288.3 (APPROVED) | 11,669 | 48K: 11,375 / 252.0 / 0.134s | **48/48 (100%)** | 68 C |
| **1x RTX 3090 Strata `UD-IQ4_XS`** (256K int8 KV + CPU Vision + Q4_0 MTP) | 262,144 | 330.1 / 260.5 / 241.8 | 3.03* | 1-slot FIFO | 3,660 pf (16K) | 298.2 / 296.5 (pk 322.8) | 3,135 | 240K: 2,874 / 224.8 / **0.094s** | 36/36 (100%) | 64 C |
| **2x RTX 3090 vLLM `NVFP4` v3** (1M FP8 KV, text-only + DF2 k=7) | 1,061,083 | - | - | - | - | 293.7 / 338.4 (pk 388.4) | - | 1M fit (`1.01x`) | - | 56 C |
| **4x RTX 3090 vLLM `FP8` EP=4 v3** (512K BF16 KV + Vision + DF2 k=7) | 747,123 | 581.4 / 231.4 / 216.0 | 9.15-9.35 | 279.7 / 440.5 / 646.2 | 174.8 | 327.3 / 362.8 | 12,421 | 496K: 10,078 / 213.1 / 0.211s | 39/39 (100%) | 72 C |
| **4x RTX 3090 vLLM `FP8` EP=4 v3** (1M FP8 KV + Vision + DF2 k=7) | 1,410,831 | 526.2 / 198.9 / 213.6 | 9.68-9.99 | 274.8 / 444.4 / 623.0 | 183.5 | 303.1 (mean 339.6) / 321.2 | 13,122 | 1M: 8,609 / 254.5 / 0.388s | 42/42 (100%) | 74 C |
| **6x RTX 3090 vLLM `BF16` v3** (TP2xPP3, 1M BF16 KV + Vision + MTP k=1) | 1,281,592 | 221.9 / 190.4 / 188.0 | 8.71-8.75 | 195.4 / 312.2 / 421.8 | 159.5 | 202.6 / 205.4 (pk 212.4) | 15,741 | 1M: 17,031 / 168.2 / 1.208s | 42/42 (100%) | 72 C |

*For Strata, `3.03 ms` is effective per-output-token latency including native MTP acceptance; all vLLM rows show verifier step time (`ms/step`).
*Vanilla vLLM baselines (no spec, stock collectives, stock clocks): `1x 5090 NVFP4` (`170.1 tok/s`, `5.88 ms/step`, `184K` BF16 KV), `4x 3090 FP8` (`146.0 tok/s`, `6.84 ms/step`, `SB 1k=138.9/236.2/413.3`), `2x 3090 NVFP4` (`142.1 tok/s`, `7.04 ms/step`), `6x 3090 BF16` (`122.1 tok/s`, `8.19 ms/step`, `SB 1k=116.7/210.5/322.0`).
*Verified LocalMaxxing IDs (Wave 2 Turbo v4, all `APPROVED`):
- `4x NVFP4 Turbo v4`: R1 `cmxb0zbg404qir001ohq3tt7m` (`367.5`), C1 `cmxb0zklb04qlr001ixurxq1z` (`439.8`), 5/5 KV-cache points through `921K` (`cmxb13qa804qor0017l30v234`, `cmxb13y9404qxr001gjr1t6km`, `cmxb13v8y04qrr00141nr89ok`, `cmxb13xky04qur001ysukc8j1`, `cmxb13ypo04r0r001fqqzl926`), 17-cell Inference Matrix (`0..512K`, `590.6` max agg).
- `2x NVFP4 Turbo v4`: R1 `cmxb25oat04zqr001i6mxqlad` (`370.0`), C1 `cmxb262po04ztr001hivqecs4` (`411.0`), 14-cell Inference Matrix (`0..256K`, `579.9` max agg).
- `4x Unquantized BF16 Turbo v4`: R1 `cmxb45lx60003s201i72kkk5h` (`288.1`), C1 `cmxb46e850006s2019v3ukpd0` (`288.3`), 6-cell Inference Matrix (`0..48K`, `285.8` max agg).
*DFlash2 tap note: Keep `QWEN4_DFLASH_TAP=mix` (`block_input`) for `RadixArk/Qwen4-35B-A3B-Dflash2` on BOTH SM86 and SM120. Live A/B testing proved that `streams_mean` (`vllm#66787`, trained for `Qwen3.8-Flash-Next`) regresses `RadixArk` Qwen4 DFlash2 by 16-28% on SM86 and by >50% on SM120 (`720.8 -> 348.3 tok/s` code).

### 2. Precision Ladder & Quality Gate

| Configuration | Precision (Weights / KV) | Mean NLL (vs 6x BF16) | MMLU-1140 | GSM8K-200 / LMX Shard | HumanEval+ (164Q) | CRUD-Bench | Goldens | Tool / Parallel / JSON / Vision |
|---|---|---|---|---|---|---|---|---|
| **6x 3090 `BF16` Vanilla (Ref)** | BF16 / BF16 | **0.9758** (ref) | 72.89% (831/1140) | 97.5% (LMX 97.06%) | 147/164 (89.63%) | - | 14/14 | PASS / PASS / PASS / PASS |
| **6x 3090 `BF16` Turbo v3** | BF16 / BF16 | **0.9762** (+0.0004) | 72.72% (829/1140) | 98.5% (LMX 97.06%) | 148/164 (90.24%) | - | 14/14 (v3 13/14) | PASS / PASS / PASS / PASS |
| **4x 3090 `BF16` EP=4 Turbo v4 (64K)** | **100% BF16 / BF16** | 0.9790 (+0.0032, 96.27% top-1) | BF16 ref | BF16 ref | BF16 ref | - | 13/14 | PASS / PASS / PASS / PASS |
| **1x 5090 `NVFP4` Marlin SM120 (1M)** | NVFP4*+FP8s6 / NVFP4 | **0.9776** (+0.0018) | **74.91%** (854/1140) | 98.0% (LMX 97.03%) | 148/164 (90.24%) | n/a (bare-metal) | **14/14** | PASS / PASS / PASS / PASS |
| **4x 3090 `NVFP4` EP=4 Turbo v4 (1M)** | NVFP4*+INT8 dense / BF16 | 0.9832 (+0.0074) | 73.86% (842/1140) | 98.5% (0 invalid) | **150/164 (91.46%)** | n/a (TLS timeout) | 12/14 | PASS / PASS / PASS / PASS |
| **2x 3090 `NVFP4` Turbo v4 (512K)** | NVFP4*+INT8 dense / BF16 | 0.9838 (+0.0080) | **74.30%** (847/1140) | **99.0%** (0 invalid) | 91.46% (4x parity) | - | 13/14 | PASS / PASS / PASS / PASS |
| **4x 3090 `FP8` EP=4 v3 (512K)** | FP8 / BF16 | 0.9795 (EP4 0.9856) | 73.16% (834/1140) | 98.0% (LMX 99.01%) | 146/164 (89.02%) | 7/8 (87.5%) | 14/14 | PASS / PASS / PASS / PASS |
| **4x 3090 `FP8` EP=4 v3 (1M)** | FP8 / FP8 | 0.9844 | 72.46% (826/1140) | 97.0% | 145/164 (88.41%) | - | 14/14 | PASS / PASS / PASS / PASS |
| **4x 3090 `NVFP4` EP=4 v3 (1M)** | NVFP4* / BF16 | 0.9805 (+0.0047) | 72.46% (826/1140) | 98.0% | 147/164 (89.63%) | **15/16 (93.75%)** | **14/14** | PASS / PASS / PASS / PASS |
| **2x 3090 `NVFP4` v3 (480K)** | NVFP4* / BF16 | 0.9833 (+0.0075) | 72.72% (829/1140) | **99.0%** (0 invalid) | 147/164 (89.63%) | **8/8 (100.0%)** | 14/14 | PASS / PASS / PASS / PASS |
| **1x 3090 `Strata` `UD-IQ4_XS`** | IQ4_XS / int8 | n/a (no `/completions`) | n/a | **99.01%** (100/101) | 143/164 (87.20%) | **8/8 (100.0%)** | 14/14 | PASS / PASS / PASS / PASS |

*`RadixArk/Qwen4-35B-A3B-NVFP4` quantizes only the 256 routed MoE experts (`16.88 GiB`, `group_size=16`) while keeping all attention (Gated DeltaNet + QSA), embeddings, `lm_head`, HyperConnections, router, and shared expert in unquantized BF16 (`5.26 GiB`). On SM86, Marlin runs W4A16 with full 16-bit activations. In Turbo v4, online per-channel INT8 W8A16 (`QWEN4_W8=gdn,qsa,hc,shared,mtpfc`) quantizes only those narrow dense projections on load (leaving target `lm_head`, embeddings, and KV cache untouched BF16), freeing ~59-99K extra BF16 KV tokens while improving MMLU (`+1.14 pp` on 4x, `74.30%` on 2x) and HumanEval+ (`91.46%`).

---

## Wave 2 SM86 Turbo v4 Engineering (`build_qwen4_overlay_v4.py`)

Turbo v4 builds on Turbo v3 (`VLLM_QWEN4_PLE_THP=1`, `QWEN4_DFLASH_TAP=mix`, SM86 Humming W8A16 FP8 `draft_lm_head`) and adds six new SM86 kernels (integrating [`lulakien/qwen4-35b-a3b-2x3090`](https://github.com/lulakien/qwen4-35b-a3b-2x3090) W8/GDN/QSA foundations alongside upstream `vllm#72079` and `vllm#70473`):

1. **Online per-channel INT8 W8A16 dense projections (`QWEN4_W8=gdn,qsa,hc,shared,mtpfc`):** Compresses narrow BF16 dense projections (`gdn`, `qsa`, `hc`, `shared`, `mtpfc`) at load time using symmetric per-channel INT8 with BF16 activations (target `lm_head` and KV cache stay 100% BF16). Cuts weight-fetch bandwidth across 40 layers, drops verifier step time by `-0.55 ms/step`, and expands lossless BF16 KV capacity by `+59,217` tokens on 4x (`1,134,607` @ 1M) and `+99,144` tokens on 2x (`601,998` @ 512K).
   - **Why INT8 beats `vllm#72110` on SM86:** Upstream `vllm#72110` quantizes HyperConnection projections to FP8, which requires SM89+ native FP8 tensor cores and is unavailable on RTX 3090. Per-channel INT8 W8A16 gives higher mantissa precision (`8-bit` vs `E4M3`) and runs natively on SM86 via fused Triton/CUTLASS kernels.
2. **Single-launch fused HyperConnection kernel (`QWEN4_HCFUSE=1`) + `vllm#72079` (`VLLM_QWEN4_HC_COMBINE_NORM_V2=1`):** Replaces unfused HC down/up/combine/norm chains with a single fused launch plus vectorized `hc_combine_norm v2`.
3. **SM86 skinny GEMM + custom GDN/QSA kernels (`QWEN4_SKINNY86=1`, `QWEN4_GDN86=1`, `QWEN4_QSA86=1`):** Replaces low-M cuBLAS dispatch and adds Ampere-tuned GatedDeltaNet and QSA sparse-attention decode kernels (`-0.35 ms/step` stacked on top of `w8dense + hcfuse`).
4. **Fast MoE path for `TP=2` (`QWEN4_MOEFAST=1`):** Eliminates redundant MoE wrapper overhead on `2x RTX 3090` direct NVLink4.
5. **Same-step short-conv prefix sharing fix (`vllm#70473`):** Baked into Turbo v4 so batched requests sharing prefixes within the same scheduling step never corrupt recurrent short-conv state.
6. **100% Unquantized BF16 `4x 3090` recipe:** Running `build_qwen4_overlay_v4.py` with `QWEN4_W8` **unset** keeps official `Qwen/Qwen4-35B-A3B` 100% unquantized while still activating `QWEN4_SKINNY86`, `VLLM_QWEN4_HC_COMBINE_NORM_V2`, `QWEN4_GDN86`, and `QWEN4_QSA86`. Pinning `--gpu-memory-utilization 0.98 --compilation-config.max_cudagraph_capture_size=32` leaves `1.09-1.13 GiB/GPU` of post-warmup KV VRAM (`73,777` BF16 KV tokens, `1.13x @ 64K`) for completely OOM-free 64K + Vision serving.

### Wave 2 Controlled Ablation Ladder (`4x RTX 3090 NVFP4 EP=4`, 1M BF16 KV)

| Arm | Active Configuration | Step Time (ms) | Probe Code (tok/s) | LMX R1 / C1 Probe (tok/s) | KV Pool (Tokens) | NLL | Decision |
|---|---|---|---|---|---|---|---|
| **Wave 1 Baseline** | Turbo v3 + Humming FP8 draft head | 8.70-8.76 | 619.3 | 351.5 / 364.9 | 1,075,390 | 0.9805 | Baseline |
| **Arm 1** | `+ QWEN4_W8=gdn,qsa,hc,shared,mtpfc + QWEN4_HCFUSE=1` | 8.11-8.27 | 643.4 | 409.3 / 439.3 | 1,135,165 | 0.9789 | Keep |
| **Arm 2 (Turbo v4)** | **`+ hc_combine_norm v2 + QWEN4_GDN86=1 + QWEN4_QSA86=1`** | **7.73-7.84** | **680.1** | **418.2 / 442.6** | **1,135,165** | 0.9852 | **WINNER (Champion)** |
| **Arm 3** | `+ QWEN4_DRAFT_BODY_W8=1` | 7.40-7.69 | 530.0 | 455.9 / 397.2 | 1,135,165 | 0.9852 | **REJECTED** (`-22%` code AL: `5.33 -> 3.92`) |
| **Arm 4** | `QWEN4_DRAFT_VOCAB=auto` (`K=98304`) vs FP8 full head | 7.56-7.68 | 645.7 | 370.0 / 460.6 | 1,135,165 | 0.9852 | **REJECTED** (lower R1 AL `2.874`) |
| **Arm 5** | `vllm#71326` (`--adaptive-verification`) | 7.73-8.58 | 618.3 | 358.9 / 456.0 | 1,126,227 | 0.9852 | **REJECTED** (`+1.06 ms/step` overhead on code `c=1`) |

---

## First-Principles SM86 Turbo v3 Foundations (`build_qwen4_overlay_v3.py`)

If you want **zero dense-projection quantization** on `NVFP4`/`FP8`/`6x BF16` without pulling external `lulakien` helper kernels, `build_qwen4_overlay_v3.py` remains completely standalone and self-contained. Live `torch.profiler` traces on `2x RTX 3090 NVFP4 + DFlash2 k=7` showed `98.7%` GPU utilization (`10.06 / 10.19 ms/step`), with five clean SM86 fixes:

1. **Small-M cuBLAS BF16 GEMMs (`VLLM_SM86_SKINNY_GEMM=1`):** Replaces the single SM90+ `with cute.arch.elect_one():` line in `_skinny_gemm.py` with `if (tidx & 31) == 0:` and registers empirically benchmarked RTX 3090 plans (`GDN_ba -50% to -85%`, `GDN/QSA out_proj -18% to -34%`, `Router/Shared -15% to -38%`, `LM_head -10% to -11%`).
2. **80x unfused HyperConnection `down + inject + SiLU` calls (`VLLM_SM86_HC_DOWN_FUSED=1`):** Two-regime custom op (`torch.ops.vllm.sm86_hc_down_silu`): PDL-free CuTe-DSL FMA for `1 <= M <= 4` (`-50.2%` at `M=1`) and Triton split-K Tensor-Core fused kernel for `5 <= M <= 32` (`-44.7%` at `M=32`).
3. **40x unfused `shared_expert_gate + sigmoid + mul` sequences (`VLLM_SM86_FUSED_SHARED_GATE=1`):** Single Triton custom op eliminating 120 tiny kernel launches/step and Marlin SM contention.
4. **20-40 GB CPU-pinned PLE table boot stall (`VLLM_QWEN4_PLE_THP=1`):** Wires `mmap + MADV_HUGEPAGE + cudaHostRegister` into `Qwen4ExpPLEPinnedHostEmbedding`, cutting host allocation from `21.4s` to `1.9s` (`11x` faster boot) with 2 MB hugepage backing.
5. **SM86 W8A16 Humming FP8 `draft_lm_head` (`VLLM_DFLASH_LM_HEAD_QUANT=fp8`):** Fixes two upstream vLLM bugs (`Fp8PtpcOnlineLinearMethod` SM89+ gate + missing `layer.processed_weight_dims = (0, 1)` transpose stride in `online/fp8.py`), unlocking W8A16 FP8 draft `lm_head` on RTX 3090 with zero target weight/logit change.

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
| **Turbo v4 SM86 INT8 `w8dense` + `hcfuse` + `hc_combine_norm v2` + `gdn86/qsa86`** | `4x NVFP4` Wave 2 (`-0.90 ms/step`) | `2x NVFP4` (512K) & `4x BF16` (lossless kernels only, 64K) | `2x NVFP4`: unlocked full `512K` lossless BF16 KV (`601,998` tok, `+99K`) + `370.0 R1 / 411.0 C1` APPROVED. `4x BF16`: OOM-free `64K` + Vision (`288.1 R1 / 288.3 C1`). | Kept |
| **`--enable-expert-parallel` (`EP=4`)** (64 full 512-col Marlin experts/GPU vs 128-col `TP=4` slice) | `4x NVFP4` (`+32.2%` C1) | `4x Official FP8` (512K & 1M) & `4x Unquantized BF16` (64K) | FP8 512K: `+15.3%` C1 (`301.5 -> 347.5`). FP8 1M: `+19.1%` C1 (`269.6 -> 321.2`). | Kept |
| **Turbo v3 SM86 Kernels** (`SKINNY_GEMM`, `HC_DOWN_FUSED`, `FUSED_SHARED_GATE`, `PLE_THP`) | `2x NVFP4` profiling | `6x Unquantized BF16` (`TP=2 x PP=3`, `MTP k=1`) | Step time `9.45 -> 8.71-8.75 ms` (`-7.8%`), tech `+12.5%` (`169.3 -> 190.4`), `LMX R1` `+9.3%`, `SB c2` `+11.4%`. | Kept |
| **DDR4 CPU-UVA PLE (`--engram-config.cpu_offload true`)** vs NVMe offload | `4x FP8` + 8-ch DDR4 audit | All vLLM tiers (`2x`, `4x`, `6x`) & Strata `--ple-io ram` | `+3.8%` decode, `+20.3%` 16K prefill vs NVMe offload; zero SSD wear on token path. | Universal default |
| **`--language-model-only`** (drop `0.83 GiB` Vision encoder) | `2x NVFP4` 1M probe | `2x NVFP4` text-only | Fits full native **1M FP8 KV (`1,061,083` tokens)** on `2x RTX 3090` (`338.4` C1). | Optional 2x 1M recipe |

---

## Abandoned Levers (Do Not Retry on SM86)

- `QWEN4_DRAFT_BODY_W8=1` (Wave 2 Arm 3): Drops Qwen4 DFlash2 code acceptance length by `-22%` (`5.33 -> 3.92`, `680 -> 530 tok/s`). Keep Qwen4 DFlash2 draft body BF16 and quantize only the draft `lm_head` to W8A16 FP8 (`VLLM_DFLASH_LM_HEAD_QUANT=fp8`).
- `QWEN4_DRAFT_VOCAB=auto` (Wave 2 Arm 4): Lowers reasoning acceptance length (`2.874` vs full FP8 Humming head). Leave unset.
- `vllm#71326` `--adaptive-verification` (Wave 2 Arm 5): Adds `+1.06 ms/step` overhead on `c=1` code decode (`680.1 -> 618.3 tok/s`) and trims KV pool (`-8.9K` tokens).
- `vllm#72110` FP8 HyperConnection weights: Requires `>= SM89` native FP8 Tensor Cores; SM86 INT8 `QWEN4_W8` + `QWEN4_HCFUSE=1` is both supported and higher precision.
- `--kv-cache-dtype nvfp4`: SM89+ only (`NotImplementedError` on SM86).
- `VLLM_DFLASH_FC_QUANT=nvfp4` and `VLLM_DFLASH_LAYERS_QUANT=nvfp4`: degrade DFlash2 acceptance by ~20%.
- `4x BF16 HiSparse 1M`: runs short/medium context (`278.5/260.6 tok/s`, `NLL 0.9873`) but OOMs on 1M prefill (`gather_resident_rows` 922 MiB spike). Use `4x BF16 Turbo v4` at `64K` (`73,777` KV) for OOM-free unquantized BF16 on 96 GB.
- `RadixArk/Qwen4-35B-A3B-NVFP4` on `1x RTX 3090`: `22.93 GiB` text-only weights OOM by `768 MiB` during Marlin scale repack (use Strata `UD-IQ4_XS` on 1x 24 GB).
- `EP=2` on `2x RTX 3090` NVLink4: slower than `TP=2` (`10.07` vs `9.91 ms/step`, since 256 cols/GPU already saturates Marlin).
- Strata `--draft dflash2` on `q4_lite`, Strata `--spec 5/6`, Strata `--lookup-chain 2`, `VLLM_TP4_HIER_CE=0`, `--enable-batch-sharded-sampling`, `VLLM_SM86_QSA_FP8_WIDE=1`, DFlash2 on `PP=3`.

---

## Quickstart

### 1a. Build the Wave 2 Turbo v4 Overlay (Recommended for `2x`/`4x RTX 3090`)

Clone this repo alongside [`TheInfamousJrod/vllm-nvlink-pair-comm`](https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm) and [`lulakien/qwen4-35b-a3b-2x3090`](https://github.com/lulakien/qwen4-35b-a3b-2x3090) (for the W8/GDN/QSA SM86 Triton helpers):

```bash
git clone https://github.com/TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning.git
git clone https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm.git
git clone https://github.com/lulakien/qwen4-35b-a3b-2x3090.git

python3 qwen4-35b-a3b-sm86-sm120-tuning/build_qwen4_overlay_v4.py \
  --from-image vllm/vllm-openai:qwen4 \
  --out /path/to/qwen4-opt-v4 \
  --lulakien-repo ./qwen4-35b-a3b-2x3090 \
  --nvlink-repo ./vllm-nvlink-pair-comm
```

### 1b. Build the Standalone Turbo v3 Overlay (Zero External Helper Dependency)

If you want a single-script overlay with zero external kernel repos (also used by `6x BF16 TP2xPP3` and `4x FP8`):

```bash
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
| [`examples/launch-4x-3090-nvfp4-ep4-turbo-v4-1m-bf16kv.sh`](./examples/launch-4x-3090-nvfp4-ep4-turbo-v4-1m-bf16kv.sh) | `4x RTX 3090` | `RadixArk/Qwen4-35B-A3B-NVFP4` (`EP=4`, **Turbo v4**) + DF2 k=7 | **1M** (`1.13M`) `BF16` KV | Yes |
| [`examples/launch-2x-3090-nvfp4-turbo-v4-512k-bf16kv.sh`](./examples/launch-2x-3090-nvfp4-turbo-v4-512k-bf16kv.sh) | `2x RTX 3090` | `RadixArk/Qwen4-35B-A3B-NVFP4` (**Turbo v4**) + DF2 k=7 | **512K** (`602K`) `BF16` KV | Yes |
| [`examples/launch-4x-3090-bf16-ep4-turbo-v4-64k-bf16kv.sh`](./examples/launch-4x-3090-bf16-ep4-turbo-v4-64k-bf16kv.sh) | `4x RTX 3090` | `Qwen/Qwen4-35B-A3B` (**100% BF16**, Turbo v4 lossless) + DF2 k=7 | **64K** (`73.8K`) `BF16` KV | Yes |
| [`examples/launch-1x-3090-strata-iq4xs.sh`](./examples/launch-1x-3090-strata-iq4xs.sh) | `1x RTX 3090` | Strata `UD-IQ4_XS` + Q4_0 MTP | 256K `int8` KV | CPU (`strata-vision`) |
| [`examples/launch-2x-3090-nvfp4-480k-bf16kv.sh`](./examples/launch-2x-3090-nvfp4-480k-bf16kv.sh) | `2x RTX 3090` | `RadixArk/Qwen4-35B-A3B-NVFP4` (Turbo v3, BF16 dense) + DF2 k=7 | 480K `BF16` KV | Yes |
| [`examples/launch-2x-3090-nvfp4-1m-fp8kv.sh`](./examples/launch-2x-3090-nvfp4-1m-fp8kv.sh) | `2x RTX 3090` | `RadixArk/Qwen4-35B-A3B-NVFP4` (Turbo v3) + DF2 k=7 | **1M** `FP8` KV | Text-only |
| [`examples/launch-4x-3090-nvfp4-ep4-1m-bf16kv.sh`](./examples/launch-4x-3090-nvfp4-ep4-1m-bf16kv.sh) | `4x RTX 3090` | `RadixArk/Qwen4-35B-A3B-NVFP4` (`EP=4`, Turbo v3 BF16 dense) | **1M** (`1.08M`) `BF16` KV | Yes |
| [`examples/launch-4x-3090-fp8-ep4-512k-bf16kv.sh`](./examples/launch-4x-3090-fp8-ep4-512k-bf16kv.sh) | `4x RTX 3090` | `Qwen/Qwen4-35B-A3B-FP8` (`EP=4`, Turbo v3) + DF2 k=7 | 512K `BF16` KV | Yes |
| [`examples/launch-4x-3090-fp8-ep4-1m-fp8kv.sh`](./examples/launch-4x-3090-fp8-ep4-1m-fp8kv.sh) | `4x RTX 3090` | `Qwen/Qwen4-35B-A3B-FP8` (`EP=4`, Turbo v3) + DF2 k=7 | **1M** `FP8` KV | Yes |
| [`examples/launch-6x-3090-bf16-tp2xpp3-1m-bf16kv.sh`](./examples/launch-6x-3090-bf16-tp2xpp3-1m-bf16kv.sh) | `6x RTX 3090` | `Qwen/Qwen4-35B-A3B` (`TP=2 x PP=3`, Turbo v3) + MTP k=1 | **1M** `BF16` KV | Yes |

*Bridgeless PCIe rigs:* Replace `VLLM_TP4_HIERAR=1 ...` or `VLLM_TP2_NVLINK=1` with `VLLM_PCIE_COMM=1` (or leave `VLLM_PCIE_FALLBACK=1` enabled so `vllm-nvlink-pair-comm` falls back to Copy-Engine DMA automatically).

---

## Companion Repositories & Mirrors

- **Interactive Hardware x Model Benchmark Hub:** [GitHub Repo](https://github.com/TheInfamousJrod/local-llm-hardware-benchmarks) | [Live GitHub Pages](https://theinfamousjrod.github.io/local-llm-hardware-benchmarks/) | [Live HF Space](https://huggingface.co/spaces/ronburgundyswanson/local-llm-hardware-benchmarks) | [HF Benchmark Dataset](https://huggingface.co/datasets/ronburgundyswanson/local-llm-hardware-benchmarks-data)
- **Hugging Face Mirror & Collection:** [`ronburgundyswanson/qwen4-35b-a3b-sm86-sm120-tuning`](https://huggingface.co/datasets/ronburgundyswanson/qwen4-35b-a3b-sm86-sm120-tuning) | [Full Toolkit Collection](https://huggingface.co/collections/ronburgundyswanson/local-llm-hardware-benchmarks-and-vllm-tuning-toolkits-6b1474aa4df96aab3c8ed7f6)
- **LLM GPU Overclocking, V/F Undervolting, BAR0 GDDR6X Telemetry & 30-Min Soak Toolkit:** [`TheInfamousJrod/llm-gpu-oc-undervolt-toolkit`](https://github.com/TheInfamousJrod/llm-gpu-oc-undervolt-toolkit) | [HF Mirror](https://huggingface.co/datasets/ronburgundyswanson/llm-gpu-oc-undervolt-toolkit)
- **User-space NVLink-pair & Pure-PCIe collectives (`TP2`/`TP4`/`TP8`, PP-safe):** [`TheInfamousJrod/vllm-nvlink-pair-comm`](https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm)
- **End-to-end speed, long-context & quality benchmark harness:** [`TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests`](https://github.com/TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests)
- **Inkling-2-Mini SM86 (RTX 3090) lossless tuning:** [`TheInfamousJrod/inkling2-sm86-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning)
- **Inkling-2-Mini SM120 (RTX 5090) lossless tuning:** [`TheInfamousJrod/inkling2-sm120-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm120-lossless-tuning)
- **Inkling-2-Mini DFlash2 vLLM patches:** [`TheInfamousJrod/inkling2-dflash2-vllm`](https://github.com/TheInfamousJrod/inkling2-dflash2-vllm)
- **Qwen3.8-27B SM86 (RTX 3090) tuning:** [`TheInfamousJrod/qwen38-27b-sm86-tuning`](https://github.com/TheInfamousJrod/qwen38-27b-sm86-tuning)

## License

Apache 2.0 (matching vLLM).
