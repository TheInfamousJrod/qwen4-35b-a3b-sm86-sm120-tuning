# Qwen4-35B-A3B Tuning Toolkit (SM86 RTX 3090 & SM120 RTX 5060 Ti / 5090)

First-principles vLLM optimization overlays (`Turbo v4` + `Turbo v3` for SM86, Marlin + NVFP4 QSA KV + THP UVA for SM120), multi-tier serving recipes, and verified speed + quality benchmarks for **Qwen4-35B-A3B** across consumer Ampere (`1x`, `2x`, `4x`, and `6x RTX 3090`) and Blackwell (`1x` and `2x RTX 5060 Ti 16 GB`, `1x RTX 5090`) workstations.

Every kernel in `build_qwen4_overlay_v4.py` and `build_qwen4_overlay_v3.py` is env-var-gated and CUDA-graph safe, keeping the target `lm_head` and KV cache unquantized BF16 on SM86 while scaling cleanly from `1x` to `6x` GPUs.

- **Dec 19 SM86 `1x 3090` Cross-Pollination Jump (`seppia 47d07d2e` + `scoltzero-v2`):** Upgrading `seppia` to `47d07d2e55603c4b0be89ce9c329d70cacd44871` (`#396/#397/#398`, `sm_86`, plus the 11-line `draft_n` patch in [sm86-sm120-frontier-moe-tuning](https://github.com/TheInfamousJrod/sm86-sm120-frontier-moe-tuning)) with `scoltzero/Qwen4-35B-A3B-DFlash2-v2` on `UD-IQ4_XS` (`262K` FP8 KV, text-only, `296.7 W`, `42 C` Core / `56 C` VRAM, `0` Xids) lifts Verified `1x RTX 3090` (`iters=7`, `b=1`, `out=1024`, Thinking ON) to **`538.9 R1`** (`4,722.9` PF, `51.81%` acc, `cmxuz727r004wpc01y1bturkp`, **`+22.1%`** vs Dec 19 scout `2d65401` `441.3`) and **`468.7 C1`** (`4,612.1` PF, `40.77%` acc, `cmxuz76bi004zpc01cn3eyahf`, **`+1.1%`** vs scout `463.8` / **`+8.0%`** vs Dec 15 `v0.7.0` `433.8`), overtaking `qwen4_fast v0.4.0` (`465.3 / 433.3`) as the `1x 3090` tier leader. `QEngine v2.5.0` (`2cfbac7`) was also tested on `1x` (`KF4` `262K`: `381.4/460.8` `incoai`, `415.7/403.0` `scoltzero-v2`), `2x` (`INT6` `1M` `kv4` `f7`: `485.7/487.8`), and `4x` (`INT6` `1M` `fp8` `f7`: `473.0/501.6`), so `QEngine v2.4.0` stays the published `2x/4x` leader.
- **On `1x` & `2x RTX 5060 Ti 16 GB (SM120 Blackwell, stock 180 W/card, live P0 14,001 MHz GDDR7, 393.3/393.6 GB/s D2D)`:** On `1x 16 GB`, **`seppia v0.7.0`** (`UD-IQ4_XS`, `177/256` GPU LRU expert cache @ `97.8%` hit rate, `262K` FP8 KV, text-only, `+6-line` telemetry-only `draft_n` patch) reaches Verified **`250.4 R1 / 216.4 C1`** (`0.9815` NLL / `94.58%` top-1 cross-check, **`104.7 W`**, `41 C`). On `2x 16 GB` (`PCIe Gen4 x8 PHB + BAR1-P2P 14.05 GB/s`), **`capy-flash v0.17.8`** (`Feyd89 NVFP4-A16` W4A16, 100% resident experts, `262K` INT8 KV, MTP-3 + shortlist) hits Verified **`242.8 R1 / 230.0 C1`** with `2.32x` faster prefill (`2,448.8` vs `1,056.3 tok/s`) and `2.33x` lower TTFT (`128.6` vs `299.2 ms`) at `221.3 W` (`40/43 C`). See the Dec 15 section below for full disclosures and `vLLM` Marlin vs Cutlass gating.
- **Dec 15 SM86 Cross-Engine Jump (`QEngine v2.4.0` & `seppia v0.7.0`, P0 `10,601 MHz`, text-only):** `QEngine v2.4.0` (`A-INT6`, `RadixArk` DFlash2, `--vision 0`) lifts `4x 3090` `1M` FP8 KV (`3.98M` pool) to Verified **`521.9 R1 / 501.4 C1`** (`+31.0% R1 / +10.2% C1` vs `4x` vLLM NVFP4 `1M`), `2x 3090` `1M` INT4 KV (`1.541M` pool) to **`507.5 R1 / 533.9 C1`** (`+60.9% R1` vs Dec 11 `2x` NVFP4 `1M` `315.5`; `+28.5% R1 / +27.8% C1` vs `2x` NVFP4 `512K`), and `2x 3090` `262K` FP8 KV (`892K` pool) to **`488.7 R1 / 483.3 C1`** (`C4 952.9`, `0.9743` NLL). On `1x 3090`, `seppia v0.7.0` (`UD-IQ4_XS`, `--no-vision`) hits Verified **`433.8 C1`** (`262K` FP8 KV, `4,882.9` prefill `+42.6%`) and the first verified `1x 3090` `1M` (`SEAL2` KV) at **`395.0 R1 / 414.8 C1`**. Keep `vLLM Turbo v4` below when native Vision or lossless BF16 KV is required.
- **On `1x RTX 5090 (SM120 Blackwell, water-cooled, <= 575 W, +300 MHz / +5500 GDDR7)`:**
  - **Peak `0..1M` (`Basalt v0.7.3+sm120-opt` & `basalt-ddtree-s2`, `1M NVFP4 KV + Vision`, `23.2 GiB`, `33-36 C`, `0.9828` NLL / `93.67%` top-1):** Porting the 5-file bit-exact `sm_120a` patch from `CallitaCrushes/blackwell-builder-lab` (`0.00e+00` NLL diff vs stock Basalt) and swapping in `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` lifted Verified `b=1` LocalMaxxing to **`936.6 R1`** (`cmxkzlpmi007jpe018ash1z0v`, `+65.4 tok/s` vs Dec 11 `871.2`), **`1,736.8 C4`**, and **`2,559.2 R8`** (`2,206.8 C8` with `RadixArk`). Sharp-Q (`df2_draw_temp=0.25`) reached the all-time `1x 5090` Qwen4 **`840.8 C1`** (`cmxlh45gy000toq01yk5a8t3n`), and our 5-subsystem `basalt-ddtree-s2` (Lattice-DDTree + lossless Two-Stage SpecInfer Multi-Child Leviathan, `6/6` bit-exact, `0.00e+00` NLL diff) reached Verified **`833.9 C1`** (`cmxlh43iu000moq01oi36sk0v`) / **`918.0 R1`** (`cmxlh44ia000poq01m8ybts4q`). Launching with **`--answer-room 0 --max-running 1`** resolved Basalt's `1M` decode collapse (`123.4 tok/s`, `2,896 ms` TTFT -> **`416.9 tok/s`, `534.6 ms` TTFT**, **`3.38x`** faster, beating vLLM Marlin `369.6` by `+12.8%`), passing **3/3 NIAH recall** through `979,691` tokens (`26,500.5 tok/s` cold prefill, `541.9 tok/s` decode).
  - **1M vLLM OpenAI Stack (`vLLM` Marlin W4A16 + `OceanZ`/`RadixArk` DFlash2 `k=7` + `vllm#72087/#72097` NVFP4 QSA KV + Vision ON):** Verified **`639.4 R1`** (`RadixArk`, `3.76x` stock vanilla) / **`637.2 C1`** (`OceanZ`, `+21.4` vs Dec 6 `615.8`, `cmxu3jryf006rpl01wzux0qtq`), Official 15/15 Matrix `cmxjehubq008bqs01b1mpnluz` (`c8_0=1,319.7`, `c8_16k=1,284.6`, `pf_128k=24,881`), `691.7 tok/s` code archetype (`5.25-5.26 ms/step`), `511.1 / 737.5 / 1,029.5 tok/s` `SPEED-Bench 1k c1/c2/c4`, `84/84 (100%)` 1M recall (`369.6-492.6 tok/s` at 1M), `0.9740-0.9827` NLL, and `90.24%` HumanEval+. Daily `450 W eff` undervolt (`+350/3000`) retains `99.5%` of `575 W` `R4` speed at `-65 to -81 W`.
  - **4-Bit GGUF Generalist Reference (`llama.cpp 1.1.1-dev` `2ce91a9`, `unsloth` `UD-Q4_K_XL`, `131K Q8_0 KV`, `PLE=CPU`):** Verified **`272.8 R1`** (`1207` `MTP Q8_0`, `cmxu3kqe3007upl012dbjcaxe`) / **`291.1 C1`** (`dymoo hc_mean Q8_0` DFlash2, `cmxu3kton007xpl01pa9xy11q`) with **`0.9740` NLL (`-0.0018`, `95.71%` top-1)** (`27.6 GiB`, `33 C`, `357 W`). SM120-native Basalt runs `2.9x-3.4x` faster on the same GPU.
  - **Community Variants & Engine Evaluations:** `nokeepai/Qwen4-35B-A3B-Unbound-Basalt` (`0.9500` NLL, `430.8 tok/s` @ `1M`, Vision PASS) cut thinking tokens by **`-40%` to `-49%`** (`1.40x-1.76x` faster wall-clock with 4/4 correctness) and gained `+39.2 R1 / +19.9 C1` under `basalt-ddtree-s2`. `Lesilva/quasar v0.22.0` (`--mem-fraction-static 0.85` required on 32 GB, `477K` KV cap) hit `583.1 R1 / 686.7 C1 / 2,075.0 C8` with `dari-ai` (trailing `basalt-opt` on every axis). `qwengine` (`718.0 R1 / 710.2 C1`) and `qwen4_fast` HQ `--fp6 --dense-bf16` (`690.0 R1 / 655.9 C1`, `0.9822` NLL) passed locally, whereas `qwen4_fast --fp4/--fp6` fast modes were rejected on NLL (`+0.0164..+0.0268`, `89.7%-92.5%` top-1).
- **On `4x RTX 3090 (SM86 Ampere, 2x NVLink4 pairs, Zagitta/gpu-unlock + 32 GiB ReBAR + BAR1-P2P + P0 + Turbo v4 / dev840)`:**
  - `RadixArk/Qwen4-35B-A3B-NVFP4` (`EP=4` + Turbo v4 `w8dense` INT8 + single-launch `hcfuse` + `hc_combine_norm v2` + `gdn86/qsa86` + SM86 Humming W8A16 FP8 `draft_lm_head` + `DFlash2 k=7`) hits **`7.35-7.40 ms/step`** (`7.73-7.87 ms` stock clocks), delivering **`634.3 tok/s`** full-suite code (`680.1` probe), **`362.2 / 581.9 / 765.5 tok/s`** on `SPEED-Bench 1k c1/c2/c4` (`212.8` on `16k c1`), Verified `b=1` LocalMaxxing **`398.5 tok/s` `reasoning-v1`** / **`455.1 tok/s` `code-v1`** (`1,054.0 tok/s` local `c=4`), **`398.8 tok/s`** 1M decode (`0.366s` warm 1M TTFT), **`1,134,607`** lossless BF16 KV tokens with Vision loaded, **`73.86%` MMLU-1140**, **`98.5%` GSM8K-200**, **`91.46%` HumanEval+ (`150/164`)**, and **`84/84` (100%)** 1M recall (`0` Xids).
  - Official **`Qwen/Qwen4-35B-A3B-FP8`** reaches Verified **`360.3 R1 / 391.3 C1`** (`918.8` local `C4`, `0.9826` NLL / `96.72%` top-1) on `512K` BF16 KV Turbo v4 OC, and with `vLLM dev840_sm86` + `vllm#73459` NVFP4 KV + P0 + BAR1-P2P (`dari-ai`, **`2.72M` KV pool, `2.59x` @ 1M**) reaches Verified **`343.1 R1`** (`cmxu3d4v6004tpl01vthagpen`) / **`347.2 C1`** (`cmxu3dtse004wpl01b6vjaiir`), `839.1` local `C4`, `0.9801` NLL / `95.48%` top-1.
- **On `2x RTX 3090 (SM86 Ampere, 1x NVLink4 pair, Zagitta/gpu-unlock + Wave 2 Turbo v4 + P0 / OC)`:** Fits full **`512K` lossless BF16 KV (`601,998` tokens, `1.15x` @ 512K) + Vision ON** at **`7.44-7.58 ms/step`**, Verified `b=1` LocalMaxxing **`394.9 R1 / 417.6 C1`** (`948.0` local `C4`), **`358.1 / 543.7 / 676.7 tok/s`** `SPEED-Bench 1k c1/c2/c4` (`220.9` on `16k c1`), **`385.6 tok/s`** 496K decode (`0.231s` warm TTFT), **`74.30%` MMLU-1140**, **`99.0%` GSM8K-200**, and **`78/78` (100%)** 496K recall (`0` Xids). With merged **`vllm#73459` (SM86 NVFP4 QSA KV + `#72096` guard)** on `vLLM 0.35.0rc1.dev840+`, `2x 3090` fits **`2.04M` KV tokens (`1.95x` full 1M) WITH Vision PASS** (`340.2 R1 / 328.9 C1 / 879.8 C4` local P0; held from LMX at `0.9860` NLL, `0.0002` above our strict `+0.010` Marlin-variance gate).
- **On `4x` & `6x` RTX 3090 Unquantized BF16 (Zero Weight Quantization):** `4x BF16` `64K` lossless BF16 KV (`73,777` tokens) + Vision + DFlash2 hits **`343.5 R1 (+19.2%) / 342.6 C1 (+18.8%)`** (`9.79-10.10 ms/step`, `0.9790-0.9817` NLL), while **`vllm#73459` NVFP4 QSA KV** (`dev840_sm86` + P0 + BAR1-P2P, `incoai`) expands `4x BF16` over 10x to **`747.6K` KV tokens (`512K` + Vision, `1.43x`)** at Verified **`297.4 R1`** (`cmxla9472001co601gzchoume`) / **`299.1 C1`** (`cmxlhybzh0014oq0143eyr5fq`), `645.1 C4`, `0.9810` NLL / `95.48%` top-1. On **`6x BF16` (`TP=2 x PP=3`, `1M` BF16 KV + Vision, `MTP k=4` + P0 + 6x BAR1-P2P)**, Turbo v4 lifted Verified `b=1` to **`216.4 R1`** (`cmxlhygtx001foq01kros4huo`) / **`237.4 C1`** (`cmxlhz0mp001moq01tg8meqj3`) and **`715.7`** stock-P0 `C4` (`0.9784` NLL / `96.38%` top-1, `68 C` BAR0 junc, `0` Xids).
- **On `1x RTX 3090 (24 GB, SM86 single GPU, `350 W +120/+2200` OC)`:** Bare-metal `qwen4_fast v0.4.0` (CU13.2 `sm_86` real-telemetry build, Lattice-DDTree on `UD-IQ4_XS` + `OceanZ`/`RadixArk` Q8_0, `262K` INT8 KV) smashed prior 1x records at Verified **`465.3 R1 / 433.3 C1`** (`0.9885` NLL / `94.80%` top-1, `0-Diff`, `<= 71 C / <= 78 C` BAR0). Native `qwengine` runs untouched HF `RadixArk/Qwen4-35B-A3B-NVFP4` directly in `22.45 GiB` (`256K` `k8v8`) at Verified **`308.2 R1 / 318.1 C1`** plus the first APPROVED `1x 3090` Qwen4 KV-Cache sweep (`295.7 -> 243.1 tok/s` across `16K..229K`). Keep `alesha-pro/Strata` (`298.2 R1 / 296.5 C1`, `330.1` code) when you need CPU Vision (`strata-vision`) + `100%` CRUD-Bench (`8/8`) on 1x 24 GB.

---

## Multi-Tier Benchmark Summary (RTX 3090 SM86 & RTX 5090 SM120)

Reference test platforms:
- **SM86 (RTX 3090 tiers):** Threadripper PRO 3955WX, 256 GB 8-channel Registered ECC DDR4 @ 2667 MT/s (`~170.7 GB/s`), 6x RTX 3090 24 GB arranged in 3 direct NVLink4 pairs with `32 GiB` OEM ReBAR VBIOSes, patched `595.112.07-p2p` BAR1 PCIe P2P + NVLink4 coexistence (`72/72` P2P OK), `CudaNoStablePerfLimit` (`0x166c5e=0`) P0 state, `iommu=pt pcie_aspm=off`, `Zagitta/gpu-unlock` (142 TFLOPS BF16). Certified 2026-12-13 30-min simultaneous dual-endpoint P0 thermal soak (`balanced --mem 1700 --worker-cap 1830`, `P0 10,601 MHz`, `1,653.4 W` avg): **`64 C` peak Core / `84 C` peak BAR0 GDDR6X junction**, `0` Xids, `0` thermal throttle.
- **SM120 (RTX 5090 tier):** AMD EPYC 7532, 128 GB DDR4 (`ulimit -l unlimited`), 1x water-cooled RTX 5090 32 GB (`<= 575 W` power cap, verified ECC-clean `+300 MHz` core / `+5500` mem OC, `1,813.7 GB/s` copy, peak measured: `52 C`).

### 1. Speed, Concurrency & Long-Context Scaling

| Configuration (GPUs / Engine / Quant / KV / Max Ctx) | KV Pool (Tokens) | Archetypes Code / Tech / Prose (tok/s) | Step Time (ms) | SPEED-Bench 1k c1 / c2 / c4 (tok/s) | SPEED-Bench 16k c1 (tok/s) | LMX R1 / C1 (tok/s) | 10K Prefill (tok/s) | Max-Ctx Prefill / Decode / Warm TTFT | Cold & Warm Recall | Max Temp |
|---|---|---|---|---|---|---|---|---|---|---|
| **1x RTX 5090 `Basalt v0.7.3+sm120-opt` / `ddtree-s2` `NVFP4`** (1M NVFP4 KV + Vision + `dari-ai` DF2) | 1,048,576 | - | **4.00-4.19** | local `C4`: **1,736.8** (`R8`: **2,559.2**) | **720.4** @ 16K | **936.6** (`opt`) / **840.8** (`dt025`) / **833.9** (`ddtree-s2`) | **44,689** (16K) | 128K pf: **42,535**; **1M dec: 416.9** (`0.535s` TTFT) | **3/3 NIAH (`980K`)**, `+0.0069` NLL | **36 C** |
| **1x RTX 5090 vLLM `NVFP4` Marlin SM120** (1M NVFP4 Sparse QSA + Vision + `OceanZ`/`RadixArk` DF2 k=7) | **1,137,242** | **691.7** / **362.9** / **374.2** | **5.20-5.38** | **511.1** / **737.5** / **1,029.5** | **349.7** | **639.4** / **637.2** (local c4: 1,420.1) | **25,154** | 1M: **19,572** / **369.6-492.6** / 0.637s | **84/84 (100%)** | **52 C** |
| **1x RTX 5090 `llama.cpp` `UD-Q4_K_XL`** (131K Q8_0 KV + `PLE=CPU`, `MTP`/`dymoo` DF2) | 131,072 | - | - | 1-slot (`out=1024`) | - | **272.8** (`MTP`) / **291.1** (`dymoo`) | - | 131K Q8_0 (`27.6 GiB`, `357 W`) | **`-0.0018` NLL / `95.71%`** | **33 C** |
| **4x RTX 3090 vLLM `NVFP4` EP=4 Turbo v4** (1M BF16 KV + Vision + DF2 k=7) | **1,134,607** | **634.3** / 247.5 / 263.0 | **7.73-7.87** | **334.1** / **542.0** / **706.4** | **206.2** | **367.5** / **439.8** (APPROVED) | 12,451 | 1M: 8,146 / **398.8** / 0.366s | **84/84 (100%)** | 75 C |
| **2x RTX 3090 vLLM `NVFP4` Turbo v4** (512K BF16 KV + Vision + DF2 k=7) | **601,998** | 571.4 / 259.1 / 258.9 | 7.84-8.04 | **339.8** / 526.9 / 679.0 | **208.4** | **370.0** / **411.0** (APPROVED) | 12,593 | 496K: 9,949 / 385.6 / 0.231s | **78/78 (100%)** | 68 C |
| **4x RTX 3090 vLLM `BF16` EP=4 Turbo v4** (64K BF16 KV + Vision + DF2 k=7) | 73,777 | 475.4 / 194.8 / 189.3 | 10.41-10.82 | 242.5 / 381.7 / 360.7 | 156.2 | 288.1 / 288.3 (APPROVED) | 11,669 | 48K: 11,375 / 252.0 / 0.134s | **48/48 (100%)** | 68 C |
| **1x RTX 3090 `qwen4_fast v0.4.0` `UD-IQ4_XS`** (262K int8 KV + Lattice-DDTree, `350 W` OC) | 262,144 | - | - | 1-slot (`out=1024`) | - | **465.3** (`OceanZ`) / **433.3** (`RadixArk`) | - | 256K fit (`0.9885` NLL / `94.80%` top-1) | 0-Diff | 71 C |
| **1x RTX 3090 `qwengine` `NVFP4`** (256K `k8v8` KV + `OceanZ` DF2, `350 W` OC) | 262,144 | - | - | 1-slot (`out=1024`) | - | **308.2** / **318.1** | - | 229K LMX KV: 243.1 dec / 0.087s | 4/4 LMX KV | 71 C |
| **1x RTX 3090 Strata `UD-IQ4_XS`** (256K int8 KV + CPU Vision + Q4_0 MTP) | 262,144 | 330.1 / 260.5 / 241.8 | 3.03* | 1-slot FIFO | 3,660 pf (16K) | 298.2 / 296.5 (pk 322.8) | 3,135 | 240K: 2,874 / 224.8 / **0.094s** | 36/36 (100%) | 64 C |
| **2x RTX 3090 vLLM `NVFP4` `vllm#73459`** (1M **NVFP4 KV + Vision** + `incoai` DF2, P0) | **2,040,000** | - | - | local `C4`: 879.8 | - | 340.2 / 328.9 (local P0) | - | 1M fit (`1.95x` KV + Vision, `0.9860` NLL) | Vision PASS | 52 C (74 C BAR0) |
| **4x RTX 3090 vLLM `FP8` `1M` `dev840` + P0** (1M **NVFP4 KV + Vision** + `dari-ai` DF2) | **2,720,000** | - | - | local `C4`: **839.1** | - | **343.1** / **347.2** (APPROVED) | - | 1M fit (`2.59x` KV + Vision, `0.9801` NLL) | `95.48%` top-1 | 51 C (64 C BAR0) |
| **4x RTX 3090 vLLM `FP8` (`1207`) EP=4 Turbo v4 OC** (512K BF16 KV + Vision + `incoai` DF2) | 747,123 | 581.4 / 231.4 / 216.0 | 9.15-9.35 | 279.7 / 440.5 / 646.2 (`918.8` C4) | 174.8 | **360.3** / **391.3** (APPROVED) | 12,421 | 496K: 10,078 / 213.1 / 0.211s | 39/39 (100%) | 71 C |
| **4x RTX 3090 vLLM `FP8` EP=4 v3** (1M FP8 KV + Vision + DF2 k=7) | 1,410,831 | 526.2 / 198.9 / 213.6 | 9.68-9.99 | 274.8 / 444.4 / 623.0 | 183.5 | 303.1 (mean 339.6) / 321.2 | 13,122 | 1M: 8,609 / 254.5 / 0.388s | 42/42 (100%) | 74 C |
| **4x RTX 3090 vLLM `BF16` `vllm#73459` + P0** (512K **NVFP4 KV + Vision** + `incoai` DF2) | **747,600** | - | - | local `C4`: **645.1** | - | **297.4** / **299.1** (APPROVED) | - | 512K fit (`1.43x` KV, 0 weight quant) | `0.9810` NLL / `95.48%` | 53 C (68 C BAR0) |
| **6x RTX 3090 vLLM `BF16` (`MTP k=4`) Turbo v4 + P0 + BAR1-P2P** (TP2xPP3, 1M BF16 KV + Vision) | 1,220,000 | 221.9 / 190.4 / 188.0 | 8.71-8.75 | stock-P0 `C4`: **715.7** | 159.5 | **216.4** / **237.4** (APPROVED) | 15,741 | 1M: 17,031 / 168.2 / 1.208s | `0.9784` NLL / `96.38%` | 53 C (68 C BAR0) |

*For Strata, `3.03 ms` is effective per-output-token latency including native MTP acceptance; all vLLM rows show verifier step time (`ms/step`).
*Vanilla vLLM baselines (no spec, stock collectives, stock clocks): `1x 5090 NVFP4` (`170.1 tok/s`, `5.88 ms/step`, `184K` BF16 KV), `4x 3090 FP8` (`146.0 tok/s`, `6.84 ms/step`, `SB 1k=138.9/236.2/413.3`), `2x 3090 NVFP4` (`142.1 tok/s`, `7.04 ms/step`), `6x 3090 BF16` (`122.1 tok/s`, `8.19 ms/step`, `SB 1k=116.7/210.5/322.0`).
*Verified LocalMaxxing IDs (Wave 2 Turbo v4, all `APPROVED`):
- `4x NVFP4 Turbo v4`: R1 `cmxu3g9sr005spl01a6rasvk4` (`367.5`), C1 `cmxu3hfw9005vpl01oib4p5wl` (`439.8`), 5/5 KV-cache points through `921K` (`cmxb13qa804qor0017l30v234`, `cmxb13y9404qxr001gjr1t6km`, `cmxb13v8y04qrr00141nr89ok`, `cmxb13xky04qur001ysukc8j1`, `cmxb13ypo04r0r001fqqzl926`), 17-cell Inference Matrix (`0..512K`, `590.6` max agg).
- `2x NVFP4 Turbo v4`: R1 `cmxu3idnc005ypl010qedwbo7` (`370.0`), C1 `cmxu3igtp0061pl01rnyti1kp` (`411.0`), 14-cell Inference Matrix (`0..256K`, `579.9` max agg).
- `4x Unquantized BF16 Turbo v4`: R1 `cmxb45lx60003s201i72kkk5h` (`288.1`), C1 `cmxb46e850006s2019v3ukpd0` (`288.3`), 6-cell Inference Matrix (`0..48K`, `285.8` max agg).
- **Dec 12-13 Verified Qwen4 Champions (7-iter odd, `b=1`, `out=1024`, `verifiedRun=True`, all `APPROVED`):**
  - `1x 5090 Basalt v0.7.3+sm120-opt` + `dari-ai` (`1M` NVFP4 KV + Vision): R1 **`936.6`** (`cmxkzlpmi007jpe018ash1z0v`).
  - `1x 5090 Basalt v0.7.3+sm120-opt-dt025` (Sharp-Q `df2_draw_temp=0.25`): C1 **`840.8`** (`cmxlh45gy000toq01yk5a8t3n`).
  - `1x 5090 Basalt v0.7.3+sm120-ddtree-s2` (Two-Stage SpecInfer Lattice-DDTree): C1 **`833.9`** (`cmxlh43iu000moq01oi36sk0v`), R1 **`918.0`** (`cmxlh44ia000poq01m8ybts4q`).
  - `4x 3090 BF16 512K NVFP4 KV` (`dev840`, `incoai`, P0 + BAR1-P2P): R1 **`297.4`** (`cmxla9472001co601gzchoume`), C1 **`299.1`** (`cmxlhybzh0014oq0143eyr5fq`).
  - `4x 3090 Official FP8 1M NVFP4 KV` (`dev840`, `dari-ai`, P0 + BAR1-P2P): R1 **`343.1`** (`cmxu3d4v6004tpl01vthagpen`), C1 **`347.2`** (`cmxu3dtse004wpl01b6vjaiir`).
  - `6x 3090 BF16 1M` (`Turbo v4` `TP=2 x PP=3` `MTP k=4`, P0 + 6x BAR1-P2P): R1 **`216.4`** (`cmxlhygtx001foq01kros4huo`), C1 **`237.4`** (`cmxlhz0mp001moq01tg8meqj3`).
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

*`RadixArk/Qwen4-35B-A3B-NVFP4` quantizes only the 256 routed MoE experts (`16.88 GiB`, `group_size=16`) while keeping all attention (Gated DeltaNet + QSA), embeddings, `lm_head`, HyperConnections, router, and shared expert in unquantized BF16 (`5.26 GiB`). On SM86, Marlin runs W4A16 with full 16-bit activations. In Turbo v4, online per-channel INT8 W8A16 (`QWEN4_W8=gdn,qsa,hc,shared`) quantizes only those narrow dense projections on load (leaving target `lm_head`, embeddings, and KV cache untouched BF16), freeing ~59-99K extra BF16 KV tokens while improving MMLU (`+1.14 pp` on 4x, `74.30%` on 2x) and HumanEval+ (`91.46%`).

---

## Wave 2 SM86 Turbo v4 Engineering (`build_qwen4_overlay_v4.py`)

Turbo v4 builds on Turbo v3 (`VLLM_QWEN4_PLE_THP=1`, `QWEN4_DFLASH_TAP=mix`, SM86 Humming W8A16 FP8 `draft_lm_head`) and adds six new SM86 kernels (integrating [`lulakien/qwen4-35b-a3b-2x3090`](https://github.com/lulakien/qwen4-35b-a3b-2x3090) W8/GDN/QSA foundations alongside upstream `vllm#72079` and `vllm#70473`):

1. **Online per-channel INT8 W8A16 dense projections (`QWEN4_W8=gdn,qsa,hc,shared`):** Compresses narrow BF16 dense projections (`gdn`, `qsa`, `hc`, `shared`; optional `mtpfc` applies only to MTP drafters, not DFlash2) at load time using symmetric per-channel INT8 with BF16 activations (target `lm_head` and KV cache stay 100% BF16). Cuts weight-fetch bandwidth across 40 layers, drops verifier step time by `-0.55 ms/step`, and expands lossless BF16 KV capacity by `+59,217` tokens on 4x (`1,134,607` @ 1M) and `+99,144` tokens on 2x (`601,998` @ 512K).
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
| **Arm 1** | `+ QWEN4_W8=gdn,qsa,hc,shared + QWEN4_HCFUSE=1` | 8.11-8.27 | 643.4 | 409.3 / 439.3 | 1,135,165 | 0.9789 | Keep |
| **Arm 2 (Turbo v4)** | **`+ hc_combine_norm v2 + QWEN4_GDN86=1 + QWEN4_QSA86=1`** | **7.73-7.84** | **680.1** | **418.2 / 442.6** | **1,135,165** | 0.9852 | **WINNER (Champion)** |
| **Arm 3** | `+ QWEN4_DRAFT_BODY_W8=1` | 7.40-7.69 | 530.0 | 455.9 / 397.2 | 1,135,165 | 0.9852 | **REJECTED** (`-26.5%` code AL: `5.33 -> 3.92`, `-22.1%` code throughput) |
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

## Dec 15, 2026 Update: `QEngine v2.4.0`, `seppia v0.7.0` & `1x/2x RTX 5060 Ti 16 GB`

All 13 verified Qwen4 LocalMaxxing runs below (`9` RTX 3090 + `4` RTX 5060 Ti) ran strict `b=1`, `out=1024`, Thinking ON, odd `iterations=7` medians, `verifiedRun=True`, `APPROVED`, `0` new Xids.

| Tier / Engine / Model | Ctx / KV (Pool) | Verified `R1 / C1` (tok/s) | Prefill `R1 / C1` (tok/s) | Quality Gate vs BF16 Gold (`0.9758`) | LocalMaxxing IDs |
|---|---|---:|---:|---|---|
| **4x 3090 `QEngine v2.4.0`** `A-INT6` (`--vision 0`) | `1M` / FP8 (`3.98M`) | **521.9** / **501.4** | 2,562.5 / 4,191.7 | `0.9743 / 95.59%` INT8h; `95.82%` greedy | `cmxu3k7pi0077pl0188k419fy` / `cmxu3k9fj007apl01espavxa0` |
| **2x 3090 `QEngine v2.4.0`** `A-INT6` (`--vision 0`) | `1M` / INT4 (`1.541M`) | **507.5** / **533.9** | 5,098.8 / 5,013.5 | `0.9830 / 95.37%` INT8h (KV4) | `cmxu3k1gz0071pl01qhxqmmhc` / `cmxu3k5bo0074pl01mvlc9dvb` |
| **2x 3090 `QEngine v2.4.0`** `A-INT6` (`--vision 0`) | `262K` / FP8 (`892K`) | **488.7** / **483.3** (`C4 952.9`) | 4,220.0 / 5,017.3 | `0.9743 / 95.59%` INT8h; `95.82%` greedy | `cmxu3jvs2006vpl01nr688acj` / `cmxu3jxx6006ypl01ntv75xnr` |
| **1x 3090 `seppia v0.7.0`** `UD-IQ4_XS` (`--no-vision`) | `262K` / FP8 | `419.4`* / **433.8** | - / 4,882.9 | `0.9830` NLL (`seppia ppl`, 885t) | `cmxu3kwtw0081pl01adq2wzlf` (`C1` only) |
| **1x 3090 `seppia v0.7.0`** `UD-IQ4_XS` (`--no-vision`) | `1M` / `SEAL2` | **395.0** / **414.8** | 4,840.7 / 4,875.6 | `0.9818` NLL (`seppia ppl`, 885t) | `cmxu3l0pt0084pl01qqy9u0id` / `cmxu3l2jt0087pl01swqtd51y` |
| **1x 5060 Ti `seppia v0.7.0`** `UD-IQ4_XS` (`--no-vision`) | `262K` / FP8 | **250.4** / **216.4** | 1,056.3 / 970.3 | `0.9815` NLL (`+0.0057`), `94.58%` top-1 | `cmxu3l4ua008apl01clggss43` / `cmxu3l6ux008dpl01xr5si02j` |
| **2x 5060 Ti `capy-flash v0.17.8`** `NVFP4-A16` (resident) | `262K` / INT8 | **242.8** / **230.0** | 2,448.8 / 2,107.2 | Pub. KLD `0.0245 +/- 0.0021 / 95.3%` | `cmxp3bu1p003kmw01ljec830h` / `cmxp3buob003nmw01klunu8hq` |

*\*`1x 3090` `seppia` `262K` `R1 419.4` was not submitted because it trails `qwen4_fast v0.4.0` (`465.3 R1`). `C1 433.8` edges `qwen4_fast` (`433.3`) with `+42.6%` faster prefill (`4,882.9` vs `3,424.6`) and tighter NLL (`0.9830` vs `0.9885`). `qwen4_fast HEAD` (`d0e0fcf`) tested flat (`0.9885 / 94.80%`, `429.3 / 434.3` probe).*

- **`QEngine v2.4.0` (`b6e103c`) Notes & `qe_logits_read` Artifact:** All `10,496/10,496` routed experts stay in VRAM on `2x 3090` (`20.8 GB` INT8 n-gram table pinned in host RAM). On `2x` NVLink4 (`48-52.5 GB/s`), `QEngine` auto-selected P2P SM stores (**`5.89 ms/step`** vs `7.13 ms/step` host-staged). On `4x` (`QE_REPLICAS=0`, `TP=4` enabled by full BAR1-P2P peer access), `QEngine` lacks hierarchical NVLink4+PCIe collectives and auto-selected pinned host-memory collectives (**`9.68 ms/step`** vs `11.14 ms/step` flat P2P), explaining why `2x 1M` (`533.9 C1`) beats `4x 1M` (`501.4 C1`). On initial quality scoring under default `FLASH_HEAD4R=16`, `qe_logits_read` returned `1.0098` / `91.53%` because `QEngine/src/flash/flash_capi.cpp:8968` captures raw INT4-screen logits *before* `h4_rescore_bf16` executes; full-vocab INT8 head (`FLASH_HEAD4R=0 FLASH_HEAD_INT8=1`) gave **`0.9743` (`-0.0015`) / `95.59%`** (FP8 KV) and **`0.9830` (`+0.0072`) / `95.37%`** (INT4 KV), and an unconstrained greedy check of default `FLASH_HEAD4R=16` confirmed **`848/885` (`95.82%`)** exact top-1 vs BF16 gold.
- **`seppia v0.7.0` (`37b6875`) Disclosures:** Upstream emits `spec_rounds` and `draft_n_accepted` without `timings.draft_n`; a minimal 6-line telemetry-only counter patch (zero inference-path changes) was applied for `verifiedRun=True` and reverted afterward. Passing `--quant dense=int8` is ignored on GGUF (retains `dense=q5_k`). On `1x RTX 5060 Ti 16 GB`, `seppia` holds `177/256` experts/layer (`11.33 GiB` VRAM) in a GPU LRU cache at a **`97.8%` hit rate** (`5,300,946` hits vs `117,917` misses) using `104.7 W` avg (`41 C`), `4.25x` faster than `llama.cpp b13335` CUDA (`-ncmoe 20`, no draft, `58.9 R1`). Host RAM caveat: offload/PLE runs use 8-channel DDR4-2667 ECC (`~170.7 GB/s` theoretical); dual-channel desktop RAM will see slower cache misses.
- **`2x RTX 5060 Ti 16 GB` `capy-flash` & `vLLM` Marlin vs Cutlass:** Both 5060 Ti cards ran at stock `180 W` PL (zero OC/UV), live `P0 14,001 MHz`, `393.3/393.6 GB/s` D2D, over `PCIe Gen4 x8 PHB` + `BAR1-P2P` (`14.05 GB/s` uni/bi). `capy-flash v0.17.8` keeps 100% of routed experts resident (`Feyd89/Qwen4-35B-A3B-NVFP4-capy-flash`, split `.ninfer` + `.part-0001`), doubling prefill (`2.32x`) and cutting TTFT `2.33x` vs `1x` `seppia` at `221.3 W` (`40/43 C`); because `capy-perplexity` omits `--experts resident` on Qwen4, the official model-card W4A16 metric (`KLD 0.0245 +/- 0.0021`, `95.3%` top-1 over 12,153 positions) is disclosed. On `2x 5060 Ti` `vLLM dev840` (`TP=2/EP=2`, `incoai` DF2 `k=7`, `--language-model-only`), weight-only `MarlinExperts` (W4A16) passed at **`0.9874` NLL / `93.11%` top-1** (`0.1026` mean `|dlogprob|`, `205.5 / 203.8` probe, `4,286.6` prefill, `74.18 ms` TTFT at `64K`), whereas `CutlassExpertsFp4` (W4A4) failed at **`0.9857` / `91.19%` top-1** (`0.1358` mean `|dlogprob|`, `184.7 / 192.3` probe) and was rejected.
- **Rejected Quality-Gate Candidates (Not Submitted):** `qwen4_fast v0.4.1` `GSQ-RCO-IQ3_XXS` (`1x 5060 Ti`, `0.9695` NLL but **`91.41%` top-1**, `0.1641` mean `|dlogprob|`, dropping to `79.69%` on Spanish / `82.53%` prose / `83.87%` news), `vLLM` `CutlassExpertsFp4` W4A4 (`91.19%` top-1), and `2x 3090` `vLLM dev840` NVFP4 `block` rejection (`0.9838` / **`92.32%` top-1** due to Marlin scatter; `standard` rejection passed at `0.9816 / 93.45%` at `294.5 / 306.6`).

---

## Dec 12-13 Engineering Breakthroughs (SM120 Basalt & SM86 P0 / BAR1-P2P)

### 1. SM120 (`1x RTX 5090`): `basalt-opt`, `basalt-ddtree-s2`, `1M` QSA Fix & Community Variants

1. **Bit-Exact `sm_120a` Patch + `dari-ai` DFlash2 (`Basalt v0.7.3+sm120-opt`):** Porting the 5-file patch from `CallitaCrushes/blackwell-builder-lab` (`--exp batch_vhead_screen=1,i8p_center_seed=1,i8p_vtarget=8192,pf_own_buf=2,fp4_head_evict=1`) onto `Basalt v0.7.3` (CUDA 13.2, `sm_120a`) verified `3/3` character-exact greedy parity and **`0.00e+00`** NLL diff vs stock Basalt (`0.9828` NLL / `+0.0069` vs 6x BF16 gold, `93.67%` top-1, Vision PASS). Swapping in `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` (zero target weight change) reached Verified **`936.6 R1`** (`cmxkzlpmi007jpe018ash1z0v`, `75.98 ms` TTFT, `36 C / 480.4 W / 23.2 GiB`), **`1,736.8 C4`**, and **`2,559.2 R8`** (`2,206.8 C8` with `RadixArk`).
2. **Sharp-Q (`df2_draw_temp=0.25`) & Two-Stage SpecInfer (`basalt-ddtree-s2`):** Tightening the draft draw distribution (`df2_draw_temp=0.25`) pushed `1x 5090` Qwen4 to Verified **`840.8 C1`** (`cmxlh45gy000toq01yk5a8t3n`). Implementing all 5 `qwen4exp/` tree-verification subsystems on Basalt (replay-on-branch Tree-GDN inside `mid_chain.cu`, Tree-PLE ancestor gather, Tree-QSA indexer/KV compaction, 16-warp parallel `candidate_tree` with marginal-ROI pruning, and exact lossless Two-Stage SpecInfer Multi-Child Leviathan rejection sampling) added only `~40 us/window` (`< 1%`) with `6/6` bit-exact parity (`0.00e+00` NLL diff) and hit Verified **`833.9 C1`** (`cmxlh43iu000moq01oi36sk0v`, `+73.1 tok/s` over linear `dari-ai` `760.8`) and **`918.0 R1`** (`cmxlh44ia000poq01m8ybts4q`).
3. **Fixing Basalt's `1M` QSA Decode Collapse (`123.4` -> `416.9 tok/s`, `3.38x`):** Profiling showed QSA sparse attention was not the bottleneck; two defaults caused the slowdown: `--answer-room auto` interrupted generation at token 176 to re-serialize `131K..1M` token IDs over stdin CSV (`+146 to +928 ms`), and `--max-running 16` held an idle `524K` KV slot (`3.7 GiB`) until the `1M` prompt forced a `2,414 ms` synchronous VRAM-to-RAM eviction stall. Passing **`--answer-room 0 --max-running 1`** eliminated both stalls (`16K..1,008K`: `720.4 / 556.7 / 577.4 / 585.7 / 548.8 / 416.9 tok/s`, `534.6 ms` 1M TTFT, `+12.8%` over vLLM Marlin `369.6`), passing **3/3 NIAH recall** at `185K`, `739K`, and `979,691` tokens (`26,500.5 tok/s` cold prefill, `541.9 tok/s` decode).
4. **Community Variants & Engine Evaluation:** `nokeepai/Qwen4-35B-A3B-Unbound-Basalt` (`0.9500` NLL, `430.8 tok/s` @ `1M`, `981K` NIAH PASS) cut thinking tokens by **`-40%` to `-49%`** (`1.40x-1.76x` wall-clock speedup, 4/4 correctness) and gained `+39.2 R1` (`832.7 -> 871.9`) / `+19.9 C1` (`822.6 -> 842.5`) with `basalt-ddtree-s2`. `Lesilva/quasar v0.22.0` required `--mem-fraction-static 0.85` to avoid multimodal warmup OOM on 32 GB (capping KV at `477K`), hitting `583.1 R1 / 686.7 C1 / 1,326.0 C4 / 2,075.0 C8` with `dari-ai` (`R8` stalled at `374.6`) and trailing `basalt-opt` across every metric.

### 2. SM86 (`2x / 4x / 6x RTX 3090`): P0 State, `32 GiB` ReBAR, BAR1-P2P & NLL Bisection

1. **`TP4_HIERAR` vs Native BAR1-P2P `CustomAllReduce`:** With `32 GiB` OEM ReBAR VBIOSes and patched `595.112.07-p2p` open kernel modules (`72/72` P2P OK, NVLink4 `96.8 GB/s` bi + cross-RC BAR1-P2P `39.6-46.6 GB/s` bi), custom hierarchical `TP4_HIERAR` (`tp:0`) paired with `NCCL_P2P_LEVEL=SYS` (`ep:0` MoE all-to-all & prefill) still beats forced native BAR1-P2P `CustomAllReduce` by **`+17.5%` to `+23.1%` R1** on 4x Qwen4 (`382.7` vs `294.3` on NVFP4; `366.1` vs `302.0` on Official FP8) and `+3.2%` to `+13.6%` C4 because intra-pair NVLink4 halves cross-root-complex PCIe traffic.
2. **Root Cause of Qwen4 FP8/NVFP4 Restart NLL Scatter:** Controlled 3x-vs-3x restart testing disproved `HyperQwen PR #504` (`gdn-null-state-scatter`, identical `0.980-0.986` scatter with or without the patch). Bisection showed unquantized BF16 (`TritonExperts`) is **`100.00%` bitwise identical** across restarts (`0.00000` max per-token diff), whereas FP8 and NVFP4 (`MarlinExperts`, even with `EP` disabled) exhibit small restart variance (`+0.002` to `+0.008` NLL) caused by nondeterministic atomic token sorting in CUDA `ops.moe_align_block_size` + Marlin split-K reduction order cascading through 40 hybrid GDN/QSA layers.
3. **Certified 2026-12-13 30-Min Simultaneous P0 Thermal Soak:** Enabling `CudaNoStablePerfLimit` (`"0x166c5e": 0`) raises RTX 3090 base GDDR6X from `9,501 MHz` (P2) to `9,751 MHz` (P0), meaning legacy P2 `MEM=+2200` became `10,851 MHz` and tripped GSP (`Xid 119/120`). Dialing P0 to **`balanced --mem 1700 --worker-cap 1830`** (`10,601 MHz` live P0 inside Docker + `1,830 MHz` Worker clamp) passed a full 30-minute simultaneous 6-GPU production soak (`1,801.2 s`, `1,653.4 W` avg, **`64 C` peak Core / `84 C` peak BAR0 GDDR6X junction**, `0` Xids, `0` thermal throttle, `658/0` Main + `545/0` Worker requests completed).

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

- `QWEN4_DRAFT_BODY_W8=1` (Wave 2 Arm 3): Drops Qwen4 DFlash2 code acceptance length by `-26.5%` (`5.33 -> 3.92`) and code throughput by `-22.1%` (`680.1 -> 530.0 tok/s`). Keep Qwen4 DFlash2 draft body BF16 and quantize only the draft `lm_head` to W8A16 FP8 (`VLLM_DFLASH_LM_HEAD_QUANT=fp8`).
- `QWEN4_DRAFT_VOCAB=auto` (Wave 2 Arm 4): Lowers reasoning acceptance length (`2.874` vs full FP8 Humming head). Leave unset.
- `vllm#71326` `--adaptive-verification` (Wave 2 Arm 5): Adds `+1.06 ms/step` overhead on `c=1` code decode (`680.1 -> 618.3 tok/s`) and trims KV pool (`-8.9K` tokens).
- `vllm#72110` FP8 HyperConnection weights: Requires `>= SM89` native FP8 Tensor Cores; SM86 INT8 `QWEN4_W8` + `QWEN4_HCFUSE=1` is both supported and higher precision.
- `--kv-cache-dtype nvfp4` on older vLLM images (`< dev840`): previously SM89+ only (`NotImplementedError` on SM86), now **solved in upstream `vllm#73459`** (merged Dec 11, 2026). On `vLLM 0.35.0rc1.dev840+` paired with `#72096` (draft KV guard), `--kv-cache-dtype nvfp4` provides **`2.04M` KV tokens (`1.95x` 1M + Vision)** on `2x RTX 3090` NVFP4, **`2.72M` KV tokens (`2.59x` 1M + Vision)** on `4x` Official FP8 (`343.1 R1 / 347.2 C1`, `0.9801` NLL), and **`747.6K` KV tokens (`512K` + Vision)** on `4x` Unquantized BF16 (`297.4 R1 / 299.1 C1`, `0.9810` NLL / `95.48%` top-1).
- `VLLM_DFLASH_FC_QUANT=nvfp4` and `VLLM_DFLASH_LAYERS_QUANT=nvfp4`: degrade DFlash2 acceptance by ~20%.
- `4x BF16 HiSparse 1M`: runs short/medium context (`278.5/260.6 tok/s`, `NLL 0.9873`) but OOMs on 1M prefill (`gather_resident_rows` 922 MiB spike). Use `4x BF16 Turbo v4` at `64K` (`73,777` BF16 KV) for max speed or `vllm#73459` NVFP4 KV for OOM-free `512K` (`647,389` KV) + Vision.
- `RadixArk/Qwen4-35B-A3B-NVFP4` in vLLM on `1x RTX 3090`: `22.93 GiB` text-only weights OOM by `768 MiB` during Marlin scale repack; use `qwengine` (`22.45 GiB`, `256K`, `308.2 R1 / 318.1 C1`) for native NVFP4 on 1x 3090, `qwen4_fast v0.4.0` (`465.3 R1 / 433.3 C1`) for peak GGUF solo speed, or `Strata` (`298.2 / 296.5`) for CPU Vision + `100%` CRUD-Bench.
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
