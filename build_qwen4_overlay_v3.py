#!/usr/bin/env python3
"""Standalone, fail-fast, env-var-gated SM86 Turbo v3 overlay builder for Qwen4-35B-A3B on vLLM.

Targets: vllm/vllm-openai:qwen4 (vLLM 0.1.dev26393+gf247de72b / Python 3.14).
All target weights and target logits stay 100% untouched. Every optimization is gated
behind an explicit environment variable for clean leave-one-in ablation.

Included layers:
  Core & Speculative Decoding:
    1. patches/qwen4_dflash2_taps.diff (--fuzz=0): DFlash2 whitelist + Qwen4ExpModel aux hidden taps
    2. Optional vllm-nvlink-pair-comm (--nvlink-repo): TP4 hierarchical NVLink4+PCIe & PP-safe TP2 NVLink4 IPC
    3. Qwen4ExpForCausalLM.compute_logits_local(): enables --enable-batch-sharded-sampling
    4. VLLM_DFLASH_LM_HEAD_QUANT=nvfp4|fp8 (E044): drafter-only online quantized lm_head (target stays BF16)
    5. VLLM_FUSED_TOPK_AG=1: single fused AllGather + torch.topk for DFlash2 candidate top-k
    6. VLLM_TRITON_SWA_3D=1 (E042): 3D split-KV Triton SWA for q_len <= 16
    7. VLLM_FAST_TEXT_EMBEDS=1 (E046): skip multimodal mask work on pure-text decode
    8. VLLM_GREEDY_LOCAL_ARGMAX=1 + VLLM_MEOW_TP_SAMPLE_BCAST=1 + VLLM_MEOW_STEP_TIMING=<dir>
    9. VLLM_SM86_HC_FUSED=1 (CuTe-DSL hc_up_gate_mix_small_m + Triton hc_up_gate_mix on SM86)

  SM86 Turbo v3 Kernels (empirically profiled on RTX 3090):
   10. VLLM_SM86_SKINNY_GEMM=1:
       Unlocks CuTe-DSL ShapeDynamicSkinnyGemm on SM86 (replaces SM90-only
       `cute.arch.elect_one()` with `if (tidx & 31) == 0:`) and registers tuned
       RTX 3090 plans in Qwen4Exp low_latency_gemm.py for TP=1/2/4 BF16 projections.
   11. VLLM_SM86_HC_DOWN_FUSED=1:
       Fused Qwen4 HyperConnection down+inject+SiLU across all 80 calls/step:
       - 1 <= M <= 4: PDL-free CuTe-DSL HcDownSiluFmaSM86
       - 5 <= M <= 32: Triton split-K Tensor-Core fused hc_down_silu
       Registered as torch.ops.vllm.sm86_hc_down_silu for full CUDA-graph safety.
   12. VLLM_SM86_FUSED_SHARED_GATE=1:
       Single-kernel Triton fusion for Qwen3MoeMLP shared_expert_gate + sigmoid + mul.
   13. VLLM_QWEN4_PLE_THP=1:
       Wires _allocate_huge_page_storage (mmap + MADV_HUGEPAGE + cudaHostRegister) into
       Qwen4ExpPLEPinnedHostEmbedding (~11x faster boot allocation + 2 MB TLB backing).
   14. SM86 Humming W8A16 FP8 draft_lm_head (VLLM_DFLASH_LM_HEAD_QUANT=fp8):
       Fixes upstream online/lm_head.py (forces weight-only activation_quant_key=None on < SM89)
       and online/fp8.py (sets layer.processed_weight_dims = (0, 1) for HummingFP8ScaledMMLinearKernel),
       eliminating 4-bit draft head acceptance drag at matching step latency.

Usage:
  # Extract directly from the Docker image and build overlay:
  python3 build_qwen4_overlay_v3.py \
      --from-image vllm/vllm-openai:qwen4 \
      --out /path/to/qwen4-opt-v3 \
      --nvlink-repo /path/to/vllm-nvlink-pair-comm

  # Or build from an already-extracted stock vllm/ package directory:
  python3 build_qwen4_overlay_v3.py \
      --src /path/to/stock/vllm \
      --out /path/to/qwen4-opt-v3 \
      --nvlink-repo /path/to/vllm-nvlink-pair-comm
"""
from __future__ import annotations

import argparse
import os
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DFLASH_DIFF = HERE / "patches" / "qwen4_dflash2_taps.diff"
HELPERS_DIR = HERE / "helpers"
DEFAULT_IMAGE = "vllm/vllm-openai:qwen4"
DEFAULT_SITE_DIR = "/usr/local/lib/python3.14/dist-packages/vllm"


def must_replace(path: Path, old: str, new: str, label: str) -> None:
    txt = path.read_text(encoding="utf-8")
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(
            f"[FAIL-FAST] {label}: expected 1 match in {path}, found {cnt}\n"
            f"Anchor preview:\n{old[:300]}"
        )
    path.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print(f"  [OK] {label}", flush=True)


def extract_vllm_from_image(image: str, site_dir: str, out: Path) -> None:
    print(f"[extract] Copying {image}:{site_dir} -> {out}...", flush=True)
    cid = subprocess.check_output(["docker", "create", image], text=True).strip()
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["docker", "cp", f"{cid}:{site_dir}", str(out)])
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)


SM86_HC_DOWN_FMA_MODULE = r"""# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
from cuda.bindings.driver import CUstream
from cutlass.cutlass_dsl import const_expr

from ._hc_down_silu_fma import HcDownSiluFma, _sigmoid_f32


class HcDownSiluFmaSM86(HcDownSiluFma):
    @cute.jit
    def __call__(
        self,
        gA: cute.Tensor,
        gB: cute.Tensor,
        gC: cute.Tensor,
        M: cutlass.Constexpr,
        K_dim: cutlass.Constexpr,
        N_dim: cutlass.Int32,
        stream: CUstream,
    ):
        self.kernel(
            gA,
            gB,
            gC,
            M,
            self.main_vec_width,
            self.tail_vec_width,
            self.threadblock_size,
            self.num_warps,
            self.k_main_elems,
            self.k_tail_elems,
            self.k_done_all,
            self.ks_full,
            self.ks_part,
            self.k_scalar_full,
            self.k_part_offset,
            self.main_tiles,
            self.tail_tiles,
            self.rank,
            self.hc,
        ).launch(
            grid=[N_dim, 1, 1],
            block=[self.threadblock_size, 1, 1],
            smem=M * 4 * self.num_warps,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        gA: cute.Tensor,
        gB: cute.Tensor,
        gC: cute.Tensor,
        M: cutlass.Constexpr,
        main_vec_width: cutlass.Constexpr,
        tail_vec_width: cutlass.Constexpr,
        threadblock_size: cutlass.Constexpr,
        num_warps: cutlass.Constexpr,
        k_main_elems: cutlass.Constexpr,
        k_tail_elems: cutlass.Constexpr,
        k_done_all: cutlass.Constexpr,
        ks_full: cutlass.Constexpr,
        ks_part: cutlass.Constexpr,
        k_scalar_full: cutlass.Constexpr,
        k_part_offset: cutlass.Constexpr,
        main_tiles: cutlass.Constexpr,
        tail_tiles: cutlass.Constexpr,
        rank: cutlass.Constexpr,
        hc: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        n_idx, _, _ = cute.arch.block_idx()
        wid = cute.arch.warp_idx()

        acc = cute.make_rmem_tensor((M,), cutlass.Float32)
        acc.fill(0.0)

        if const_expr(k_main_elems > 0):
            gA_main = self._make_k_slice(gA, 0, k_main_elems)
            gB_main = self._make_k_slice(gB, 0, k_main_elems)
            gA_vec = cute.logical_divide(gA_main, (None, main_vec_width))
            gB_vec = cute.logical_divide(gB_main, (None, main_vec_width))
            tA, tB = self._make_thread_vector_slice(
                gA_vec, gB_vec, tidx, n_idx, threadblock_size
            )
            self._vector_fma(acc, tA, tB, M, main_tiles, 16)

        if const_expr(k_tail_elems > 0):
            gA_tail = self._make_k_slice(gA, k_main_elems, k_tail_elems)
            gB_tail = self._make_k_slice(gB, k_main_elems, k_tail_elems)
            gA_vec = cute.logical_divide(gA_tail, (None, tail_vec_width))
            gB_vec = cute.logical_divide(gB_tail, (None, tail_vec_width))
            tA, tB = self._make_thread_vector_slice(
                gA_vec, gB_vec, tidx, n_idx, threadblock_size
            )
            self._vector_fma(acc, tA, tB, M, tail_tiles, 8)

        lane = tidx & 31
        smem = cutlass.utils.SmemAllocator()
        s_red = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((M, num_warps)), 4
        )

        for m in cutlass.range_constexpr(M):
            v = cute.arch.warp_reduction(acc[m], lambda a, b: a + b)
            if lane == 0:
                s_red[m, wid] = v
        cute.arch.barrier()

        if wid == 0 and lane < num_warps:
            for m in cutlass.range_constexpr(M):
                val = s_red[m, lane]
                total = cute.arch.warp_reduction(val, lambda a, b: a + b)
                if lane == 0:
                    x_bf16 = total.to(cutlass.BFloat16)
                    if n_idx < rank:
                        z = x_bf16.to(cutlass.Float32) * (1.0 / hc)
                        gC[m, n_idx] = (z * _sigmoid_f32(z)).to(cutlass.BFloat16)
                    else:
                        gC[m, n_idx] = x_bf16
"""

SM86_HC_DOWN_MODULE = r'''# SPDX-License-Identifier: Apache-2.0
"""SM86 (Ampere RTX 3090) fused Qwen4Exp HyperConnection down+inject+SiLU ops.

- 1 <= M <= 4: PDL-free CuTe-DSL HcDownSiluFmaSM86 (saves ~0.39ms M=1, ~0.21ms M=2).
- 5 <= M <= 32: Triton split-K Tensor-Core fused hc_down_silu (saves ~0.11-0.59ms).
"""
from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache, partial
from typing import Any

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

SM86_HC_DOWN_MAX_M = 32


@triton.jit
def _hc_down_splitk_part_kernel(
    A_ptr,
    B_ptr,
    P_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_ps,
    stride_pm,
    stride_pn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_per_split = tl.cdiv(K, SPLIT_K)
    k_start = pid_s * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(k_start, k_end, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < k_end)
        b_mask = (offs_n[:, None] < N) & (offs_k[None, :] < k_end)
        a = tl.load(
            A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=a_mask,
            other=0.0,
        )
        b = tl.load(
            B_ptr + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk,
            mask=b_mask,
            other=0.0,
        )
        acc = tl.dot(a, tl.trans(b), acc)

    p_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(
        P_ptr
        + pid_s * stride_ps
        + offs_m[:, None] * stride_pm
        + offs_n[None, :] * stride_pn,
        acc,
        mask=p_mask,
    )


@triton.jit
def _hc_down_splitk_reduce_kernel(
    P_ptr,
    C_ptr,
    M,
    N,
    RANK: tl.constexpr,
    HC: tl.constexpr,
    stride_ps,
    stride_pm,
    stride_pn,
    stride_cm,
    stride_cn,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(
            P_ptr + s * stride_ps + pid_m * stride_pm + offs_n * stride_pn,
            mask=mask,
            other=0.0,
        )
    x_bf16 = acc.to(tl.bfloat16)
    z = x_bf16.to(tl.float32) * (1.0 / HC)
    silu_z = (z * tl.sigmoid(z)).to(tl.bfloat16)
    out = tl.where(offs_n < RANK, silu_z, x_bf16)
    tl.store(C_ptr + pid_m * stride_cm + offs_n * stride_cn, out, mask=mask)


def _make_fma_sm86_cls():
    from .cute_dsl._hc_down_silu_fma_sm86 import HcDownSiluFmaSM86

    return HcDownSiluFmaSM86


class _SM86HcDownFmaRunner:
    def __init__(self, rank: int, hc: int, k: int) -> None:
        self.rank = rank
        self.hc = hc
        self.k = k
        self._compiled: dict[tuple[int, int], Any] = {}
        self._cls = None
        self._warmup_m: set[int] = set()
        self._warmup_registered = False

    def _tb_for_m(self, m: int) -> int:
        if m == 1:
            return 256
        if m == 2:
            return 64
        return 128

    def compile(self, m: int) -> Any:
        tb = self._tb_for_m(m)
        key = (m, tb)
        if key in self._compiled:
            return self._compiled[key]
        import cutlass.cute as cute
        from cutlass import BFloat16
        from quack.compile_utils import make_fake_tensor

        if self._cls is None:
            self._cls = _make_fma_sm86_cls()
        N = cute.sym_int()
        gemm = self._cls(k=self.k, threadblock_size=tb, rank=self.rank, hc=self.hc)
        h_fake = make_fake_tensor(BFloat16, (m, self.k), divisibility=8)
        w_fake = make_fake_tensor(BFloat16, (N, self.k), divisibility=8)
        o_fake = make_fake_tensor(BFloat16, (m, N), divisibility=1)
        fn = cute.compile(
            gemm,
            h_fake,
            w_fake,
            o_fake,
            m,
            self.k,
            1,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --ptxas-options -maxrregcount=64",
        )
        self._compiled[key] = fn
        return fn

    def request_warmup(self, m_values: Iterable[int]) -> None:
        m_set = {int(m) for m in m_values if 1 <= int(m) <= 4}
        if not m_set:
            return
        self._warmup_m.update(m_set)
        if self._warmup_registered:
            return
        from vllm.model_executor.warmup.cutedsl_warmup import (
            register_cutedsl_warmup_provider,
        )

        register_cutedsl_warmup_provider(self)
        self._warmup_registered = True

    def get_cutedsl_warmup_compile_units(self):
        from vllm.model_executor.warmup.cutedsl_warmup import CuTeDSLCompileUnit

        return tuple(
            CuTeDSLCompileUnit(
                name="Qwen4Exp SM86 HC down+SiLU FMA",
                key=("qwen4-exp-sm86-hc-down-fma", self.rank, self.hc, self.k, m),
                compile=partial(self.compile, m),
            )
            for m in sorted(self._warmup_m)
        )


@lru_cache
def _get_fma_runner(rank: int, hc: int, k: int) -> _SM86HcDownFmaRunner:
    return _SM86HcDownFmaRunner(rank, hc, k)


def request_sm86_hc_down_warmup(
    m_values: Iterable[int], rank: int, hc: int, k: int
) -> None:
    if k % 8 != 0:
        return
    _get_fma_runner(rank, hc, k).request_warmup(m_values)


def _sm86_hc_down_silu_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    rank: int,
    hc: int,
) -> torch.Tensor:
    M, K = x.shape
    N_comp = rank + hc
    w_comp = weight[:N_comp]
    N_full = weight.shape[0]
    out = torch.empty((M, N_full), dtype=torch.bfloat16, device=x.device)
    out_comp = out[:, :N_comp]
    if M <= 4:
        fn = _get_fma_runner(rank, hc, K).compile(M)
        fn(x, w_comp, out_comp, N_comp)
        return out

    bm = 16 if M <= 16 else 32
    bn = 32
    bk = 64 if M >= 28 else 128
    sk = 16
    ns = 2 if (10 <= M <= 20) else 3
    part = torch.empty((sk, M, N_comp), dtype=torch.float32, device=x.device)
    _hc_down_splitk_part_kernel[(triton.cdiv(N_comp, bn), sk)](
        x,
        w_comp,
        part,
        M,
        N_comp,
        K,
        x.stride(0),
        x.stride(1),
        w_comp.stride(0),
        w_comp.stride(1),
        part.stride(0),
        part.stride(1),
        part.stride(2),
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        SPLIT_K=sk,
        num_warps=4,
        num_stages=ns,
    )
    _hc_down_splitk_reduce_kernel[(M, triton.cdiv(N_comp, 128))](
        part,
        out,
        M,
        N_comp,
        rank,
        hc,
        part.stride(0),
        part.stride(1),
        part.stride(2),
        out.stride(0),
        out.stride(1),
        SPLIT_K=sk,
        BLOCK_N=128,
        num_warps=4,
    )
    return out


def _sm86_hc_down_silu_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    rank: int,
    hc: int,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)


direct_register_custom_op(
    op_name="sm86_hc_down_silu",
    op_func=_sm86_hc_down_silu_impl,
    fake_impl=_sm86_hc_down_silu_fake,
)


def sm86_hc_down_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    rank: int,
    hc: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.ops.vllm.sm86_hc_down_silu(x, weight, rank, hc)
    return out[:, :rank], out[:, rank : rank + hc]
'''


def apply_nvlink_comm(out: Path, nvlink_repo: Path, touched: list[Path]) -> None:
    patcher = nvlink_repo / "patch_vllm_comm.py"
    if not patcher.is_file():
        raise FileNotFoundError(f"Could not find {patcher}")
    r = subprocess.run(
        [sys.executable, str(patcher), "--vllm-dir", str(out)],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"vllm-nvlink-pair-comm failed:\n{r.stdout}\n{r.stderr}")

    # Guarantee PP-safe tp2_nvlink.py even if an older vllm-nvlink-pair-comm checkout is supplied
    p_tp2 = out / "distributed/device_communicators/tp2_nvlink.py"
    txt = p_tp2.read_text(encoding="utf-8").replace("\r\n", "\n")
    p_tp2.write_text(txt, encoding="utf-8")
    if "stage_tag =" not in txt:
        must_replace(
            p_tp2,
            """def _ext(clear_lock: bool = False):
    global _MOD
    if _MOD is None:
        maj, min_ = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{min_}"
        bdir = os.environ.get("TP2NVL_BUILD_DIR", "/root/.cache/tp2_nvlink_v1_build")
        os.makedirs(bdir, exist_ok=True)""",
            """def _ext(clear_lock: bool = False, tag: str = ""):
    global _MOD
    if _MOD is None:
        maj, min_ = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{min_}"
        bdir = os.environ.get("TP2NVL_BUILD_DIR", "/root/.cache/tp2_nvlink_v1_build")
        if tag:
            bdir = f"{bdir}_{tag}"
        os.makedirs(bdir, exist_ok=True)""",
            "tp2_nvlink.py per-group build dir",
        )
        must_replace(
            p_tp2,
            """        if rank == 0:
            ext = _ext(clear_lock=True)
        dist.barrier(group=group)
        if rank != 0:
            ext = _ext(clear_lock=False)
        dist.barrier(group=group)

        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        self.has_p2p = bool(torch.cuda.can_device_access_peer(dev_idx, self.peer))
        if self.has_p2p:
            ext.enable_p2p(dev_idx, self.peer)""",
            """        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        devs = [None, None]
        dist.all_gather_object(devs, dev_idx, group=group)
        peer_dev_idx = devs[self.peer]
        stage_tag = f"g{min(devs)}_{max(devs)}"

        if rank == 0:
            ext = _ext(clear_lock=True, tag=stage_tag)
        dist.barrier(group=group)
        if rank != 0:
            ext = _ext(clear_lock=False, tag=stage_tag)
        dist.barrier(group=group)

        self.has_p2p = bool(torch.cuda.can_device_access_peer(dev_idx, peer_dev_idx))
        if self.has_p2p:
            ext.enable_p2p(dev_idx, peer_dev_idx)""",
            "tp2_nvlink.py PP-safe peer_dev_idx + build lock",
        )
    touched += [
        out / "distributed/device_communicators/cuda_communicator.py",
        p_tp2,
    ]
    print("  [OK] vllm-nvlink-pair-comm (PP-safe TP2/TP4/PCIe collectives)", flush=True)


def build_overlay(
    out: Path,
    src: Path | None = None,
    from_image: str | None = None,
    site_dir: str = DEFAULT_SITE_DIR,
    nvlink_repo: Path | None = None,
) -> None:
    if out.exists():
        shutil.rmtree(out)

    if src is not None:
        print(f"[base] Copying stock vLLM tree {src} -> {out}...", flush=True)
        shutil.copytree(src, out)
    elif from_image is not None:
        extract_vllm_from_image(from_image, site_dir, out)
    else:
        raise ValueError("Provide either --src /path/to/stock/vllm or --from-image <docker-image>")

    touched: list[Path] = []

    # 1. DFlash2 taps diff (--fuzz=0)
    print("[1/14] Applying patches/qwen4_dflash2_taps.diff...", flush=True)
    r = subprocess.run(
        ["patch", "-p2", "--fuzz=0", "-i", str(DFLASH_DIFF)],
        cwd=str(out),
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"DFlash2 patch failed:\n{r.stdout}\n{r.stderr}")
    touched += [
        out / "model_executor/models/config.py",
        out / "models/qwen4_exp/nvidia/model.py",
    ]
    print("  [OK] qwen4_dflash2_taps.diff (--fuzz=0)", flush=True)

    # 2. Optional vllm-nvlink-pair-comm
    if nvlink_repo is not None:
        print("[2/14] Installing vllm-nvlink-pair-comm...", flush=True)
        apply_nvlink_comm(out, nvlink_repo, touched)
    else:
        print("[2/14] Skipping vllm-nvlink-pair-comm (--nvlink-repo not supplied)", flush=True)

    # 3. Qwen4ExpForCausalLM.compute_logits_local
    print("[3/14] Adding compute_logits_local() to Qwen4ExpForCausalLM...", flush=True)
    p = out / "models/qwen4_exp/nvidia/model.py"
    must_replace(
        p,
        "    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:\n"
        "        return self.logits_processor(self.lm_head, hidden_states)",
        "    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:\n"
        "        return self.logits_processor(self.lm_head, hidden_states)\n\n"
        "    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:\n"
        "        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)",
        "Qwen4ExpForCausalLM.compute_logits_local",
    )

    # 4. E044: DFlash/DFlash2 drafter-only online quant
    print("[4/14] Patching E044 (DFlash/DFlash2 drafter-only online quant)...", flush=True)
    p = out / "v1/worker/gpu/spec_decode/dflash/config.py"
    must_replace(
        p,
        "from vllm.v1.worker.gpu.spec_decode.eagle.config import wrap_eagle_hf_config",
        "from vllm.v1.worker.gpu.spec_decode.eagle.config import (\n"
        "    check_draft_lm_head_quantization,\n"
        "    wrap_eagle_hf_config,\n"
        ")",
        "E044 dflash/config.py import",
    )
    must_replace(
        p,
        "    projects_context_kv = True",
        "    projects_context_kv = True\n"
        "    supported_options = frozenset({\"draft_lm_head_quantization\"})\n\n"
        "    @classmethod\n"
        "    def validate_config(cls, spec: \"SpeculativeConfig\") -> None:\n"
        "        super().validate_config(spec)\n"
        "        check_draft_lm_head_quantization(spec)",
        "E044 dflash/config.py supported_options",
    )
    touched.append(p)

    p = out / "v1/worker/gpu/spec_decode/dflash/utils.py"
    must_replace(
        p,
        "import torch.nn as nn\n\nfrom vllm.config import VllmConfig, replace",
        "import os\n\nimport torch.nn as nn\n\nfrom vllm.config import VllmConfig, replace",
        "E044 dflash/utils.py import os",
    )
    must_replace(
        p,
        "    get_target_lm_head,\n    maybe_share_target_embed,\n)",
        "    get_target_lm_head,\n    maybe_share_target_embed,\n    share_target_lm_head,\n)",
        "E044 dflash/utils.py import share_target_lm_head",
    )
    must_replace(
        p,
        """    target_lm_head = get_target_lm_head(target_model, target_language_model)
    draft_lm_head = getattr(dflash_model, "lm_head", None)
    if (
        target_lm_head is not None
        and not getattr(dflash_model.config, "has_own_lm_head", False)
        and _should_share(
            dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head
        )
    ):
        if draft_lm_head is not None:
            del dflash_model.lm_head
        dflash_model.lm_head = target_lm_head""",
        """    target_lm_head = get_target_lm_head(target_model, target_language_model)
    lm_head_quant = (
        speculative_config.draft_lm_head_quantization
        or os.environ.get("VLLM_DFLASH_LM_HEAD_QUANT")
        or None
    )
    share_target_lm_head(
        dflash_model,
        target_lm_head,
        lm_head_quant,
        can_share=not getattr(dflash_model.config, "has_own_lm_head", False),
    )
    if lm_head_quant is not None:
        for _lp_attr in ("candidate_logits_processor", "logits_processor"):
            _lp = getattr(dflash_model, _lp_attr, None)
            if _lp is not None and getattr(_lp, "head_dtype", None) is not None:
                _lp.head_dtype = None

    _fc_quant = os.environ.get("VLLM_DFLASH_FC_QUANT", "").strip().lower()
    _layers_quant = os.environ.get("VLLM_DFLASH_LAYERS_QUANT", "").strip().lower()
    if _fc_quant == "nvfp4" or _layers_quant == "nvfp4":
        import torch as _torch
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod as _ULM
        from vllm.model_executor.layers.quantization.online.nvfp4 import (
            Nvfp4WeightOnlyOnlineLinearMethod as _Nvfp4Online,
        )
        from vllm.model_executor.kernels.linear import (
            init_nvfp4_linear_kernel as _init_nvfp4_k,
        )
        from vllm.utils.torch_utils import set_default_torch_dtype as _set_dt

        def _q_nvfp4_inplace(_mod):
            if (
                _mod is None
                or not isinstance(getattr(_mod, "quant_method", None), _ULM)
                or getattr(_mod, "weight", None) is None
                or _mod.weight.dtype not in (_torch.float16, _torch.bfloat16)
            ):
                return False
            _out_p, _in_p = _mod.weight.shape
            if _in_p % 16 != 0:
                return False
            _dt = _mod.weight.dtype
            with _set_dt(_dt):
                _qm = _Nvfp4Online()
                _qm.kernel = _init_nvfp4_k(use_a16=True, act_dtype=_dt)
            _mod.quant_method = _qm
            _mod.params_dtype = _dt
            _mod.output_size_per_partition = _out_p
            _mod.input_size_per_partition = _in_p
            _qm.process_weights_after_loading(_mod)
            return True

        _qcnt = 0
        if _fc_quant == "nvfp4" or _layers_quant == "nvfp4":
            if _q_nvfp4_inplace(getattr(draft_inner, "fc", None)):
                _qcnt += 1
        if _layers_quant == "nvfp4":
            if _q_nvfp4_inplace(getattr(draft_inner, "_context_kv_proj", None)):
                _qcnt += 1
            for _lyr in getattr(draft_inner, "layers", []):
                for _sub in _lyr.modules():
                    if _q_nvfp4_inplace(_sub):
                        _qcnt += 1
        if _qcnt:
            from vllm.logger import init_logger as _init_lg
            _init_lg(__name__).info(
                "Online NVFP4 quantized %d DFlash2 drafter linear modules (fc=%s, layers=%s).",
                _qcnt, _fc_quant or "off", _layers_quant or "off",
            )""",
        "E044 dflash/utils.py share_target_lm_head + drafter nvfp4",
    )
    touched.append(p)

    # 5. VLLM_FUSED_TOPK_AG=1 in logits_processor.py
    print("[5/14] Patching VLLM_FUSED_TOPK_AG in logits_processor.py...", flush=True)
    p = out / "model_executor/layers/logits_processor.py"
    must_replace(
        p,
        "from functools import cache\n",
        "import os as _os_lp\nfrom functools import cache\n\n"
        "_FUSED_TOPK_AG = _os_lp.environ.get(\"VLLM_FUSED_TOPK_AG\", \"0\") == \"1\"\n",
        "VLLM_FUSED_TOPK_AG import",
    )
    must_replace(
        p,
        """        if lm_head.tp_size > 1:
            values = tensor_model_parallel_all_gather(values, dim=-1)
            ids = tensor_model_parallel_all_gather(ids, dim=-1)
            values, selected = _topk(values, k)
            ids = ids.gather(-1, selected)""",
        """        if lm_head.tp_size > 1:
            if _FUSED_TOPK_AG:
                _pair = torch.stack([values.float(), ids.float()], dim=-1)
                _g = tensor_model_parallel_all_gather(_pair.flatten(-2), dim=-1)
                _g = _g.view(values.shape[0], lm_head.tp_size * k, 2)
                values, selected = torch.topk(_g[:, :, 0], k, dim=-1, sorted=True)
                ids = _g[:, :, 1].gather(-1, selected).to(torch.int64)
            else:
                values = tensor_model_parallel_all_gather(values, dim=-1)
                ids = tensor_model_parallel_all_gather(ids, dim=-1)
                values, selected = _topk(values, k)
                ids = ids.gather(-1, selected)""",
        "VLLM_FUSED_TOPK_AG get_top_k_tokens",
    )
    touched.append(p)

    # 6. E042 (VLLM_TRITON_SWA_3D=1)
    print("[6/14] Patching E042 (VLLM_TRITON_SWA_3D)...", flush=True)
    p = out / "v1/attention/ops/triton_attention_helpers.py"
    must_replace(
        p,
        """    MAX_MM_RANGES: tl.constexpr = 0,
    mm_prefix_range_ptr=None,
    seq_idx=0,
    segm_base_tile_or_0=0,
):""",
        """    MAX_MM_RANGES: tl.constexpr = 0,
    mm_prefix_range_ptr=None,
    seq_idx=0,
    segm_base_tile_or_0=0,
    SPLIT_SWA_3D: tl.constexpr = False,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr = 1,
):""",
        "E042 triton_attention_helpers.py signature",
    )
    must_replace(
        p,
        """    if IS_3D:
        segm_lo = segm_base_tile_or_0 + segm_idx_or_0 * tiles_per_segment_or_0
        loop_lo = max(segm_lo, tile_start)
        loop_hi = min(segm_lo + tiles_per_segment_or_0, tile_end)""",
        """    if IS_3D:
        if SPLIT_SWA_3D:
            active_tiles = tl.maximum(tile_end - tile_start, 0)
            swa_tps = cdiv_fn(active_tiles, NUM_SEGMENTS_PER_SEQ)
            loop_lo = tile_start + segm_idx_or_0 * swa_tps
            loop_hi = tl.minimum(loop_lo + swa_tps, tile_end)
        else:
            segm_lo = segm_base_tile_or_0 + segm_idx_or_0 * tiles_per_segment_or_0
            loop_lo = max(segm_lo, tile_start)
            loop_hi = min(segm_lo + tiles_per_segment_or_0, tile_end)""",
        "E042 triton_attention_helpers.py loop bounds",
    )
    touched.append(p)

    p = out / "v1/attention/ops/triton_unified_attention.py"
    must_replace(
        p,
        "from typing import Any",
        "import os\nfrom typing import Any",
        "E042 triton_unified_attention.py import os",
    )
    must_replace(
        p,
        "MAX_3D_QUERY_LEN = 8",
        "MAX_3D_QUERY_LEN = 8\n"
        "_TRITON_SWA_3D = os.environ.get(\"VLLM_TRITON_SWA_3D\", \"0\") == \"1\"\n"
        "MAX_SWA_3D_QUERY_LEN = 16",
        "E042 triton_unified_attention.py env flag",
    )
    must_replace(
        p,
        "    K_ALIGN: tl.constexpr = 1,\n    V_ALIGN: tl.constexpr = 1,\n):",
        "    K_ALIGN: tl.constexpr = 1,\n    V_ALIGN: tl.constexpr = 1,\n    SPLIT_SWA_3D: tl.constexpr = False,\n):",
        "E042 kernel_unified_attention signature",
    )
    must_replace(
        p,
        """    if IS_3D:
        segm_base_tile, tiles_per_segment, num_active_segments = split_k_segment_layout(
            seq_len, NUM_SEGMENTS_PER_SEQ, SLIDING_WINDOW, TILE_SIZE, WINDOW_SEGMENTS
        )
        if segm_idx >= num_active_segments:
            return""",
        """    if IS_3D and not SPLIT_SWA_3D:
        segm_base_tile, tiles_per_segment, num_active_segments = split_k_segment_layout(
            seq_len, NUM_SEGMENTS_PER_SEQ, SLIDING_WINDOW, TILE_SIZE, WINDOW_SEGMENTS
        )
        if segm_idx >= num_active_segments:
            return""",
        "E042 kernel_unified_attention IS_3D gate",
    )
    must_replace(
        p,
        """        mm_prefix_range_ptr,
        seq_idx,
        segm_base_tile_or_0=segm_base_tile,
    )""",
        """        mm_prefix_range_ptr,
        seq_idx,
        segm_base_tile_or_0=segm_base_tile,
        SPLIT_SWA_3D=SPLIT_SWA_3D,
        NUM_SEGMENTS_PER_SEQ=NUM_SEGMENTS_PER_SEQ,
    )""",
        "E042 compute_tile_loop_bounds call",
    )
    must_replace(
        p,
        """    WINDOW_SEGMENTS: tl.constexpr = False,
    SLIDING_WINDOW: tl.constexpr = 0,
):
    query_token_idx = tl.program_id(0)""",
        """    WINDOW_SEGMENTS: tl.constexpr = False,
    SLIDING_WINDOW: tl.constexpr = 0,
    SPLIT_SWA_3D: tl.constexpr = False,
):
    query_token_idx = tl.program_id(0)""",
        "E042 reduce_segments signature",
    )
    must_replace(
        p,
        """    _, _, act_num_segments = split_k_segment_layout(
        seq_len, NUM_SEGMENTS_PER_SEQ, SLIDING_WINDOW, TILE_SIZE, WINDOW_SEGMENTS
    )

    # create masks for subsequent loads
    segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < tl.full(
        [NUM_SEGMENTS_PER_SEQ], act_num_segments, dtype=tl.int32
    )""",
        """    if SPLIT_SWA_3D:
        segm_mask = tl.full([NUM_SEGMENTS_PER_SEQ], True, dtype=tl.int1)
    else:
        _, _, act_num_segments = split_k_segment_layout(
            seq_len, NUM_SEGMENTS_PER_SEQ, SLIDING_WINDOW, TILE_SIZE, WINDOW_SEGMENTS
        )

        # create masks for subsequent loads
        segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < tl.full(
            [NUM_SEGMENTS_PER_SEQ], act_num_segments, dtype=tl.int32
        )""",
        "E042 reduce_segments segm_mask",
    )
    must_replace(
        p,
        """    if use_3d and softmax_segm_max.shape[0] < q.shape[0]:
        logger.debug_once("Split-K scratch rows < query tokens; using 2D.")
        use_3d = False""",
        """    use_swa_3d = (
        _TRITON_SWA_3D
        and sliding_window_val > 0
        and not use_rswa
        and not use_mm_prefix
        and not use_per_seq_causal
        and not tuned_large_head
        and not is_batch_invariant
        and max_seqlen_q <= MAX_SWA_3D_QUERY_LEN
        and seq_threshold_3D is not None
        and num_par_softmax_segments is not None
        and softmax_segm_output is not None
        and softmax_segm_max is not None
        and softmax_segm_expsum is not None
        and num_seqs * triton.cdiv(max_seqlen_q, BLOCK_Q) <= seq_threshold_3D
        and softmax_segm_max.shape[0] >= q.shape[0]
        and softmax_segm_max.numel() >= q.shape[0] * num_query_heads * num_par_softmax_segments
        and softmax_segm_output.numel() >= q.shape[0] * num_query_heads * num_par_softmax_segments * head_size_padded
    )
    if use_swa_3d:
        use_3d = True
    elif use_3d and softmax_segm_max.shape[0] < q.shape[0]:
        logger.debug_once("Split-K scratch rows < query tokens; using 2D.")
        use_3d = False""",
        "E042 unified_attention use_swa_3d",
    )
    must_replace(
        p,
        """    else:
        grid = (total_num_q_blocks, num_kv_heads, num_par_softmax_segments)
        tile_size = TILE_SIZE_DECODE""",
        """    else:
        grid = (total_num_q_blocks, num_kv_heads, num_par_softmax_segments)
        tile_size = TILE_SIZE_PREFILL if use_swa_3d else TILE_SIZE_DECODE""",
        "E042 unified_attention tile_size",
    )
    must_replace(
        p,
        """        K_ALIGN=k_align,
        V_ALIGN=v_align,
        **launch_kwargs,""",
        """        K_ALIGN=k_align,
        V_ALIGN=v_align,
        SPLIT_SWA_3D=use_swa_3d,
        **launch_kwargs,""",
        "E042 kernel_unified_attention call",
    )
    must_replace(
        p,
        """            TILE_SIZE=TILE_SIZE_DECODE,
            HEAD_SIZE=head_size,""",
        """            TILE_SIZE=tile_size,
            HEAD_SIZE=head_size,""",
        "E042 reduce_segments TILE_SIZE",
    )
    must_replace(
        p,
        """            WINDOW_SEGMENTS=window_segments,
            SLIDING_WINDOW=sliding_window_val if window_segments else 0,
            USE_FP8=output_scale is not None,
        )""",
        """            WINDOW_SEGMENTS=window_segments,
            SLIDING_WINDOW=sliding_window_val if window_segments else 0,
            USE_FP8=output_scale is not None,
            SPLIT_SWA_3D=use_swa_3d,
        )""",
        "E042 reduce_segments SPLIT_SWA_3D",
    )
    touched.append(p)

    # 7. E046 (VLLM_FAST_TEXT_EMBEDS=1)
    print("[7/14] Patching E046 (VLLM_FAST_TEXT_EMBEDS)...", flush=True)
    p = out / "v1/worker/gpu/mm/encoder_runner.py"
    must_replace(
        p,
        """        # Copy to the pre-allocated buffer for CUDA graphs.
        self.inputs_embeds[: x.shape[0]] = x
        return self.inputs_embeds""",
        """        # Copy to the pre-allocated buffer for CUDA graphs.
        self.inputs_embeds[: x.shape[0]] = x
        return self.inputs_embeds

    @torch.inference_mode()
    def get_text_only_inputs_embeds(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.model.embed_input_ids(input_ids)
        self.inputs_embeds[: x.shape[0]] = x
        return self.inputs_embeds""",
        "E046 encoder_runner.py",
    )
    touched.append(p)

    p = out / "v1/worker/gpu/model_states/default.py"
    must_replace(
        p,
        "from typing import Any",
        "import os\nfrom typing import Any\n\n"
        "_FAST_TEXT_EMBEDS = os.environ.get(\"VLLM_FAST_TEXT_EMBEDS\", \"0\") == \"1\"",
        "E046 default.py import",
    )
    must_replace(
        p,
        """        if self.supports_mm_inputs:
            self.execute_mm_encoder(scheduled_encoder_inputs)

            mm_embeds, is_mm_embed = super().gather_mm_embeddings(input_batch)
            if self.mm_pruner is not None and mm_embeds:
                # EVS: recompute mrope positions for pruned media.
                mm_embeds = self.mm_pruner.recompute(mm_embeds, input_batch, req_states)
                # We must flush the staged rope updates for prepare_inputs() to pick up.
                self.apply_staged_writes()

            inputs_embeds = self.encoder_runner.get_inputs_embeds(
                input_ids_unpadded, mm_embeds, is_mm_embed
            )""",
        """        if self.supports_mm_inputs:
            if (
                _FAST_TEXT_EMBEDS
                and not scheduled_encoder_inputs
                and (
                    (
                        not self.encoder_runner.is_realtime
                        and bool(
                            (
                                input_batch.num_computed_tokens_np
                                >= input_batch.prefill_len_np
                            ).all()
                        )
                    )
                    or all(
                        not self.encoder_cache.mm_features.get(rid)
                        for rid in input_batch.req_ids
                    )
                )
            ):
                inputs_embeds = self.encoder_runner.get_text_only_inputs_embeds(
                    input_ids_unpadded
                )
            else:
                self.execute_mm_encoder(scheduled_encoder_inputs)

                mm_embeds, is_mm_embed = super().gather_mm_embeddings(input_batch)
                if self.mm_pruner is not None and mm_embeds:
                    # EVS: recompute mrope positions for pruned media.
                    mm_embeds = self.mm_pruner.recompute(
                        mm_embeds, input_batch, req_states
                    )
                    # We must flush the staged rope updates for prepare_inputs() to pick up.
                    self.apply_staged_writes()

                inputs_embeds = self.encoder_runner.get_inputs_embeds(
                    input_ids_unpadded, mm_embeds, is_mm_embed
                )""",
        "E046 default.py fast path",
    )
    touched.append(p)

    # 8. VLLM_GREEDY_LOCAL_ARGMAX=1 + E058 + VLLM_MEOW_STEP_TIMING
    print("[8/14] Installing greedy_local_argmax + E058 + step timing...", flush=True)
    for fname in ("greedy_local_argmax.py", "meow_step_timing.py", "meow_tp_bcast.py"):
        src_h = HELPERS_DIR / fname
        dst_h = out / "v1/worker/gpu" / fname
        shutil.copy2(src_h, dst_h)
        touched.append(dst_h)

    p = out / "v1/worker/gpu/model_runner.py"
    must_replace(
        p,
        "import vllm.envs as envs",
        "import vllm.envs as envs\n"
        "from vllm.v1.worker.gpu import greedy_local_argmax as _greedy_local_argmax\n"
        "from vllm.v1.worker.gpu.meow_step_timing import T as _MEOW_T\n"
        "from vllm.v1.worker.gpu import meow_tp_bcast as _meow_tpb",
        "model_runner.py imports",
    )
    must_replace(
        p,
        "        self.output_copy_stream = new_d2h_stream(self.device)",
        "        self.output_copy_stream = new_d2h_stream(self.device)\n"
        "        self._meow_tp_cnt = _meow_tpb.Counters()",
        "E058 model_runner.py counters",
    )
    must_replace(
        p,
        """    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        shard_metadata = None
        global_input_batch = input_batch""",
        """    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        if _greedy_local_argmax.ON:
            greedy_out = _greedy_local_argmax.try_greedy_local_argmax_sample(
                self, hidden_states, input_batch, grammar_output
            )
            if greedy_out is not None:
                if _meow_tpb.ON and input_batch.num_reqs > 0:
                    from vllm.distributed import get_tp_group
                    _meow_tpb.bcast_sampler(get_tp_group(), greedy_out, self._meow_tp_cnt)
                return greedy_out, greedy_out.num_sampled, greedy_out.num_rejected
        shard_metadata = None
        global_input_batch = input_batch""",
        "VLLM_GREEDY_LOCAL_ARGMAX model_runner.py hook",
    )
    must_replace(
        p,
        """        assert sampler_output is not None
        return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected""",
        """        assert sampler_output is not None
        if _meow_tpb.ON and shard_metadata is None and input_batch.num_reqs > 0:
            from vllm.distributed import get_tp_group
            _meow_tpb.bcast_sampler(get_tp_group(), sampler_output, self._meow_tp_cnt)
            if self._meow_tp_cnt.steps % 2000 == 1:
                logger.info("E058 TP broadcast: steps=%d sample_steps_differed=%d sample_reqs_differed=%d "
                            "draft_steps_differed=%d draft_reqs_differed=%d",
                            self._meow_tp_cnt.steps, *self._meow_tp_cnt.values())
        return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected""",
        "E058 model_runner.py bcast_sampler",
    )
    must_replace(
        p,
        "        if not dummy_run:\n            self.draft_tokens_handler.begin_step(scheduler_output)",
        "        if not dummy_run:\n            _MEOW_T.begin()\n            self.draft_tokens_handler.begin_step(scheduler_output)",
        "MEOW_STEP_TIMING begin",
    )
    must_replace(
        p,
        "            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)",
        "            _MEOW_T.mark(\"launch0\")\n"
        "            _MEOW_T.gpu_fwd()\n"
        "            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)\n"
        "            _MEOW_T.mark(\"launch1\")",
        "MEOW_STEP_TIMING launch timing",
    )
    must_replace(
        p,
        """            if num_spec_tokens < self.num_speculative_steps:
                draft_tokens[:, num_spec_tokens:] = -1
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens""",
        """            if _meow_tpb.ON and input_batch.num_reqs > 0:
                from vllm.distributed import get_tp_group
                draft_tokens = _meow_tpb.bcast_drafts(get_tp_group(), draft_tokens, self._meow_tp_cnt)
            if num_spec_tokens < self.num_speculative_steps:
                draft_tokens[:, num_spec_tokens:] = -1
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
            _MEOW_T.draft_end()""",
        "E058 model_runner.py bcast_drafts + MEOW_STEP_TIMING draft_end",
    )
    touched.append(p)

    # 9. SM86 HC_FUSED + QSA_FP8_WIDE hooks
    print("[9/14] Patching SM86 HyperConnection & FP8 QSA kernel hooks...", flush=True)
    p_hc = out / "models/qwen4_exp/nvidia/hyperconnection.py"
    must_replace(
        p_hc,
        "import torch\nfrom torch import nn",
        "import os as _os_hc\n\nimport torch\nfrom torch import nn\n\n"
        "_SM86_HC_FUSED = _os_hc.environ.get(\"VLLM_SM86_HC_FUSED\", \"0\") == \"1\"\n"
        "_SM86_HC_DOWN_FUSED = _os_hc.environ.get(\"VLLM_SM86_HC_DOWN_FUSED\", \"0\") == \"1\"",
        "SM86 HC env flags",
    )
    must_replace(
        p_hc,
        """        if self._use_hc_up_gate_mix_small_m and (
            current_platform.is_device_capability_family(100)
            or current_platform.is_device_capability(90)
        ):""",
        """        if self._use_hc_up_gate_mix_small_m and (
            current_platform.is_device_capability_family(100)
            or current_platform.is_device_capability(90)
            or (_SM86_HC_FUSED and current_platform.is_device_capability(86))
        ):""",
        "SM86 HC warmup gate",
    )
    must_replace(
        p_hc,
        """        if not lora and sm90:
            if self._use_hc_up_gate_mix_small_m and num_tokens <= 16:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            # #66791 built the Triton kernel for long prefill.
            if self._use_hc_up_gate_mix_triton and num_tokens >= 512:
                return hc_up_gate_mix_triton(lowrank, xn, w_up)""",
        """        if not lora and sm90:
            if self._use_hc_up_gate_mix_small_m and num_tokens <= 16:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            # #66791 built the Triton kernel for long prefill.
            if self._use_hc_up_gate_mix_triton and num_tokens >= 512:
                return hc_up_gate_mix_triton(lowrank, xn, w_up)

        if not lora and _SM86_HC_FUSED and current_platform.is_device_capability(86):
            if self._use_hc_up_gate_mix_small_m and num_tokens <= 16:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            if self._use_hc_up_gate_mix_triton and num_tokens > 16:
                return hc_up_gate_mix_triton(lowrank, xn, w_up)""",
        "SM86 HC up dispatch",
    )

    p_qsa = out / "models/qwen4_exp/nvidia/ops/qsa.py"
    must_replace(
        p_qsa,
        "import torch\n",
        "import os as _os_qsa\nimport torch\n\n"
        "_SM86_QSA_FP8_WIDE = _os_qsa.environ.get(\"VLLM_SM86_QSA_FP8_WIDE\", \"0\") == \"1\"\n",
        "SM86 QSA FP8 import",
    )
    must_replace(
        p_qsa,
        "    if is_fp8 and _is_sm80():",
        "    if is_fp8 and (_is_sm80() or (_SM86_QSA_FP8_WIDE and current_platform.get_device_capability() == (8, 6))):",
        "SM86 QSA FP8 wide tile",
    )
    touched.append(p_qsa)

    # 10. Turbo v3 (1/4): VLLM_SM86_SKINNY_GEMM=1
    print("[10/14] Patching _skinny_gemm.py & low_latency_gemm.py for SM86...", flush=True)
    p = out / "model_executor/kernels/linear/cute_dsl/_skinny_gemm.py"
    must_replace(
        p,
        "        with cute.arch.elect_one():",
        "        if (tidx & 31) == 0:",
        "_skinny_gemm SM86 elect_one replacement",
    )
    touched.append(p)

    p = out / "models/qwen4_exp/nvidia/low_latency_gemm.py"
    must_replace(
        p,
        "import torch\nfrom torch import nn",
        "import os as _os_llg\n\nimport torch\nfrom torch import nn",
        "low_latency_gemm os import",
    )
    sm86_plans = '''
# Empirically tuned on SM86 (RTX 3090) for Qwen4-35B-A3B (H=2048) TP=1/2/4.
# Only (N, K, M) points that beat cuBLAS in CUDA-graph benchmarks are enabled.
QWEN4_EXP_SM86_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # GDN fused B/A projection (30 layers): -50% to -85% vs cuBLAS
    (16, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=4, vector_width=4),
    },
    (32, 2048): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=8),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=8),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=4, vector_width=4),
    },
    (64, 2048): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=8),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=8),
        4: SkinnyGemmConfig(4, 128, 2, k_unroll=2, vector_width=8),
        8: SkinnyGemmConfig(8, 128, 2, k_unroll=4, vector_width=4),
    },
    # MoE router gate (40 layers, all TP) & TP4 shared expert gate_up
    (256, 2048): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, vector_width=8),
        8: SkinnyGemmConfig(8, 64, 2, k_unroll=2, vector_width=8),
    },
    # Shared expert gate_up (TP2, TP1)
    (512, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4),
    },
    (1024, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4),
    },
    # Shared expert down_proj (TP2, TP1)
    (2048, 256): {
        1: SkinnyGemmConfig(1, 64, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=4, vector_width=4),
    },
    (2048, 512): {
        1: SkinnyGemmConfig(1, 64, 2, k_unroll=2, vector_width=8),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, vector_width=8),
    },
    # GDN out_proj + QSA o_proj (40 layers total)
    (2048, 1024): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=8),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=4, vector_width=4),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, vector_width=8),
    },
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 64, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, vector_width=8),
        8: SkinnyGemmConfig(8, 64, 2, k_unroll=2, vector_width=8),
    },
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 64, 2, k_unroll=2, vector_width=8),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, vector_width=8),
        8: SkinnyGemmConfig(8, 128, 2, k_unroll=2, vector_width=8),
    },
    # GDN fused qkvz (30 layers)
    (3072, 2048): {
        1: SkinnyGemmConfig(1, 64, 2, k_unroll=2, vector_width=8),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, vector_width=8),
    },
    (6144, 2048): {
        1: SkinnyGemmConfig(1, 64, 2, k_unroll=2, vector_width=8),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, vector_width=8),
    },
    # QSA fused qkvg+indexer (10 layers)
    (3200, 2048): {
        1: SkinnyGemmConfig(1, 64, 2, k_unroll=2, vector_width=8),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, vector_width=8),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4),
        8: SkinnyGemmConfig(8, 64, 2, k_unroll=2, vector_width=8),
    },
    (5248, 2048): {
        1: SkinnyGemmConfig(1, 64, 2, k_unroll=2, vector_width=8),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, vector_width=8),
    },
    # Target LM head (TP4/TP2/TP1)
    (62080, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4),
        8: SkinnyGemmConfig(8, 64, 2, k_unroll=4, vector_width=4),
    },
    (124160, 2048): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, vector_width=8),
        8: SkinnyGemmConfig(8, 64, 2, k_unroll=4, vector_width=4),
    },
    (248320, 2048): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4),
    },
    # Final HC down projection
    (256, 8192): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4),
    },
}

QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY: dict[
    tuple[int, int] | None, dict[tuple[int, int], dict[int, SkinnyGemmConfig]]
] = {
    (10, 3): QWEN4_EXP_SM103_GEMM_PLANS,
    (10, 0): QWEN4_EXP_SM100_GEMM_PLANS,
    (9, 0): QWEN4_EXP_SM90_GEMM_PLANS,
    (12, 1): QWEN4_EXP_SM121_GEMM_PLANS,
    **(
        {(8, 6): QWEN4_EXP_SM86_GEMM_PLANS}
        if _os_llg.environ.get("VLLM_SM86_SKINNY_GEMM", "0") == "1"
        else {}
    ),
}'''
    must_replace(
        p,
        """QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY: dict[
    tuple[int, int] | None, dict[tuple[int, int], dict[int, SkinnyGemmConfig]]
] = {
    (10, 3): QWEN4_EXP_SM103_GEMM_PLANS,
    (10, 0): QWEN4_EXP_SM100_GEMM_PLANS,
    (9, 0): QWEN4_EXP_SM90_GEMM_PLANS,
    (12, 1): QWEN4_EXP_SM121_GEMM_PLANS,
}""",
        sm86_plans,
        "low_latency_gemm SM86 plan table",
    )
    touched.append(p)

    # 11. Turbo v3 (2/4): VLLM_SM86_HC_DOWN_FUSED=1
    print("[11/14] Installing sm86_hc_down.py & patching hyperconnection.py + hc_down_silu.py...", flush=True)
    p_fma = out / "models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_fma_sm86.py"
    p_fma.write_text(SM86_HC_DOWN_FMA_MODULE, encoding="utf-8")
    touched.append(p_fma)
    p_mod = out / "models/qwen4_exp/nvidia/ops/sm86_hc_down.py"
    p_mod.write_text(SM86_HC_DOWN_MODULE, encoding="utf-8")
    touched.append(p_mod)

    must_replace(
        p_hc,
        """            self._use_hc_down_silu = (
                weight.shape[1] % 8 == 0
                and weight.dtype == torch.bfloat16
                and current_platform.has_device_capability(90)
            )""",
        """            self._use_hc_down_silu = (
                weight.shape[1] % 8 == 0
                and weight.dtype == torch.bfloat16
                and current_platform.has_device_capability(90)
            )
            self._use_sm86_hc_down_silu = (
                _SM86_HC_DOWN_FUSED
                and weight.shape[1] % 8 == 0
                and weight.dtype == torch.bfloat16
                and current_platform.is_device_capability(86)
            )""",
        "hyperconnection _use_sm86_hc_down_silu flag",
    )
    must_replace(
        p_hc,
        """        down_and_injection = self.input_mix_weight_down_block_inject(xn)""",
        """        if (
            getattr(self, "_use_sm86_hc_down_silu", False)
            and not envs.VLLM_BATCH_INVARIANT
            and isinstance(
                self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
            )
            and 1 <= num_tokens <= 32
        ):
            from .ops.sm86_hc_down import sm86_hc_down_silu

            return sm86_hc_down_silu(
                xn,
                self.input_mix_weight_down_block_inject.weight,
                self.hc_lowrank,
                self.hc_count,
            )
        down_and_injection = self.input_mix_weight_down_block_inject(xn)""",
        "hyperconnection _down_and_inject SM86 dispatch",
    )
    touched.append(p_hc)

    p_hcd = out / "models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py"
    must_replace(
        p_hcd,
        """    if not current_platform.has_device_capability(90) or k % 8 != 0:
        return""",
        """    if not current_platform.has_device_capability(90):
        import os as _os_hcd
        if (
            _os_hcd.environ.get("VLLM_SM86_HC_DOWN_FUSED", "0") == "1"
            and current_platform.is_device_capability(86)
            and k % 8 == 0
        ):
            from ..sm86_hc_down import request_sm86_hc_down_warmup

            request_sm86_hc_down_warmup(m_values, rank, hc, k)
        return
    if k % 8 != 0:
        return""",
        "hc_down_silu SM86 warmup hook",
    )
    touched.append(p_hcd)

    # 12. Turbo v3 (3/4): VLLM_SM86_FUSED_SHARED_GATE=1
    print("[12/14] Patching qwen3_moe.py for fused shared_expert_gate + sigmoid + mul...", flush=True)
    p_q3 = out / "model_executor/models/qwen3_moe.py"
    fused_gate_code = '''
import os as _os_sg
from vllm.triton_utils import tl as _sg_tl, triton as _sg_triton
from vllm.utils.torch_utils import direct_register_custom_op as _sg_register_op

_SM86_FUSED_SHARED_GATE = _os_sg.environ.get("VLLM_SM86_FUSED_SHARED_GATE", "0") == "1"


@_sg_triton.jit
def _sm86_fused_shared_gate_mul_kernel(
    X_ptr,
    W_ptr,
    S_ptr,
    Out_ptr,
    K: _sg_tl.constexpr,
    stride_xm,
    stride_xk,
    stride_sm,
    stride_sk,
    stride_om,
    stride_ok,
    BLOCK_K: _sg_tl.constexpr,
):
    m = _sg_tl.program_id(0)
    offs = _sg_tl.arange(0, BLOCK_K)
    acc = 0.0
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs
        mask = k < K
        x = _sg_tl.load(
            X_ptr + m * stride_xm + k * stride_xk, mask=mask, other=0.0
        ).to(_sg_tl.float32)
        w = _sg_tl.load(W_ptr + k, mask=mask, other=0.0).to(_sg_tl.float32)
        acc += _sg_tl.sum(x * w, axis=0)
    gate = _sg_tl.sigmoid(acc)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs
        mask = k < K
        s = _sg_tl.load(
            S_ptr + m * stride_sm + k * stride_sk, mask=mask, other=0.0
        ).to(_sg_tl.float32)
        _sg_tl.store(
            Out_ptr + m * stride_om + k * stride_ok,
            (s * gate).to(_sg_tl.bfloat16),
            mask=mask,
        )


def _sm86_fused_shared_gate_mul_impl(
    x: torch.Tensor, w_gate: torch.Tensor, shared_out: torch.Tensor
) -> torch.Tensor:
    M, K = x.shape
    out = torch.empty_like(shared_out)
    if M == 0:
        return out
    _sm86_fused_shared_gate_mul_kernel[(M,)](
        x,
        w_gate.view(-1),
        shared_out,
        out,
        K=K,
        stride_xm=x.stride(0),
        stride_xk=x.stride(1),
        stride_sm=shared_out.stride(0),
        stride_sk=shared_out.stride(1),
        stride_om=out.stride(0),
        stride_ok=out.stride(1),
        BLOCK_K=1024,
        num_warps=8,
    )
    return out


def _sm86_fused_shared_gate_mul_fake(
    x: torch.Tensor, w_gate: torch.Tensor, shared_out: torch.Tensor
) -> torch.Tensor:
    return torch.empty_like(shared_out)


_sg_register_op(
    op_name="sm86_fused_shared_gate_mul",
    op_func=_sm86_fused_shared_gate_mul_impl,
    fake_impl=_sm86_fused_shared_gate_mul_fake,
)
'''
    must_replace(
        p_q3,
        "class Qwen3MoeMLP(nn.Module):",
        fused_gate_code + "\n\nclass Qwen3MoeMLP(nn.Module):",
        "qwen3_moe fused shared gate kernel def",
    )
    must_replace(
        p_q3,
        """        if self.expert_gate is not None:
            out = F.sigmoid(self.expert_gate(x)[0]) * out""",
        """        if self.expert_gate is not None:
            if (
                _SM86_FUSED_SHARED_GATE
                and x.is_cuda
                and x.dim() == 2
                and x.shape[0] <= 64
                and x.dtype == torch.bfloat16
                and out.dtype == torch.bfloat16
                and self.expert_gate.weight.dtype == torch.bfloat16
                and self.expert_gate.weight.shape == (1, x.shape[1])
            ):
                out = torch.ops.vllm.sm86_fused_shared_gate_mul(
                    x, self.expert_gate.weight, out
                )
            else:
                out = F.sigmoid(self.expert_gate(x)[0]) * out""",
        "qwen3_moe fused shared gate dispatch",
    )
    touched.append(p_q3)

    # 13. Turbo v3 (4/4): VLLM_QWEN4_PLE_THP=1
    print("[13/14] Patching common/ngram_embedding.py for THP 2MB hugepage PLE...", flush=True)
    p_ple = out / "models/qwen4_exp/common/ngram_embedding.py"
    must_replace(
        p_ple,
        "from vllm.models.deepseek_v41.common.engram import DPSharedEngramStorage",
        "import os as _os_ple\nfrom vllm.models.deepseek_v41.common.engram import (\n"
        "    DPSharedEngramStorage,\n"
        "    _allocate_huge_page_storage,\n"
        ")",
        "ngram_embedding THP import",
    )
    must_replace(
        p_ple,
        """        return torch.empty(
            num_embeddings,
            embedding_dim,
            dtype=dtype,
            device="cpu",
            pin_memory=True,
        )""",
        """        if _os_ple.environ.get("VLLM_QWEN4_PLE_THP", "0") == "1":
            itemsize = torch.empty((), dtype=dtype).element_size()
            raw = _allocate_huge_page_storage(num_embeddings * embedding_dim * itemsize)
            if raw is not None:
                logger.info(
                    "Qwen4Exp PLE allocated %.2f GiB pinned THP huge-page host table",
                    (num_embeddings * embedding_dim * itemsize) / (1024**3),
                )
                return raw.view(dtype).view(num_embeddings, embedding_dim)
        return torch.empty(
            num_embeddings,
            embedding_dim,
            dtype=dtype,
            device="cpu",
            pin_memory=True,
        )""",
        "ngram_embedding THP allocation",
    )
    touched.append(p_ple)

    # 14. SM86 Humming W8A16 FP8 draft lm_head support (VLLM_DFLASH_LM_HEAD_QUANT=fp8)
    # Keep QWEN4_DFLASH_TAP default="mix" (block_input) for RadixArk/Qwen4-35B-A3B-Dflash2.
    print("[14/14] Patching online/lm_head.py & online/fp8.py for SM86 Humming W8A16 FP8 draft lm_head...", flush=True)
    p_lmh = out / "model_executor/layers/quantization/online/lm_head.py"
    must_replace(
        p_lmh,
        """_LM_HEAD_METHODS: dict[str, type[OnlineLinearBase]] = {
    "fp8": Fp8PtpcOnlineLinearMethod,
    "nvfp4": Nvfp4WeightOnlyOnlineLinearMethod,
}""",
        """def _fp8_lm_head_factory() -> OnlineLinearBase:
    from vllm.platforms import current_platform

    if current_platform.is_cuda() and not current_platform.has_device_capability(89):
        return Fp8PtpcOnlineLinearMethod(activation_quant_key=None)
    return Fp8PtpcOnlineLinearMethod()


_LM_HEAD_METHODS: dict[str, object] = {
    "fp8": _fp8_lm_head_factory,
    "nvfp4": Nvfp4WeightOnlyOnlineLinearMethod,
}""",
        "online/lm_head.py SM86 W8A16 fp8 factory",
    )
    touched.append(p_lmh)

    p_fp8 = out / "model_executor/layers/quantization/online/fp8.py"
    must_replace(
        p_fp8,
        """        replace_parameter(layer, "weight", qweight.t())
        replace_parameter(layer, "weight_scale", weight_scale)

        self.fp8_linear.process_weights_after_loading(layer)""",
        """        replace_parameter(layer, "weight", qweight.t())
        replace_parameter(layer, "weight_scale", weight_scale)
        if isinstance(self.fp8_linear, HummingFP8ScaledMMLinearKernel):
            layer.processed_weight_dims = (0, 1)

        self.fp8_linear.process_weights_after_loading(layer)""",
        "online/fp8.py HummingFP8ScaledMMLinearKernel processed_weight_dims",
    )
    touched.append(p_fp8)

    print(f"[verify] Byte-compiling {len(touched)} patched/added files...", flush=True)
    for fp in touched:
        py_compile.compile(str(fp), doraise=True)
    print(f"[DONE] Qwen4 Turbo v3 overlay built cleanly -> {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build standalone Qwen4-35B-A3B SM86 Turbo v3 vLLM overlay."
    )
    src_grp = ap.add_mutually_exclusive_group(required=True)
    src_grp.add_argument(
        "--src",
        type=Path,
        help="Path to an extracted stock vllm/ package directory from vllm/vllm-openai:qwen4",
    )
    src_grp.add_argument(
        "--from-image",
        default=None,
        help=f"Docker image to extract stock vllm/ from (e.g. {DEFAULT_IMAGE})",
    )
    ap.add_argument(
        "--site-dir",
        default=DEFAULT_SITE_DIR,
        help=f"Path to vllm package inside the Docker image (default: {DEFAULT_SITE_DIR})",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for the patched vllm/ overlay (mount over site-packages/vllm:ro)",
    )
    ap.add_argument(
        "--nvlink-repo",
        type=Path,
        default=None,
        help="Optional path to cloned TheInfamousJrod/vllm-nvlink-pair-comm repo",
    )
    args = ap.parse_args()
    build_overlay(
        out=args.out.resolve(),
        src=args.src.resolve() if args.src else None,
        from_image=args.from_image,
        site_dir=args.site_dir,
        nvlink_repo=args.nvlink_repo.resolve() if args.nvlink_repo else None,
    )


if __name__ == "__main__":
    main()
