#!/usr/bin/env python3
"""
Build Qwen4-35B-A3B SM86 Wave 2 Turbo v4 overlay (/tmp/qwen4-opt-v4) cleanly on top
of /tmp/qwen4-opt-v3 (preserving vllm-nvlink-pair-comm, VLLM_GREEDY_LOCAL_ARGMAX,
VLLM_DFLASH_LM_HEAD_QUANT=fp8 SM86 fix, VLLM_QWEN4_PLE_THP, VLLM_SM86_FUSED_SHARED_GATE,
VLLM_SM86_SKINNY_GEMM, VLLM_SM86_HC_DOWN_FUSED, and QWEN4_DFLASH_TAP="mix").

Adds env-var-gated Wave 2 SM86 optimizations (all OFF by default for clean ablation,
except PR #71326 Adaptive Verification which is dormant unless enabled in spec config):
  1. QWEN4_SKINNY86=1 + QWEN4_W8=gdn,qsa,hc,shared[,mtpfc]:
     Online per-channel INT8 W8A16 dense projections + SM86 Triton split-K skinny GEMM
     (ported from lulakien/qwen4-35b-a3b-2x3090; targets the 47.5% BF16 dense GEMM slice;
     optional mtpfc applies only to MTP drafters, not DFlash2).
  2. QWEN4_HCFUSE=1:
     Single-launch fused Triton HC mix (down+inject -> silu -> up -> sigmoid-gated mean)
     for 1 <= M <= 16 when "hc" is in QWEN4_W8 (falls back to v3 HC_DOWN_FUSED when off).
  3. VLLM_QWEN4_HC_COMBINE_NORM_V2=1 (vllm#72079):
     One-tile-per-stream + scalar injection + tuned num_warps in hc_combine_norm.
  4. QWEN4_GDN86=1:
     Triton V-tiled GDN MTP decode for 1-2 requests (8-row value tiles).
  5. QWEN4_QSA86=1:
     SM86 16-column QSA tile configs (coexists with v3 VLLM_SM86_QSA_FP8_WIDE).
  6. QWEN4_MOEFAST=1 (QWEN4_MOEFAST_FUSE=0|1):
     Fused deterministic small-M MoE routing + alignment (auto-skips on EP>1 where expert_map != None).
  7. QWEN4_DRAFT_BODY_W8=1 / QWEN4_DRAFT_HEAD_W8=1 / QWEN4_DRAFT_VOCAB=auto|<path> (QWEN4_DRAFT_VOCAB_K=65536|98304):
     INT8 W8A16 DFlash2 body + full/trimmed L2-resident INT8 draft lm_head (coexists cleanly with
     VLLM_DFLASH_LM_HEAD_QUANT=fp8 for apples-to-apples A/B).
  8. vllm#71326 (Qwen4 Adaptive Verification):
     Enables ragged/trimmed per-request verify lengths in QSA indexer + PleShortConvAttentionBackend
     when --speculative-config sets "enable_adaptive_verification": true.
"""
from __future__ import annotations

import argparse
import os
import py_compile
import shutil
import subprocess
from pathlib import Path

REF_LULAKIEN = Path("./qwen4-35b-a3b-2x3090/patches")
PR_71326_DIFF: Path | None = None


def must_replace(path: Path, old: str, new: str, label: str) -> None:
    txt = path.read_text(encoding="utf-8")
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f"[FAIL-FAST] {label}: expected 1 match in {path}, found {cnt}")
    path.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print(f"  [OK] {label}")


def ensure_sm86_fp8_lmhead(out: Path) -> list[Path]:
    """Ensure SM86 FP8 W8A16 draft_lm_head fix is present."""
    touched = []
    fp8_p = out / "model_executor/layers/quantization/online/fp8.py"
    txt = fp8_p.read_text(encoding="utf-8")
    if "isinstance(self.fp8_linear, HummingFP8ScaledMMLinearKernel)" not in txt:
        must_replace(
            fp8_p,
            '        replace_parameter(layer, "weight", qweight.t())\n'
            '        replace_parameter(layer, "weight_scale", weight_scale)\n\n'
            '        self.fp8_linear.process_weights_after_loading(layer)',
            '        replace_parameter(layer, "weight", qweight.t())\n'
            '        replace_parameter(layer, "weight_scale", weight_scale)\n'
            '        if isinstance(self.fp8_linear, HummingFP8ScaledMMLinearKernel):\n'
            '            layer.processed_weight_dims = (0, 1)\n\n'
            '        self.fp8_linear.process_weights_after_loading(layer)',
            "SM86 FP8 Humming processed_weight_dims",
        )
        touched.append(fp8_p)
    else:
        print("  [OK] SM86 FP8 Humming processed_weight_dims (already in base)")

    lmh_p = out / "model_executor/layers/quantization/online/lm_head.py"
    txt2 = lmh_p.read_text(encoding="utf-8")
    if "_fp8_lm_head_factory" not in txt2:
        must_replace(
            lmh_p,
            '_LM_HEAD_METHODS: dict[str, type[OnlineLinearBase]] = {\n'
            '    "fp8": Fp8PtpcOnlineLinearMethod,\n'
            '    "nvfp4": Nvfp4WeightOnlyOnlineLinearMethod,\n'
            '}',
            'def _fp8_lm_head_factory() -> OnlineLinearBase:\n'
            '    from vllm.platforms import current_platform\n\n'
            '    if current_platform.is_cuda() and not current_platform.has_device_capability(89):\n'
            '        return Fp8PtpcOnlineLinearMethod(activation_quant_key=None)\n'
            '    return Fp8PtpcOnlineLinearMethod()\n\n\n'
            '_LM_HEAD_METHODS: dict[str, object] = {\n'
            '    "fp8": _fp8_lm_head_factory,\n'
            '    "nvfp4": Nvfp4WeightOnlyOnlineLinearMethod,\n'
            '}',
            "SM86 FP8 lm_head activation_quant_key=None factory",
        )
        touched.append(lmh_p)
    else:
        print("  [OK] SM86 FP8 lm_head factory (already in base)")
    return touched


def bundle_sm86_helpers(out: Path) -> list[Path]:
    """Copy SM86 Wave 2 kernel helpers inside the vllm package."""
    pkg = out / "models/qwen4_exp/nvidia/_sm86_w2"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("# Bundled SM86 Wave 2 kernels\n", encoding="utf-8")
    copies = [
        (REF_LULAKIEN / "skinny86/skinny86.py", pkg / "skinny86.py"),
        (REF_LULAKIEN / "skinny86/plans_sm86.json", pkg / "plans_sm86.json"),
        (REF_LULAKIEN / "skinny86/w8_gemm.py", pkg / "w8_gemm.py"),
        (REF_LULAKIEN / "skinny86/plans_w8_sm86.json", pkg / "plans_w8_sm86.json"),
        (REF_LULAKIEN / "hcfuse/hcfuse.py", pkg / "hcfuse.py"),
        (REF_LULAKIEN / "moefast/moefast.py", pkg / "moefast.py"),
        (REF_LULAKIEN / "draftw8/draft_vocab.py", pkg / "draft_vocab.py"),
        (REF_LULAKIEN / "draftw8/draft_vocab_order.npy", pkg / "draft_vocab_order.npy"),
        (REF_LULAKIEN / "draftw8/draft_vocab_order_special.txt", pkg / "draft_vocab_order_special.txt"),
    ]
    py_files = [pkg / "__init__.py"]
    for src, dst in copies:
        if not src.exists():
            raise FileNotFoundError(f"Missing helper source: {src}")
        shutil.copy2(src, dst)
        if dst.suffix == ".py":
            py_files.append(dst)

    # Allow QWEN4_DRAFT_VOCAB=auto to resolve to bundled draft_vocab_order.npy
    dv_p = pkg / "draft_vocab.py"
    must_replace(
        dv_p,
        'PATH = os.environ.get("QWEN4_DRAFT_VOCAB", "")',
        '_RAW_PATH = os.environ.get("QWEN4_DRAFT_VOCAB", "")\n'
        'PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "draft_vocab_order.npy") '
        'if _RAW_PATH == "auto" else _RAW_PATH',
        "draft_vocab.py auto path resolution",
    )
    print(f"  [OK] Bundled {len(copies)} helper files into {pkg}")
    return py_files


def patch_low_latency_gemm(out: Path) -> Path:
    """Merge QWEN4_SKINNY86 + QWEN4_W8 cleanly alongside v3 VLLM_SM86_SKINNY_GEMM."""
    p = out / "models/qwen4_exp/nvidia/low_latency_gemm.py"
    must_replace(
        p,
        "def _qwen4_exp_low_latency_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:\n",
        """# sm86 Wave 2 (opt-in, QWEN4_SKINNY86=1 + QWEN4_W8=gdn,qsa,hc,shared[,mtpfc])
_SKINNY86 = None
if (
    __import__("os").environ.get("QWEN4_SKINNY86", "0") == "1"
    and current_platform.get_device_capability() == (8, 6)
):
    import os as _os_w2
    import sys as _sys_w2

    _w2_dir = _os_w2.environ.get(
        "QWEN4_SKINNY86_DIR",
        _os_w2.path.join(_os_w2.path.dirname(_os_w2.path.abspath(__file__)), "_sm86_w2"),
    )
    if _w2_dir not in _sys_w2.path:
        _sys_w2.path.insert(0, _w2_dir)
    import skinny86 as _SKINNY86  # noqa: E402


def _qwen4_exp_low_latency_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if _SKINNY86 is not None:
        return _SKINNY86.linear(x, weight)
""",
        "low_latency_gemm.py QWEN4_SKINNY86 hook",
    )

    must_replace(
        p,
        """def enable_qwen4_exp_low_latency_gemm(
    module: nn.Module,
    dtype: torch.dtype,
) -> None:
    plans = QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY.get(""",
        """_W8_SET = (
    {c.strip() for c in __import__("os").environ.get("QWEN4_W8", "").split(",") if c.strip()}
    if _SKINNY86 is not None
    else set()
)
_W8 = None
if _W8_SET:
    import w8_gemm as _W8  # noqa: E402


def _w8_category(name: str) -> str | None:
    if "conv1d" in name:
        return None
    if ".linear_attn." in name:
        return "gdn"
    if ".self_attn." in name:
        return "qsa"
    if "hyper_connection" in name:
        return "hc"
    if ".shared_expert." in name:
        return "shared"
    if name.endswith("fc_embedding") or name.endswith("fc_hidden"):
        return "mtpfc"
    return None


def _qwen4_w8_gemm(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    x2 = x.reshape(-1, x.shape[-1])
    m = x2.shape[0]
    cfg = _SKINNY86.plan_for(q.shape[0], q.shape[1], m, _SKINNY86.PLANS_W8) if m <= 16 else None
    if cfg is not None:
        out = _SKINNY86.skinny_gemm(x2.contiguous(), q, cfg, scale=s)
    elif m <= _W8.MAX_M:
        out = _W8.w8_gemm(x2.contiguous(), q, s)
    else:
        out = torch.nn.functional.linear(x2, _W8.dequant(q, s))
    return out.reshape(*x.shape[:-1], q.shape[0])


def _qwen4_w8_gemm_fake(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], q.shape[0]))


direct_register_custom_op(
    op_name="qwen4_w8_gemm",
    op_func=_qwen4_w8_gemm,
    fake_impl=_qwen4_w8_gemm_fake,
)


class Qwen4ExpW8LinearMethod(UnquantizedLinearMethod):
    def process_weights_after_loading(self, layer: nn.Module) -> None:
        super().process_weights_after_loading(layer)
        q, s = _W8.quantize(layer.weight.data)
        layer.weight = torch.nn.Parameter(q, requires_grad=False)
        layer.w8_scale = torch.nn.Parameter(s, requires_grad=False)

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        out = torch.ops.vllm.qwen4_w8_gemm(x, layer.weight, layer.w8_scale)
        return out if bias is None else out + bias


def enable_qwen4_exp_low_latency_gemm(
    module: nn.Module,
    dtype: torch.dtype,
) -> None:
    if _SKINNY86 is not None:
        if dtype != torch.bfloat16:
            return
        n_set, n_w8 = 0, 0
        for name, child in module.named_modules():
            weight = getattr(child, "weight", None)
            if weight is None or weight.dim() != 2 or weight.dtype != torch.bfloat16:
                continue
            if (
                _W8_SET
                and isinstance(child, LinearBase)
                and type(child.quant_method) is UnquantizedLinearMethod
                and _w8_category(name) in _W8_SET
            ):
                child.quant_method = Qwen4ExpW8LinearMethod()
                n_w8 += 1
                continue
            is_linear = (
                isinstance(child, LinearBase)
                and type(child.quant_method) is UnquantizedLinearMethod
            )
            is_head = (
                isinstance(child, ParallelLMHead)
                and type(child.quant_method) is UnquantizedEmbeddingMethod
            )
            if not (is_linear or is_head):
                continue
            if (weight.shape[0], weight.shape[1]) not in _SKINNY86.PLANS:
                continue
            child.quant_method = (
                Qwen4ExpLowLatencyLinearMethod() if is_linear else Qwen4ExpLowLatencyEmbeddingMethod()
            )
            n_set += 1
        __import__("logging").getLogger(__name__).warning(
            "QWEN4_SKINNY86 enabled: %d bf16 skinny layers, %d int8 w8dense layers (QWEN4_W8=%s)",
            n_set, n_w8, sorted(_W8_SET),
        )
        return
    plans = QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY.get(""",
        "low_latency_gemm.py QWEN4_W8 online INT8 per-channel path",
    )
    return p


def patch_hyperconnection(out: Path) -> Path:
    """Add QWEN4_HCFUSE=1 single-launch fused Triton HC mix alongside v3 HC_DOWN_FUSED."""
    p = out / "models/qwen4_exp/nvidia/hyperconnection.py"
    must_replace(
        p,
        '_SM86_HC_DOWN_FUSED = _os_hc.environ.get("VLLM_SM86_HC_DOWN_FUSED", "0") == "1"\n',
        '_SM86_HC_DOWN_FUSED = _os_hc.environ.get("VLLM_SM86_HC_DOWN_FUSED", "0") == "1"\n'
        '_HCFUSE = None\n'
        'if (\n'
        '    _os_hc.environ.get("QWEN4_HCFUSE", "0") == "1"\n'
        '    and current_platform.get_device_capability() == (8, 6)\n'
        '):\n'
        '    import sys as _sys_hcf\n'
        '    _hcf_dir = _os_hc.environ.get(\n'
        '        "QWEN4_HCFUSE_DIR",\n'
        '        _os_hc.path.join(_os_hc.path.dirname(_os_hc.path.abspath(__file__)), "_sm86_w2"),\n'
        '    )\n'
        '    if _hcf_dir not in _sys_hcf.path:\n'
        '        _sys_hcf.path.insert(0, _hcf_dir)\n'
        '    import hcfuse as _HCFUSE  # noqa: E402\n',
        "hyperconnection.py QWEN4_HCFUSE import",
    )
    # Note: current_platform is imported below line 30 in hyperconnection.py!
    # Move _HCFUSE init after `from vllm.platforms import current_platform` instead:
    txt = p.read_text(encoding="utf-8")
    # Cleanly relocate _HCFUSE init right after hc_up_gate_mix_triton_supported import!
    init_block = (
        '_HCFUSE = None\n'
        'if (\n'
        '    _os_hc.environ.get("QWEN4_HCFUSE", "0") == "1"\n'
        '    and current_platform.get_device_capability() == (8, 6)\n'
        '):\n'
        '    import sys as _sys_hcf\n'
        '    _hcf_dir = _os_hc.environ.get(\n'
        '        "QWEN4_HCFUSE_DIR",\n'
        '        _os_hc.path.join(_os_hc.path.dirname(_os_hc.path.abspath(__file__)), "_sm86_w2"),\n'
        '    )\n'
        '    if _hcf_dir not in _sys_hcf.path:\n'
        '        _sys_hcf.path.insert(0, _hcf_dir)\n'
        '    import hcfuse as _HCFUSE  # noqa: E402\n'
    )
    txt = txt.replace(init_block, "", 1)
    anchor = "    hc_up_gate_mix_triton_supported,\n)\n"
    if txt.count(anchor) != 1:
        raise RuntimeError("hyperconnection.py anchor not found")
    txt = txt.replace(anchor, anchor + "\n" + init_block, 1)
    p.write_text(txt, encoding="utf-8")

    must_replace(
        p,
        "    def _down_and_inject(\n",
        """    def _hcfuse_mix(
        self, xn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        if _HCFUSE is None or envs.VLLM_BATCH_INVARIANT:
            return None
        if not 1 <= xn.shape[0] <= _HCFUSE.MAX_M:
            return None
        down = (
            self.input_mix_weight_down_block_inject
            if self.use_combine
            else self.input_mix_weight_down
        )
        up = self.input_mix_weight_up
        if not isinstance(down, (MergedColumnParallelLinear, ReplicatedLinear)):
            return None
        if not isinstance(up, ReplicatedLinear):
            return None
        sd = getattr(down, "w8_scale", None)
        su = getattr(up, "w8_scale", None)
        if sd is None or su is None:
            return None
        n_inj = self.hc_count if self.use_combine else 0
        if not _HCFUSE.supported(
            xn, down.weight, up.weight, self.hc_count, self.hc_lowrank, n_inj
        ):
            return None
        return _HCFUSE.hc_mix(
            xn, down.weight, sd, up.weight, su, self.hc_count, self.hc_lowrank, n_inj
        )

    def _down_and_inject(
""",
        "hyperconnection.py _hcfuse_mix method",
    )

    # Guard v3 _use_sm86_hc_down_silu so it only fires if weight is bfloat16 (not int8!)
    must_replace(
        p,
        "            and isinstance(\n                self.input_mix_weight_down_block_inject, MergedColumnParallelLinear\n            )\n            and 1 <= num_tokens <= 32",
        "            and isinstance(\n                self.input_mix_weight_down_block_inject, MergedColumnParallelLinear\n            )\n            and self.input_mix_weight_down_block_inject.weight.dtype == torch.bfloat16\n            and 1 <= num_tokens <= 32",
        "hyperconnection.py guard v3 hc_down for bf16 weight only",
    )
    must_replace(
        p,
        "        if not lora and _SM86_HC_FUSED and current_platform.is_device_capability(86):",
        "        if not lora and _SM86_HC_FUSED and current_platform.is_device_capability(86) and w_up.dtype == torch.bfloat16:",
        "hyperconnection.py guard v3 hc_up for bf16 weight only",
    )

    # Insert _hcfuse_mix in BOTH combine_and_mix and mix (two identical `lowrank, injection = self._down_and_inject(xn)` sites)
    txt = p.read_text(encoding="utf-8")
    target = "        lowrank, injection = self._down_and_inject(xn)\n"
    cnt = txt.count(target)
    if cnt != 2:
        raise RuntimeError(f"Expected 2 _down_and_inject call sites in hyperconnection.py, got {cnt}")
    txt = txt.replace(
        target,
        "        fused = self._hcfuse_mix(xn)\n"
        "        if fused is not None:\n"
        "            return hidden_states, *fused\n\n"
        + target,
    )
    p.write_text(txt, encoding="utf-8")
    print("  [OK] hyperconnection.py _hcfuse_mix call sites (2)")
    return p


def patch_hc_combine_norm_72079(out: Path) -> Path:
    """Apply vllm#72079 hc_combine_norm optimization gated by VLLM_QWEN4_HC_COMBINE_NORM_V2=1."""
    p = out / "models/qwen4_exp/nvidia/ops/hc.py"
    must_replace(
        p,
        "import torch\n\nfrom vllm.platforms import current_platform",
        'import os as _os_hc_op\n\nimport torch\n\nimport vllm.envs as envs\nfrom vllm.platforms import current_platform\n\n_HC_COMBINE_V2 = _os_hc_op.environ.get("VLLM_QWEN4_HC_COMBINE_NORM_V2", "0") == "1"',
        "ops/hc.py PR 72079 imports & flag",
    )
    must_replace(
        p,
        """@triton.jit
def _hc_combine_norm_kernel(""",
        """@triton.jit
def _hc_combine_norm_v2_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    shared_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    y_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_shared,
    stride_gate,
    stride_out,
    stride_y,
    HC: tl.constexpr,
    HC_DIM: tl.constexpr,
    WEIGHT_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    row = (pid // HC).to(tl.int64)
    stream = pid % HC
    offs_inner = tl.arange(0, BLOCK_SIZE)
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner
    weight_offs = offs_inner if WEIGHT_SHARED else offs

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    if inj_ptr is not None:
        inj = tl.load(inj_ptr + row * stride_inj + stream)
    block = tl.load(
        block_ptr + row * stride_block + offs_inner,
        mask_inner,
        other=0.0,
    )
    if shared_ptr is not None:
        shared = tl.load(
            shared_ptr + row * stride_shared + offs_inner,
            mask_inner,
            other=0.0,
        )
        gate = tl.sigmoid(tl.load(gate_ptr + row * stride_gate).to(tl.float32))
        block = block.to(tl.float32) + gate * shared.to(tl.float32)
    if inj_ptr is not None:
        block = block.to(tl.float32) * (2.0 * tl.sigmoid(inj.to(tl.float32) / HC))
    out = (res.to(tl.float32) + block.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)

    out = out.to(tl.float32)
    rrms = tl.rsqrt(tl.sum(out * out) / HC_DIM + EPS)

    if inj_ptr is not None:
        w = tl.load(weight_ptr + weight_offs, mask_inner, other=0.0).to(tl.float32)
    else:
        w = tl.load(weight_ptr + weight_offs, mask_inner, other=0.0).to(tl.float32)
    y = (out * rrms * (1.0 + w)).to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + row * stride_y + offs, y, mask=mask_inner)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _hc_combine_norm_kernel(""",
        "ops/hc.py PR 72079 _hc_combine_norm_v2_kernel",
    )
    must_replace(
        p,
        """    BLOCK_SIZE = 512
    _hc_combine_norm_kernel[(N * hc_count,)](""",
        """    if _HC_COMBINE_V2:
        BLOCK_SIZE_V2 = triton.next_power_of_2(hc_dim)
        num_warps_v2 = 4
        if N <= 128 and not envs.VLLM_BATCH_INVARIANT:
            num_warps_v2 = min(max(BLOCK_SIZE_V2 // 256, 4), 16 if N <= 64 else 8)
        _hc_combine_norm_v2_kernel[(N * hc_count,)](
            block_output,
            residual,
            injection_logits,
            shared,
            shared_gate,
            norm_weight,
            out,
            y,
            block_output.stride(0),
            residual.stride(0),
            stride_injection,
            stride_shared,
            shared_gate.stride(0) if shared_gate is not None else 0,
            out.stride(0),
            y.stride(0),
            HC=hc_count,
            HC_DIM=hc_dim,
            WEIGHT_SHARED=norm_weight.numel() == hc_dim,
            EPS=eps,
            BLOCK_SIZE=BLOCK_SIZE_V2,
            launch_pdl=current_platform.is_arch_support_pdl(),
            num_warps=num_warps_v2,
        )
        return out, y
    BLOCK_SIZE = 512
    _hc_combine_norm_kernel[(N * hc_count,)](""",
        "ops/hc.py PR 72079 dispatch",
    )
    return p


def patch_qsa86(out: Path) -> Path:
    """Merge QWEN4_QSA86 SM86 tile configs cleanly alongside v3 VLLM_SM86_QSA_FP8_WIDE."""
    p = out / "models/qwen4_exp/nvidia/ops/qsa.py"
    must_replace(
        p,
        '_SM86_QSA_FP8_WIDE = _os_qsa.environ.get("VLLM_SM86_QSA_FP8_WIDE", "0") == "1"\n',
        '_SM86_QSA_FP8_WIDE = _os_qsa.environ.get("VLLM_SM86_QSA_FP8_WIDE", "0") == "1"\n'
        '@lru_cache(maxsize=1)\n'
        'def _is_sm86_qsa() -> bool:\n'
        '    return _os_qsa.environ.get("QWEN4_QSA86", "0") == "1" and current_platform.get_device_capability() == (8, 6)\n'
        'def _select_sm86_config(base_programs: int, use_prefill_config: bool, is_fp8: bool) -> tuple[int, int, int] | None:\n'
        '    if is_fp8:\n'
        '        return None\n'
        '    if use_prefill_config:\n'
        '        return None if base_programs <= 512 else (16, 1, 4)\n'
        '    if 4 < base_programs <= 24:\n'
        '        return 16, 32, 4\n'
        '    return None\n',
        "ops/qsa.py QWEN4_QSA86 helper",
    )
    must_replace(
        p,
        "    base_programs = num_rows * num_kv_heads\n    if _is_sm120():",
        "    base_programs = num_rows * num_kv_heads\n"
        "    sm86_cfg = _select_sm86_config(base_programs, use_prefill_config, is_fp8) if _is_sm86_qsa() else None\n"
        "    if sm86_cfg is not None:\n"
        "        BLOCK_N, target_splits, num_warps = sm86_cfg\n"
        "    elif _is_sm120():",
        "ops/qsa.py QWEN4_QSA86 dispatch",
    )
    return p


def patch_gdn86(out: Path) -> Path:
    """Apply lulakien gdn86/stock.diff cleanly to qwen_gdn_linear_attn.py."""
    p = out / "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
    diff_path = REF_LULAKIEN / "gdn86/stock.diff"
    res = subprocess.run(
        ["patch", "--batch", "--forward", str(p), str(diff_path)],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"gdn86 patch failed:\n{res.stdout}\n{res.stderr}")
    print("  [OK] qwen_gdn_linear_attn.py QWEN4_GDN86")
    return p


def patch_moefast(out: Path) -> list[Path]:
    """Patch moe_runner.py & marlin_moe.py for QWEN4_MOEFAST=1 (auto-skips on EP>1)."""
    p_run = out / "model_executor/layers/fused_moe/runner/moe_runner.py"
    p_mar = out / "model_executor/layers/fused_moe/experts/marlin_moe.py"
    # Apply moefast stock.diff selectively per file or replace directly
    # Let's check exact lines via patch -p2 on out/
    diff_txt = (REF_LULAKIEN / "moefast/stock.diff").read_text(encoding="utf-8")
    # Rewrite default /moefast path to bundled _sm86_w2 path!
    w2_expr = (
        '__import__("os").environ.get("QWEN4_MOEFAST_DIR", '
        '__import__("os").path.join(__import__("os").path.dirname(__import__("vllm").__file__), '
        '"models/qwen4_exp/nvidia/_sm86_w2"))'
    )
    diff_txt = diff_txt.replace(
        '__import__("os").environ.get("QWEN4_MOEFAST_DIR", "/moefast")', w2_expr
    )
    # Strip the two leading path components (`ref/vllm-image/` -> `model_executor/...`)
    tmp_diff = out / "_moefast_tmp.diff"
    tmp_diff.write_text(diff_txt, encoding="utf-8")
    try:
        res = subprocess.run(
            ["patch", "-p2", "--batch", "--forward", "-i", str(tmp_diff)],
            cwd=str(out), capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"moefast patch failed:\n{res.stdout}\n{res.stderr}")
    finally:
        tmp_diff.unlink(missing_ok=True)
    print("  [OK] moe_runner.py + marlin_moe.py QWEN4_MOEFAST")
    return [p_run, p_mar]


def patch_draftw8_dflash2(out: Path) -> Path:
    """Patch qwen3_dflash2.py for QWEN4_DRAFT_BODY_W8 / QWEN4_DRAFT_HEAD_W8 / QWEN4_DRAFT_VOCAB."""
    p = out / "model_executor/models/qwen3_dflash2.py"
    # Copy lulakien's patched qwen3_dflash2.py and update helper dir to _sm86_w2
    src = REF_LULAKIEN / "draftw8/qwen3_dflash2.py"
    txt = src.read_text(encoding="utf-8")
    w2_expr = (
        '__import__("os").environ.get("QWEN4_DRAFT_HEAD_W8_DIR", '
        '__import__("os").path.join(__import__("os").path.dirname(__import__("vllm").__file__), '
        '"models/qwen4_exp/nvidia/_sm86_w2"))'
    )
    txt = txt.replace(
        '__import__("os").environ.get("QWEN4_DRAFT_HEAD_W8_DIR", "/draftw8")', w2_expr
    )
    p.write_text(txt, encoding="utf-8")
    print("  [OK] qwen3_dflash2.py QWEN4_DRAFT_BODY_W8 / DRAFT_HEAD_W8 / DRAFT_VOCAB")
    return p


def patch_pr71326_adaptive_verify(out: Path) -> list[Path]:
    """Apply vllm#71326 (Qwen4 Adaptive Verification), cleanly rebased onto qwen4 image."""
    diff_txt = PR_71326_DIFF.read_text(encoding="utf-8")
    parts = diff_txt.split("diff --git ")
    manual = {"models/qwen4_exp/nvidia/qsa_indexer.py", "models/qwen4_exp/nvidia/ops/qsa_indexer.py"}
    prod_diff = ""
    files = []
    for part in parts[1:]:
        hdr = part.splitlines()[0]
        if hdr.startswith("a/vllm/"):
            rel = hdr.split("a/vllm/", 1)[1].split(" ")[0]
            files.append(out / rel)
            if rel not in manual:
                prod_diff += "diff --git " + part
    tmp_diff = out / "_pr71326_tmp.diff"
    tmp_diff.write_text(prod_diff, encoding="utf-8")
    try:
        res = subprocess.run(
            ["patch", "-p2", "--batch", "--forward", "-i", str(tmp_diff)],
            cwd=str(out), capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"PR 71326 patch failed:\n{res.stdout}\n{res.stderr}")
    finally:
        tmp_diff.unlink(missing_ok=True)

    # Rebase 1: models/qwen4_exp/nvidia/qsa_indexer.py
    qi = out / "models/qwen4_exp/nvidia/qsa_indexer.py"
    must_replace(
        qi,
        "        num_decode_tokens = compressed_metadata.num_decode_tokens\n"
        "        decode_query_len = compressed_metadata.decode_query_len\n",
        "        num_decode_tokens = compressed_metadata.num_decode_tokens\n",
        "PR 71326 nvidia/qsa_indexer.py drop uniform decode_query_len",
    )
    must_replace(
        qi,
        "        # Decode requests occupy the leading rows and share one query length.\n"
        "        if num_decode_tokens:\n"
        "            num_decodes = compressed_metadata.num_decodes\n"
        "            if num_decodes * decode_query_len != num_decode_tokens:\n"
        "                raise ValueError(\"QSA decode rows must form a uniform request batch\")\n"
        "            decode_slice = slice(0, num_decode_tokens)\n"
        "            qsa_select_paged_decode(\n"
        "                q[decode_slice],\n"
        "                compressed_key_cache,\n"
        "                compressed_metadata.block_table[:num_decodes],\n"
        "                visible_blocks[decode_slice],\n"
        "                self.token_topk,\n"
        "                self.compress_ratio,\n"
        "                decode_query_len,\n"
        "                block_indices[decode_slice],\n"
        "                self.topk_backend,\n"
        "            )",
        "        # Decode requests occupy the leading rows.\n"
        "        if num_decode_tokens:\n"
        "            num_decodes = compressed_metadata.num_decodes\n"
        "            decode_slice = slice(0, num_decode_tokens)\n"
        "            qsa_select_paged_decode(\n"
        "                q[decode_slice],\n"
        "                compressed_key_cache,\n"
        "                compressed_metadata.block_table[:num_decodes],\n"
        "                compressed_metadata.query_start_loc[: num_decodes + 1],\n"
        "                visible_blocks[decode_slice],\n"
        "                self.token_topk,\n"
        "                self.compress_ratio,\n"
        "                compressed_metadata.max_decode_query_len,\n"
        "                block_indices[decode_slice],\n"
        "                self.topk_backend,\n"
        "            )",
        "PR 71326 nvidia/qsa_indexer.py ragged decode call",
    )

    # Rebase 2: models/qwen4_exp/nvidia/ops/qsa_indexer.py (preserving PDL in our qwen4 image)
    qop = out / "models/qwen4_exp/nvidia/ops/qsa_indexer.py"
    must_replace(
        qop,
        "def _qsa_mqa_paged_uniform_kernel(\n"
        "    q_ptr,\n"
        "    k_cache_ptr,\n"
        "    page_table_ptr,\n"
        "    visible_blocks_ptr,\n",
        "def _qsa_mqa_paged_decode_kernel(\n"
        "    q_ptr,\n"
        "    k_cache_ptr,\n"
        "    page_table_ptr,\n"
        "    query_start_loc_ptr,\n"
        "    visible_blocks_ptr,\n",
        "PR 71326 ops/qsa_indexer.py kernel signature",
    )
    must_replace(
        qop,
        "    DECODE_QUERY_LEN: tl.constexpr,\n"
        "    BLOCK_N: tl.constexpr,\n"
        "    TILES_PER_PROG: tl.constexpr,\n"
        "    STAGES: tl.constexpr,\n"
        "    launch_pdl: tl.constexpr = False,\n"
        ") -> None:\n"
        "    if launch_pdl:\n"
        "        tl.extra.cuda.gdc_launch_dependents()\n"
        "    NUM_COLUMNS: tl.constexpr = PAGE_TABLE_WIDTH * PAGE_SIZE\n"
        "    DECODE_QUERY_LEN_PADDED: tl.constexpr = triton.next_power_of_2(DECODE_QUERY_LEN)\n"
        "    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)\n"
        "    # tl.dot requires a reduction dimension of at least 16.\n"
        "    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))\n"
        "    request = tl.program_id(0)\n"
        "    tile_start = tl.program_id(1) * TILES_PER_PROG\n"
        "    query_offsets = tl.arange(0, DECODE_QUERY_LEN_PADDED)\n"
        "    valid_query_offsets = query_offsets < DECODE_QUERY_LEN\n"
        "    rows = request * DECODE_QUERY_LEN + query_offsets",
        "    MAX_QUERY_LEN: tl.constexpr,\n"
        "    BLOCK_N: tl.constexpr,\n"
        "    TILES_PER_PROG: tl.constexpr,\n"
        "    STAGES: tl.constexpr,\n"
        "    launch_pdl: tl.constexpr = False,\n"
        ") -> None:\n"
        "    if launch_pdl:\n"
        "        tl.extra.cuda.gdc_launch_dependents()\n"
        "    NUM_COLUMNS: tl.constexpr = PAGE_TABLE_WIDTH * PAGE_SIZE\n"
        "    QUERY_LEN_PADDED: tl.constexpr = triton.next_power_of_2(MAX_QUERY_LEN)\n"
        "    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)\n"
        "    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))\n"
        "    request = tl.program_id(0)\n"
        "    tile_start = tl.program_id(1) * TILES_PER_PROG\n"
        "    query_start = tl.load(query_start_loc_ptr + request)\n"
        "    query_len = tl.load(query_start_loc_ptr + request + 1) - query_start\n"
        "    query_offsets = tl.arange(0, QUERY_LEN_PADDED)\n"
        "    valid_query_offsets = query_offsets < query_len\n"
        "    rows = query_start + query_offsets",
        "PR 71326 ops/qsa_indexer.py kernel query_start_loc",
    )
    must_replace(
        qop,
        "    n = tl.arange(0, DECODE_QUERY_LEN_PADDED * NUM_HEADS_PADDED)\n"
        "    query_offset = n // NUM_HEADS_PADDED\n"
        "    head = n % NUM_HEADS_PADDED\n"
        "    valid_query = (query_offset < DECODE_QUERY_LEN) & (head < NUM_HEADS)\n"
        "    if launch_pdl:\n"
        "        tl.extra.cuda.gdc_wait()\n"
        "    query = tl.load(\n"
        "        q_ptr\n"
        "        + (request * DECODE_QUERY_LEN + query_offset)[None, :] * stride_q_row",
        "    n = tl.arange(0, QUERY_LEN_PADDED * NUM_HEADS_PADDED)\n"
        "    query_offset = n // NUM_HEADS_PADDED\n"
        "    head = n % NUM_HEADS_PADDED\n"
        "    valid_query = (query_offset < query_len) & (head < NUM_HEADS)\n"
        "    if launch_pdl:\n"
        "        tl.extra.cuda.gdc_wait()\n"
        "    query = tl.load(\n"
        "        q_ptr\n"
        "        + (query_start + query_offset)[None, :] * stride_q_row",
        "PR 71326 ops/qsa_indexer.py kernel query load",
    )
    must_replace(
        qop,
        "            (BLOCK_N, DECODE_QUERY_LEN_PADDED, NUM_HEADS_PADDED),",
        "            (BLOCK_N, QUERY_LEN_PADDED, NUM_HEADS_PADDED),",
        "PR 71326 ops/qsa_indexer.py kernel reshape",
    )
    must_replace(
        qop,
        "    for dql in range(1, max_dql + 1):\n"
        "        max_reqs = min(max_num_reqs, max_num_batched_tokens // dql)",
        "    max_reqs = min(max_num_reqs, max_num_batched_tokens)\n"
        "    for dql in range(1, max_dql + 1):",
        "PR 71326 ops/qsa_indexer.py warmup max_reqs",
    )
    must_replace(
        qop,
        "    visible_blocks_ptr = TritonWarmupTensor(torch.int32)\n",
        "    query_start_loc_ptr = TritonWarmupTensor(torch.int32)\n"
        "    visible_blocks_ptr = TritonWarmupTensor(torch.int32)\n",
        "PR 71326 ops/qsa_indexer.py warmup ptr",
    )
    must_replace(
        qop,
        "        _qsa_mqa_paged_uniform_kernel.warmup(\n"
        "            q_ptr,\n"
        "            k_cache_ptr,\n"
        "            page_table_ptr,\n"
        "            visible_blocks_ptr,",
        "        _qsa_mqa_paged_decode_kernel.warmup(\n"
        "            q_ptr,\n"
        "            k_cache_ptr,\n"
        "            page_table_ptr,\n"
        "            query_start_loc_ptr,\n"
        "            visible_blocks_ptr,",
        "PR 71326 ops/qsa_indexer.py warmup call",
    )
    must_replace(
        qop,
        "            DECODE_QUERY_LEN=decode_query_len,",
        "            MAX_QUERY_LEN=decode_query_len,",
        "PR 71326 ops/qsa_indexer.py warmup MAX_QUERY_LEN",
    )
    must_replace(
        qop,
        "def qsa_select_paged_decode(\n"
        "    q: torch.Tensor,\n"
        "    k_cache: torch.Tensor,\n"
        "    page_table: torch.Tensor,\n"
        "    visible_blocks: torch.Tensor,\n"
        "    token_topk: int,\n"
        "    compress_ratio: int,\n"
        "    decode_query_len: int,\n"
        "    block_indices: torch.Tensor,\n"
        "    topk_backend: str = \"auto\",\n"
        ") -> None:",
        "def qsa_select_paged_decode(\n"
        "    q: torch.Tensor,\n"
        "    k_cache: torch.Tensor,\n"
        "    page_table: torch.Tensor,\n"
        "    query_start_loc: torch.Tensor,\n"
        "    visible_blocks: torch.Tensor,\n"
        "    token_topk: int,\n"
        "    compress_ratio: int,\n"
        "    max_query_len: int,\n"
        "    block_indices: torch.Tensor,\n"
        "    topk_backend: str = \"auto\",\n"
        ") -> None:",
        "PR 71326 ops/qsa_indexer.py qsa_select_paged_decode signature",
    )
    must_replace(
        qop,
        "    assert decode_query_len > 0 and q.shape[0] % decode_query_len == 0\n"
        "    assert q.dtype == k_cache.dtype, \"Q and the compressed K cache must match\"\n"
        "    num_requests = q.shape[0] // decode_query_len\n"
        "    assert page_table.shape[0] == num_requests\n"
        "    assert visible_blocks.shape == (q.shape[0],)",
        "    assert max_query_len > 0\n"
        "    assert q.dtype == k_cache.dtype, \"Q and the compressed K cache must match\"\n"
        "    num_requests = page_table.shape[0]\n"
        "    assert query_start_loc.shape == (num_requests + 1,)\n"
        "    assert visible_blocks.shape == (q.shape[0],)",
        "PR 71326 ops/qsa_indexer.py qsa_select_paged_decode asserts",
    )
    must_replace(
        qop,
        "    _qsa_mqa_paged_uniform_kernel[grid](\n"
        "        q,\n"
        "        k_cache,\n"
        "        page_table,\n"
        "        visible_blocks,",
        "    _qsa_mqa_paged_decode_kernel[grid](\n"
        "        q,\n"
        "        k_cache,\n"
        "        page_table,\n"
        "        query_start_loc,\n"
        "        visible_blocks,",
        "PR 71326 ops/qsa_indexer.py qsa_select_paged_decode launch",
    )
    must_replace(
        qop,
        "        DECODE_QUERY_LEN=decode_query_len,",
        "        MAX_QUERY_LEN=max_query_len,",
        "PR 71326 ops/qsa_indexer.py qsa_select_paged_decode MAX_QUERY_LEN",
    )
    print(f"  [OK] vllm#71326 Adaptive Verification ({len(files)} files cleanly applied/rebased)")
    return files


def main() -> None:
    global REF_LULAKIEN, PR_71326_DIFF
    ap = argparse.ArgumentParser(
        description="Build Qwen4-35B-A3B SM86 Wave 2 Turbo v4 overlay cleanly on top of Turbo v3."
    )
    ap.add_argument("--base", required=True, help="Path to built Turbo v3 overlay directory (e.g. /path/to/qwen4-opt-v3)")
    ap.add_argument("--out", required=True, help="Output directory for Turbo v4 overlay (e.g. /path/to/qwen4-opt-v4)")
    ap.add_argument("--lulakien-repo", required=True, help="Path to cloned lulakien/qwen4-35b-a3b-2x3090 repo")
    ap.add_argument("--pr71326-diff", default=None, help="Optional path to vllm#71326 diff (skipped if omitted)")
    args = ap.parse_args()
    REF_LULAKIEN = Path(args.lulakien_repo).resolve() / "patches"
    PR_71326_DIFF = Path(args.pr71326_diff).resolve() if args.pr71326_diff else None

    base = Path(args.base)
    out = Path(args.out)
    if not base.is_dir():
        raise FileNotFoundError(f"Base overlay not found: {base}")
    if out.exists():
        shutil.rmtree(out)
    print(f"[build-v4] Copying {base} -> {out} (read-only copy of v3)...")
    shutil.copytree(base, out, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.bak*"))

    touched: list[Path] = []
    print("[1/9] Verifying SM86 FP8 draft_lm_head fix...")
    touched.extend(ensure_sm86_fp8_lmhead(out))
    print("[2/9] Bundling SM86 Wave 2 kernel helpers...")
    touched.extend(bundle_sm86_helpers(out))
    print("[3/9] Patching low_latency_gemm.py (QWEN4_SKINNY86 + QWEN4_W8)...")
    touched.append(patch_low_latency_gemm(out))
    print("[4/9] Patching hyperconnection.py (QWEN4_HCFUSE)...")
    touched.append(patch_hyperconnection(out))
    print("[5/9] Patching ops/hc.py (vllm#72079 hc_combine_norm v2)...")
    touched.append(patch_hc_combine_norm_72079(out))
    print("[6/9] Patching ops/qsa.py (QWEN4_QSA86)...")
    touched.append(patch_qsa86(out))
    print("[7/9] Patching qwen_gdn_linear_attn.py (QWEN4_GDN86)...")
    touched.append(patch_gdn86(out))
    print("[8/9] Patching moe_runner.py + marlin_moe.py (QWEN4_MOEFAST) & qwen3_dflash2.py (draftw8)...")
    touched.extend(patch_moefast(out))
    touched.append(patch_draftw8_dflash2(out))
    if PR_71326_DIFF is not None:
        print("[9/9] Applying vllm#71326 (Qwen4 Adaptive Verification)...")
        touched.extend(patch_pr71326_adaptive_verify(out))
    else:
        print("[9/9] Skipping vllm#71326 (--pr71326-diff not supplied; rejected on c=1)")

    print(f"[compile] Syntax-checking {len(touched)} patched/added Python files...")
    for fp in touched:
        py_compile.compile(str(fp), doraise=True)
    print(f"[DONE] Qwen4 Turbo v4 overlay built and syntax-verified cleanly at {out}")


if __name__ == "__main__":
    main()
