# SPDX-License-Identifier: Apache-2.0
"""Exact vocab-parallel local argmax + fused greedy rejection for TP>1 greedy decode.

Eliminates the full-vocab AllGather / All-to-All of target logits (~3.2 MB on
Inkling-2-Mini k=7) when every active request in the step is pure greedy
(temperature == 0.0) without logprobs, grammar bitmasks, logits processors,
penalties, watermarking, draft_logits, or trace replay.

Automatically returns None (falling back to the standard full-vocab sampling path)
whenever any non-greedy or auxiliary feature is active.
Off unless VLLM_GREEDY_LOCAL_ARGMAX=1.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled

logger = init_logger(__name__)

ON = os.environ.get("VLLM_GREEDY_LOCAL_ARGMAX", "0") == "1"


@triton.jit
def _greedy_reject_from_argmax_kernel(
    # [num_reqs, num_speculative_steps + 1] int64
    sampled_ptr,
    sampled_stride,
    # [num_reqs] int32
    num_sampled_ptr,
    # [num_logits] int64
    target_argmax_ptr,
    # [num_logits] int32/int64
    draft_sampled_ptr,
    # [num_reqs + 1] int32
    cu_num_logits_ptr,
):
    req_idx = tl.program_id(0)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1).to(tl.int64)
    num_draft_tokens = end_idx - start_idx - 1
    accepted = tl.zeros((), tl.int64)
    verifying = True
    for i in range(num_draft_tokens):
        logit_idx = start_idx + i
        draft_tok = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        is_valid = draft_tok >= 0
        t_arg = tl.load(target_argmax_ptr + logit_idx).to(tl.int64)
        if verifying:
            ok = is_valid & (t_arg == draft_tok)
            out_tok = tl.where(ok, draft_tok, t_arg)
            tl.store(sampled_ptr + req_idx * sampled_stride + i, out_tok)
            accepted += ok.to(tl.int64)
            verifying = ok
    if accepted == num_draft_tokens:
        bonus_tok = tl.load(
            target_argmax_ptr + start_idx + num_draft_tokens
        ).to(tl.int64)
        tl.store(
            sampled_ptr + req_idx * sampled_stride + num_draft_tokens, bonus_tok
        )
    tl.store(num_sampled_ptr + req_idx, (accepted + 1).to(tl.int32))


def _resolve_head_and_processor(model: Any):
    lang_model = (
        model.get_language_model()
        if hasattr(model, "get_language_model")
        else model
    )
    lm_head = getattr(lang_model, "lm_head", None) or getattr(model, "lm_head", None)
    lp = getattr(lang_model, "logits_processor", None) or getattr(
        model, "logits_processor", None
    )
    if lm_head is None or lp is None:
        return None, None
    if getattr(lp, "logits_as_input", False):
        return None, None
    if getattr(lp, "scale", 1.0) <= 0.0:
        return None, None
    if not hasattr(lm_head, "shard_indices"):
        return None, None
    return lm_head, lp


def can_use_greedy_local_argmax(
    runner: Any,
    input_batch: InputBatch,
    grammar_output: Any,
) -> tuple[Any, Any] | None:
    if not ON:
        return None
    if grammar_output is not None or input_batch.num_reqs == 0:
        return None
    if runner.lora_config is not None:
        return None
    sampler = runner.sampler
    if sampler is None:
        return None
    if sampler.compute_nans or sampler.return_sampling_mask:
        return None
    if sampler.trace_replay_state is not None:
        return None
    idx_np = input_batch.idx_mapping_np
    if sampler.get_logprobs_dims(idx_np) is not None:
        return None
    if np.any(sampler.needs_logits_processing[idx_np]):
        return None
    if not np.all(sampler.sampling_states.temperature.np[idx_np] == 0.0):
        return None
    use_rej = input_batch.num_draft_tokens > 0 and runner.rejection_sampler is not None
    if use_rej:
        rej = runner.rejection_sampler
        spec = runner.speculator
        if spec is None or spec.draft_logits is not None:
            return None
        if (
            rej.watermark_key is not None
            or rej.synthetic_conditional_rates is not None
            or rej.fly_window_size != 0
        ):
            return None
    lm_head, lp = _resolve_head_and_processor(runner.model)
    if lm_head is None or lp is None:
        return None
    return lm_head, lp


def _compute_local_top_tokens(
    lm_head: Any, lp: Any, sample_hidden_states: torch.Tensor
) -> torch.Tensor:
    logits = lp._apply_head(lm_head, sample_hidden_states, None)
    if lp.soft_cap is not None:
        logits.div_(lp.soft_cap).tanh_().mul_(lp.soft_cap)
    if lp.scale != 1.0:
        logits *= lp.scale
    lp._mask_outside_vocab(logits, lm_head)

    # Match _compute_global_target_argmax NaN-safe ordering while keeping BF16 fast.
    local_max_vals, local_max_indices = logits.max(dim=-1)
    vocab_start = lm_head.shard_indices.org_vocab_start_index
    global_indices = local_max_indices + vocab_start
    tp_size = lm_head.tp_size
    if tp_size == 1:
        return global_indices.to(torch.int64)

    vals_f32 = local_max_vals.float()
    local_pair = torch.stack([vals_f32, global_indices.float()], dim=-1)
    gathered = tensor_model_parallel_all_gather(local_pair, dim=-1)
    gathered = gathered.view(sample_hidden_states.shape[0], tp_size, 2)
    g_vals = gathered[:, :, 0]
    g_vals = torch.where(torch.isnan(g_vals), float("-inf"), g_vals)
    max_rank_idx = g_vals.argmax(dim=-1, keepdim=True)
    top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
    return top_tokens.squeeze(-1).to(torch.int64)


def try_greedy_local_argmax_sample(
    runner: Any,
    hidden_states: torch.Tensor,
    input_batch: InputBatch,
    grammar_output: Any,
) -> SamplerOutput | None:
    resolved = can_use_greedy_local_argmax(runner, input_batch, grammar_output)
    if resolved is None:
        return None
    lm_head, lp = resolved
    sample_hidden_states = hidden_states[input_batch.logits_indices]
    if sample_hidden_states.shape[0] == 0:
        return None

    logger.info_once(
        "VLLM_GREEDY_LOCAL_ARGMAX active: vocab-parallel local argmax bypassing "
        "full-vocab AllGather on greedy steps."
    )
    top_tokens = _compute_local_top_tokens(lm_head, lp, sample_hidden_states)

    if input_batch.num_draft_tokens == 0 or runner.rejection_sampler is None:
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(input_batch.num_reqs),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            runner.sampler.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=top_tokens.view(-1, 1),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=None,
        )

    rej = runner.rejection_sampler
    draft_sampled, _ = gather_draft_sampled(
        input_batch.input_ids,
        input_batch.positions,
        input_batch.logits_indices,
        input_batch.expanded_idx_mapping,
        input_batch.expanded_local_pos,
        runner.sampler.req_states.prefill_len.gpu,
    )
    num_reqs = input_batch.num_reqs
    sampled = draft_sampled.new_empty(
        num_reqs, rej.num_speculative_steps + 1, dtype=torch.int64
    )
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
    _greedy_reject_from_argmax_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        top_tokens,
        draft_sampled,
        input_batch.cu_num_logits,
        num_warps=1,
    )
    num_sampled, num_rejected = get_num_sampled_and_rejected(
        num_sampled,
        input_batch.seq_lens,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        runner.sampler.req_states.prefill_len.gpu,
    )
    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
        sampling_mask_tensors=None,
    )
