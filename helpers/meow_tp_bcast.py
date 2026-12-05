# SPDX-License-Identifier: Apache-2.0
# E058: TP ranks use TP rank 0's draft tokens and sampler results.
# Switch: VLLM_MEOW_TP_SAMPLE_BCAST=1.
import os
import torch

ON = os.environ.get("VLLM_MEOW_TP_SAMPLE_BCAST", "0") == "1"


class Counters:
    def __init__(self):
        self.t = None
        self.steps = 0

    def add(self, device, i, rows):
        if self.t is None:
            self.t = torch.zeros(4, dtype=torch.int64, device=device)
        if rows.numel():
            self.t[i] += rows.any().to(torch.int64)
            self.t[i + 1] += rows.to(torch.int64).sum()

    def values(self):
        return [0, 0, 0, 0] if self.t is None else self.t.tolist()


def bcast_drafts(tp, draft_tokens, cnt):
    if tp.world_size == 1:
        return draft_tokens
    buf = draft_tokens if draft_tokens.is_contiguous() else draft_tokens.contiguous()
    own = buf.clone() if tp.rank_in_group != 0 else None
    tp.broadcast(buf, src=0)
    if own is not None:
        cnt.add(buf.device, 2, (own != buf).reshape(buf.shape[0], -1).any(dim=1))
    if buf is not draft_tokens:
        draft_tokens.copy_(buf)
    return draft_tokens


def bcast_sampler(tp, so, cnt):
    if tp.world_size == 1:
        return
    st, ns, nr = so.sampled_token_ids, so.num_sampled, so.num_rejected
    st2 = st.reshape(st.shape[0], -1)
    a, w = st2.shape
    n, r, q = a * w, ns.numel(), nr.numel()
    buf = torch.cat([st2.reshape(-1).to(torch.int64), ns.reshape(-1).to(torch.int64),
                     nr.reshape(-1).to(torch.int64)])
    own = buf.clone() if tp.rank_in_group != 0 else None
    tp.broadcast(buf, src=0)
    if own is not None:
        k = min(a, r)
        ns_own, ns_b = own[n:n + k], buf[n:n + k]
        ar = torch.arange(w, device=buf.device)[None, :]
        valid = ar < torch.maximum(ns_own, ns_b)[:, None]
        row = ((own[:n].view(a, w)[:k] != buf[:n].view(a, w)[:k]) & valid).any(dim=1) | (ns_own != ns_b)
        if q >= k:
            row = row | (own[n + r:n + r + k] != buf[n + r:n + r + k])
        cnt.add(buf.device, 0, row)
        cnt.steps += 1
    st.copy_(buf[:n].view_as(st).to(st.dtype))
    ns.copy_(buf[n:n + r].view_as(ns).to(ns.dtype))
    nr.copy_(buf[n + r:].view_as(nr).to(nr.dtype))
