# SPDX-License-Identifier: Apache-2.0
# Per-step CPU/GPU boundary timing (off unless VLLM_MEOW_STEP_TIMING=<dir>).
import collections, json, os, time, torch

_DIR = os.environ.get("VLLM_MEOW_STEP_TIMING", "")


class _MeowStepTiming:
    def __init__(self) -> None:
        self.on = bool(_DIR)
        self.cur = None
        self.buf = []
        self.pending = collections.deque()
        self.prev_draft_ev = None
        self.prev_st_exit = None
        self.step = 0
        self.path = None

    def _path(self) -> str:
        if self.path is None:
            r = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            os.makedirs(_DIR, exist_ok=True)
            self.path = os.path.join(_DIR, f"rank{r}_{os.getpid()}.jsonl")
        return self.path

    def begin(self) -> None:
        if not self.on:
            return
        t = time.perf_counter_ns()
        self.cur = {"step": self.step, "em0": t}
        if self.prev_st_exit is not None:
            self.cur["gap_prev_st1_us"] = (t - self.prev_st_exit) / 1e3
        self.step += 1

    def mark(self, key: str) -> None:
        if self.cur is not None and key not in self.cur:
            self.cur[key] = time.perf_counter_ns()

    def info(self, **kw) -> None:
        if self.cur is not None:
            self.cur.update(kw)

    def gpu_fwd(self) -> None:
        if self.cur is None:
            return
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self.cur["_ev_fwd"] = ev
        self.cur["_ev_prev"] = self.prev_draft_ev

    def draft_end(self) -> None:
        if self.cur is None:
            return
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        t = time.perf_counter_ns()
        self.cur["st1"] = t
        self.prev_draft_ev = ev
        self.prev_st_exit = t
        self.pending.append(self.cur)
        self.cur = None
        self._resolve()

    def _resolve(self) -> None:
        while self.pending:
            r = self.pending[0]
            ev, prev = r.get("_ev_fwd"), r.get("_ev_prev")
            if ev is not None and not ev.query():
                break
            self.pending.popleft()
            out = {}
            t0 = r["em0"]
            for k, v in r.items():
                if k.startswith("_"):
                    continue
                if k in ("step", "em0") or not isinstance(v, int) or k in ("num_reqs", "num_tokens"):
                    out[k] = v
                else:
                    out[k] = round((v - t0) / 1e3, 1)
            out["em0"] = t0
            if ev is not None and prev is not None and prev.query():
                out["gpu_draft_end_to_fwd_us"] = round(prev.elapsed_time(ev) * 1e3, 1)
            self.buf.append(json.dumps(out))
        if len(self.buf) >= 32:
            with open(self._path(), "a") as f:
                f.write("\n".join(self.buf) + "\n")
            self.buf = []


T = _MeowStepTiming()
