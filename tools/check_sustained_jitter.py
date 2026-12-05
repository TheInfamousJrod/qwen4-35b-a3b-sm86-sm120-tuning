#!/usr/bin/env python3
"""Check sustained vLLM steps/s jitter across 8x384-token greedy decodes to detect silent GDDR7 ECC retries."""
import argparse
import json
import statistics
import subprocess
import time
import urllib.request
import uuid


def get_drafts(base: str) -> tuple[float, float]:
    t = urllib.request.urlopen(f"{base}/metrics", timeout=10).read().decode()
    d, a = 0.0, 0.0
    for line in t.splitlines():
        if line.startswith("vllm:spec_decode_num_drafts_total") and not line.startswith("#"):
            d += float(line.rsplit(" ", 1)[-1])
        elif line.startswith("vllm:spec_decode_num_accepted_tokens_total") and not line.startswith("#"):
            a += float(line.rsplit(" ", 1)[-1])
    return d, a


def gpu_snap() -> str:
    r = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=temperature.gpu,power.draw,clocks.gr,clocks.mem",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return r.stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="Sustained vLLM steps/s jitter check for ECC-clean OC validation.")
    ap.add_argument("--url", default="http://127.0.0.1:8014", help="Base URL of live vLLM server")
    ap.add_argument("--model", default="RadixArk/Qwen4-35B-A3B-NVFP4", help="Served model name")
    ap.add_argument("--runs", type=int, default=8, help="Number of consecutive greedy decodes (default: 8)")
    ap.add_argument("--max-tokens", type=int, default=384, help="Tokens per decode run (default: 384)")
    args = ap.parse_args()

    base = args.url.rstrip("/")

    # Warmup
    urllib.request.urlopen(
        urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": "Say OK."}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        ),
        timeout=60,
    ).read()

    steps_list, tps_list, al_list = [], [], []
    for i in range(args.runs):
        d0, a0 = get_drafts(base)
        body = json.dumps(
            {
                "model": args.model,
                "messages": [
                    {
                        "role": "user",
                        "content": f"[iter-{i}-{uuid.uuid4().hex[:6]}] Implement a complete AVL balanced binary search tree in Python with insert, delete, rotations, and height balancing.",
                    }
                ],
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        ).encode()
        t0 = time.perf_counter()
        tf = None
        ctok = 0
        with urllib.request.urlopen(
            urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            ),
            timeout=120,
        ) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data: "):
                    continue
                p = line[6:]
                if p == "[DONE]":
                    break
                o = json.loads(p)
                if o.get("usage"):
                    ctok = o["usage"].get("completion_tokens", ctok)
                ch = o.get("choices") or []
                if ch and tf is None:
                    dl = ch[0].get("delta") or {}
                    if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                        tf = time.perf_counter()
        t1 = time.perf_counter()
        d1, a1 = get_drafts(base)
        dr = max(1.0, d1 - d0)
        ac = a1 - a0
        gen_s = max(1e-6, t1 - (tf or t0))
        st_s = dr / gen_s
        tps = (ctok - 1) / gen_s
        al = 1.0 + ac / dr
        steps_list.append(st_s)
        tps_list.append(tps)
        al_list.append(al)
        print(
            f"  run {i + 1}/{args.runs}: {st_s:6.2f} st/s ({1000 / st_s:5.2f} ms/step) | {tps:6.1f} tok/s | AL={al:.2f} | gpu={gpu_snap()}",
            flush=True,
        )

    med_st = statistics.median(steps_list)
    spread = max(steps_list) - min(steps_list)
    pct = 100.0 * spread / med_st if med_st else 0.0
    print(
        f"SUMMARY: median={med_st:.2f} st/s ({1000 / med_st:.2f} ms/step), "
        f"min..max={min(steps_list):.2f}..{max(steps_list):.2f} (spread={spread:.2f} st/s / {pct:.2f}%), "
        f"med_tok_s={statistics.median(tps_list):.1f}, med_AL={statistics.median(al_list):.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
