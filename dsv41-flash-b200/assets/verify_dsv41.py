#!/usr/bin/env python3
"""Zero-dependency standalone verifier & quick benchmark for DeepSeek-V4.1-Flash-1214 (B200 / B300).

Modes:
  --mode smoke    : Wait /v1/models -> check /workers (if router) -> 1 chat -> Prometheus metrics
  --mode accuracy : Concurrent 4-turn multi-turn needle recall (verifies CSA2 FP4 KV + SWA + Engram)
  --mode agent    : Realistic CodingAgent multi-turn benchmark (default 8T, init=8K, delta=1.5K, c=96)
  --mode bulk     : Cold 0%-prefix-hit single-turn throughput benchmark (default 4K->512, c=128)

Pure Python 3 standard library only (zero external packages).
Computes strictly per-cell token-weighted speculative acceptance length via Prometheus counter deltas
(delta sglang:generation_tokens_total / delta sglang:spec_verify_calls_total) across 1 or more
comma-separated --metrics-url backends.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import statistics
import sys
import time
import urllib.error
import urllib.request


def http_get(url: str, timeout: int = 15) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="ignore")


def scrape_counters(metrics_urls: str) -> dict[str, float]:
    """Sum monotonic Prometheus counters & max usage gauges across comma-separated backends."""
    urls = [u.strip().rstrip("/") for u in metrics_urls.split(",") if u.strip()]
    counters = {
        "gen": 0.0,
        "verify": 0.0,
        "prompt": 0.0,
        "cached": 0.0,
        "retracted": 0.0,
        "token_usage_max": 0.0,
    }
    saw_any = False
    for u in urls:
        try:
            body = http_get(f"{u}/metrics", timeout=10)
        except Exception:
            return {}
        saw_any = True
        for line in body.splitlines():
            if not line or line.startswith("#"):
                continue
            metric = line.split("{", 1)[0].split()[0]
            try:
                val = float(line.split()[-1])
            except ValueError:
                continue
            if metric == "sglang:generation_tokens_total":
                counters["gen"] += val
            elif metric == "sglang:spec_verify_calls_total":
                counters["verify"] += val
            elif metric == "sglang:prompt_tokens_total":
                counters["prompt"] += val
            elif metric == "sglang:cached_tokens_total":
                counters["cached"] += val
            elif metric == "sglang:num_retracted_requests_total":
                counters["retracted"] += val
            elif metric == "sglang:token_usage":
                counters["token_usage_max"] = max(counters["token_usage_max"], val)
    return counters if saw_any else {}


def delta_metrics(before: dict[str, float], after: dict[str, float]) -> dict[str, float | None]:
    if not before or not after:
        return {"accept_len": None, "cache_hit": None, "retracted": 0, "token_usage_max": None}
    dg = max(0.0, after["gen"] - before["gen"])
    dv = max(0.0, after["verify"] - before["verify"])
    dp = max(0.0, after["prompt"] - before["prompt"])
    dc = max(0.0, after["cached"] - before["cached"])
    dr = max(0.0, after["retracted"] - before["retracted"])
    return {
        "accept_len": (dg / dv) if (dv > 0 and dg > 0) else None,
        "cache_hit": (dc / dp) if dp > 0 else None,
        "retracted": int(round(dr)),
        "token_usage_max": after.get("token_usage_max"),
    }


def chat_stream(
    url: str,
    model: str,
    messages: list,
    max_tokens: int,
    *,
    temp: float = 1.0,
    top_p: float = 0.95,
    ignore_eos: bool = False,
    thinking_mode: str = "chat",
):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking_mode": thinking_mode, "drop_thinking": False},
    }
    if ignore_eos:
        body["ignore_eos"] = True
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    in_tok = out_tok = 0
    chunks = []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                in_tok = obj["usage"].get("prompt_tokens", in_tok)
                out_tok = obj["usage"].get("completion_tokens", out_tok)
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks.append(delta.get("content") or "")
    e2e = time.perf_counter() - t0
    ttft = ttft if ttft is not None else e2e
    tpot_ms = ((e2e - ttft) / max(1, out_tok - 1)) * 1000.0
    return {
        "in": in_tok,
        "out": out_tok,
        "ttft": ttft,
        "tpot_ms": tpot_ms,
        "e2e": e2e,
        "text": "".join(chunks),
    }


def make_filler(approx_tokens: int, seed: str) -> str:
    chunk = f"[{seed}] csa2_fp4_kv=890B swa=128 mxfp4_moe=384E engram=24h dspark_b5=ok status=pass\n"
    reps = max(1, (approx_tokens * 4) // len(chunk))
    return chunk * reps


def detect_model(url: str, fallback: str) -> str:
    try:
        data = json.loads(http_get(f"{url.rstrip('/')}/v1/models", timeout=5))
        ms = data.get("data") or []
        if ms and ms[0].get("id"):
            return str(ms[0]["id"])
    except Exception:
        pass
    return fallback


def run_smoke(args) -> None:
    print(f"[smoke] Waiting for {args.url}/v1/models ...")
    deadline = time.time() + args.wait_sec
    model = args.model
    while True:
        try:
            body = http_get(f"{args.url.rstrip('/')}/v1/models", timeout=5)
            if "data" in body:
                if not model:
                    model = detect_model(args.url, "deepseek-ai/DeepSeek-V4.1-Flash-1214")
                break
        except Exception:
            pass
        if time.time() > deadline:
            print("[smoke] FAIL: /v1/models timeout", file=sys.stderr)
            sys.exit(1)
        time.sleep(3)
    print(f"[smoke] /v1/models READY (model={model})")

    try:
        w = json.loads(http_get(f"{args.url.rstrip('/')}/workers", timeout=5))
        workers = w.get("workers", [])
        healthy = sum(1 for x in workers if x.get("is_healthy"))
        print(f"[smoke] router /workers: total={len(workers)} healthy={healthy}")
    except Exception:
        print("[smoke] /workers not exposed (direct server mode)")

    m0 = scrape_counters(args.metrics_url)
    r = chat_stream(
        args.url,
        model,
        [{"role": "user", "content": "Reply with exactly: DSV41_READY and compute 17 * 23."}],
        max_tokens=64,
        temp=0.0,
    )
    m1 = scrape_counters(args.metrics_url)
    dm = delta_metrics(m0, m1)
    print(
        f"[smoke] in={r['in']} out={r['out']} ttft={r['ttft']:.3f}s tpot={r['tpot_ms']:.2f}ms "
        f"accept_len={dm['accept_len']} retract={dm['retracted']}"
    )
    print(f"[smoke] reply: {r['text'].strip()[:200]}")


def run_accuracy(args) -> None:
    model = args.model or detect_model(args.url, "deepseek-ai/DeepSeek-V4.1-Flash-1214")
    rng = random.Random(42)
    m0 = scrape_counters(args.metrics_url)

    def one_session(sid: int):
        codes = [f"DSV41-S{sid:02d}-T{t}-{rng.randint(100000, 999999)}" for t in range(4)]
        msgs = [{"role": "system", "content": "You are a precise verifier. Repeat exact KEY_CODE tokens verbatim."}]
        passed = 0
        for t in range(4):
            filler = make_filler(args.turn_tokens, f"s{sid}t{t}")
            if t < 3:
                prompt = f"Log:\n{filler}\nKEY_CODE_{t} = {codes[t]}\nEcho ONLY {codes[t]}."
            else:
                prompt = f"Log:\n{filler}\nKEY_CODE_{t} = {codes[t]}\nReply with BOTH exact tokens: KEY_CODE_0 and KEY_CODE_3."
            msgs.append({"role": "user", "content": prompt})
            r = chat_stream(args.url, model, msgs, max_tokens=192, temp=0.0)
            msgs.append({"role": "assistant", "content": r["text"] or codes[t]})
            if t < 3 and codes[t] in r["text"]:
                passed += 1
            elif t == 3 and codes[0] in r["text"] and codes[3] in r["text"]:
                passed += 1
        return passed, 4

    t0 = time.perf_counter()
    tot_p = tot_a = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.sessions) as ex:
        for p, a in ex.map(one_session, range(args.sessions)):
            tot_p += p
            tot_a += a
    wall = time.perf_counter() - t0
    dm = delta_metrics(m0, scrape_counters(args.metrics_url))
    print(
        f"[accuracy] {tot_p}/{tot_a} multi-turn recalls PASSED in {wall:.2f}s | "
        f"retract={dm['retracted']} | accept_len={dm['accept_len']}"
    )
    if tot_p != tot_a:
        sys.exit(1)


def run_agent(args) -> None:
    model = args.model or detect_model(args.url, "deepseek-ai/DeepSeek-V4.1-Flash-1214")
    chat_stream(args.url, model, [{"role": "user", "content": "Hi"}], max_tokens=8, temp=0.0)
    m0 = scrape_counters(args.metrics_url)
    t0 = time.perf_counter()

    def one_session(sid: int):
        time.sleep((sid % 16) * 0.05)
        msgs = [{"role": "system", "content": "You are an autonomous GPU systems engineering agent."}]
        out = []
        for t in range(args.turns):
            tok_n = args.init_tok if t == 0 else args.delta_tok
            prompt = make_filler(tok_n, f"agent-{sid}-{t}-{time.time_ns()}") + f"\nTurn {t+1}: summarize next step."
            msgs.append({"role": "user", "content": prompt})
            r = chat_stream(args.url, model, msgs, max_tokens=args.osl, temp=1.0, top_p=0.95, ignore_eos=True)
            msgs.append({"role": "assistant", "content": r["text"] or "Done."})
            out.append(r)
        return out

    all_res, errs = [], 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.conc) as ex:
        futs = [ex.submit(one_session, i) for i in range(args.conc)]
        for f in concurrent.futures.as_completed(futs):
            try:
                all_res.extend(f.result())
            except Exception as e:
                errs += 1
                print("ERR:", e, file=sys.stderr)
    wall = time.perf_counter() - t0
    dm = delta_metrics(m0, scrape_counters(args.metrics_url))
    tot_out = sum(r["out"] for r in all_res)
    out_tps = tot_out / max(wall, 1e-6)
    ttfts = sorted(r["ttft"] for r in all_res)
    tpots = sorted(r["tpot_ms"] for r in all_res)
    p50 = lambda xs: xs[len(xs) // 2] if xs else 0.0
    p95 = lambda xs: xs[min(len(xs) - 1, int(len(xs) * 0.95))] if xs else 0.0
    print(
        f"[Agent {args.turns}T init={args.init_tok} delta={args.delta_tok} osl={args.osl} c={args.conc}] "
        f"turns={len(all_res)}/{args.conc * args.turns} err={errs} retr={dm['retracted']} wall={wall:.2f}s | "
        f"OUT={out_tps:,.1f} tok/s ({out_tps / args.gpus:.1f}/GPU) | "
        f"TTFT p50={p50(ttfts):.2f}s p95={p95(ttfts):.2f}s | TPOT p50={p50(tpots):.1f}ms | "
        f"accept_len={dm['accept_len']} | hit={dm['cache_hit']}"
    )


def run_bulk(args) -> None:
    model = args.model or detect_model(args.url, "deepseek-ai/DeepSeek-V4.1-Flash-1214")
    chat_stream(args.url, model, [{"role": "user", "content": "Hi"}], max_tokens=8, temp=0.0)
    m0 = scrape_counters(args.metrics_url)
    n = args.num_reqs or args.conc
    t0 = time.perf_counter()
    ok, errs = [], 0

    def one(i: int):
        p = make_filler(args.isl, f"bulk-{i}-{time.time_ns()}") + "\nAnalyze the bottlenecks."
        return chat_stream(args.url, model, [{"role": "user", "content": p}], max_tokens=args.osl, temp=1.0, top_p=0.95, ignore_eos=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.conc) as ex:
        futs = [ex.submit(one, i) for i in range(n)]
        for f in concurrent.futures.as_completed(futs):
            try:
                ok.append(f.result())
            except Exception as e:
                errs += 1
                print("ERR:", e, file=sys.stderr)
    wall = time.perf_counter() - t0
    dm = delta_metrics(m0, scrape_counters(args.metrics_url))
    out_tps = sum(r["out"] for r in ok) / max(wall, 1e-6)
    print(
        f"[Bulk {args.isl}->{args.osl} c={args.conc}] ok={len(ok)}/{n} err={errs} retr={dm['retracted']} wall={wall:.2f}s | "
        f"OUT={out_tps:,.1f} tok/s ({out_tps / args.gpus:.1f}/GPU) | "
        f"TTFT_p50={statistics.median(r['ttft'] for r in ok) if ok else 0:.3f}s | "
        f"TPOT_p50={statistics.median(r['tpot_ms'] for r in ok) if ok else 0:.2f}ms | "
        f"accept_len={dm['accept_len']}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone DeepSeek-V4.1-Flash-1214 Verifier")
    ap.add_argument("--mode", choices=["smoke", "accuracy", "agent", "bulk"], default="smoke")
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--metrics-url", default="", help="Comma-separated backend URL(s) for /metrics")
    ap.add_argument("--model", default="")
    ap.add_argument("--wait-sec", type=int, default=600)
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--turn-tokens", type=int, default=3000)
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--init-tok", type=int, default=8192)
    ap.add_argument("--delta-tok", type=int, default=1536)
    ap.add_argument("--isl", type=int, default=4096)
    ap.add_argument("--osl", type=int, default=512)
    ap.add_argument("--conc", type=int, default=128)
    ap.add_argument("--num-reqs", type=int, default=0)
    ap.add_argument("--gpus", type=int, default=8)
    args = ap.parse_args()
    if not args.metrics_url:
        args.metrics_url = args.url
    {"smoke": run_smoke, "accuracy": run_accuracy, "agent": run_agent, "bulk": run_bulk}[args.mode](args)


if __name__ == "__main__":
    main()
