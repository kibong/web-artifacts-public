#!/usr/bin/env python3
"""Zero-dependency Kimi-K3.1-Pro 2-Node 16x B200 v9 verification & Agentic benchmark.

Modes:
  --mode smoke    : Wait /v1/models (router) -> check 2 DP workers -> 1 chat -> Prometheus metrics
  --mode accuracy : 4-turn multi-turn needle recall across N concurrent sessions (32/32 or 30K 16/16)
  --mode agent    : Realistic CodingAgent multi-turn benchmark (default 8T, c=48/96/160, 16 GPUs)
  --mode bulk     : Single-turn worst-case (0% prefix hit) throughput benchmark
"""
import argparse
import concurrent.futures
import json
import random
import statistics
import sys
import time
import urllib.error
import urllib.request


def http_get(url: str, timeout: int = 15) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="ignore")


def chat_stream(
    url: str,
    model: str,
    messages: list,
    max_tokens: int,
    temp: float = 1.0,
    top_p: float = 0.95,
    ignore_eos: bool = False,
):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        body["ignore_eos"] = True
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=payload,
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


def parse_metrics(metrics_url: str) -> dict:
    """Aggregate Prometheus metrics across DP0/DP1 labels from SGLang backend."""
    sums = {}
    counts = {}
    try:
        body = http_get(f"{metrics_url.rstrip('/')}/metrics", timeout=10)
    except Exception:
        return {}
    avg_keys = {"sglang:spec_accept_length", "sglang:token_usage", "sglang:mamba_usage", "sglang:cache_hit_rate"}
    sum_keys = {"sglang:num_retracted_reqs", "sglang:gen_throughput"}
    for line in body.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        metric_name = line.split("{", 1)[0].split()[0]
        if metric_name not in avg_keys and metric_name not in sum_keys:
            continue
        try:
            v = float(line.split()[-1])
        except ValueError:
            continue
        sums[metric_name] = sums.get(metric_name, 0.0) + v
        counts[metric_name] = counts.get(metric_name, 0) + 1
    out = {}
    for k, total in sums.items():
        out[k] = (total / counts[k]) if k in avg_keys else total
    return out


def make_filler(approx_tokens: int, seed: str) -> str:
    chunk = f"[{seed}] dp=2 ep=16 dcp=8 kv_pages=64 mamba_slot=ok accept_len=2.65 status=pass\n"
    reps = max(1, (approx_tokens * 4) // len(chunk))
    return chunk * reps


def run_smoke(args):
    print(f"[smoke] Waiting for {args.url}/v1/models (model={args.model}) ...")
    deadline = time.time() + args.wait_sec
    while True:
        try:
            body = http_get(f"{args.url.rstrip('/')}/v1/models", timeout=5)
            if "Kimi-K3.1" in body:
                break
        except Exception:
            pass
        if time.time() > deadline:
            print("[smoke] FAIL: /v1/models timeout", file=sys.stderr)
            sys.exit(1)
        time.sleep(3)
    print("[smoke] /v1/models READY")

    # Optional sglang-router /workers check (verifies both DP0 and DP1 are healthy)
    try:
        w = json.loads(http_get(f"{args.url.rstrip('/')}/workers", timeout=5))
        workers = w.get("workers", [])
        healthy = sum(1 for x in workers if x.get("is_healthy"))
        print(f"[smoke] router /workers: total={len(workers)} healthy={healthy}")
        if len(workers) == 2 and healthy < 2:
            print("[smoke] WARN: not all DP2 workers are healthy!", file=sys.stderr)
    except Exception:
        print("[smoke] /workers not exposed (direct SGLang server mode)")

    r = chat_stream(
        args.url,
        args.model,
        [{"role": "user", "content": "Reply with exactly: B200_V9_READY and one sentence about DP2 prefix caching."}],
        max_tokens=96,
        temp=0.0,
    )
    m = parse_metrics(args.metrics_url)
    print(f"[smoke] in={r['in']} out={r['out']} ttft={r['ttft']:.3f}s tpot={r['tpot_ms']:.2f}ms")
    print(f"[smoke] reply: {r['text'].strip()[:200]}")
    print(f"[smoke] metrics ({args.metrics_url}): {json.dumps(m)}")
    if m.get("sglang:num_retracted_reqs", 0) > 0:
        print("[smoke] WARN: num_retracted_reqs > 0!", file=sys.stderr)


def run_accuracy(args):
    rng = random.Random(42)
    n_sess = args.sessions
    turns = 4

    def one_session(sid: int):
        msgs = [{"role": "system", "content": "You are a precise code assistant. Remember every KEY_CODE exactly and repeat it verbatim when asked."}]
        passed = 0
        for t in range(turns):
            code = f"K31-B200-{sid:02d}-T{t}-{rng.randint(100000, 999999)}"
            filler = make_filler(args.turn_tokens, f"s{sid}t{t}")
            msgs.append({
                "role": "user",
                "content": f"Log excerpt:\n{filler}\nIMPORTANT KEY_CODE_{t} = {code}\nConfirm receipt by echoing ONLY the exact token {code}.",
            })
            r = chat_stream(args.url, args.model, msgs, max_tokens=192, temp=0.0)
            msgs.append({"role": "assistant", "content": r["text"] or code})
            if code in r["text"]:
                passed += 1
        return passed, turns

    t0 = time.perf_counter()
    tot_pass = tot_all = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_sess) as ex:
        for p, a in ex.map(one_session, range(n_sess)):
            tot_pass += p
            tot_all += a
    wall = time.perf_counter() - t0
    m = parse_metrics(args.metrics_url)
    print(
        f"[accuracy] {tot_pass}/{tot_all} multi-turn recalls PASSED in {wall:.2f}s | "
        f"retract={int(m.get('sglang:num_retracted_reqs', 0))} | "
        f"accept_len={m.get('sglang:spec_accept_length', 0):.2f}"
    )
    if tot_pass != tot_all:
        sys.exit(1)


def run_agent(args):
    chat_stream(args.url, args.model, [{"role": "user", "content": "Hi"}], max_tokens=8, temp=0.0)
    m_before = parse_metrics(args.metrics_url)
    t_start = time.perf_counter()

    def one_session(sid: int):
        time.sleep((sid % 16) * 0.05)
        msgs = [{"role": "system", "content": "You are an autonomous software engineering agent."}]
        res = []
        for t in range(args.turns):
            tok_n = args.init_tok if t == 0 else args.delta_tok
            prompt = make_filler(tok_n, f"agent-{sid}-{t}-{time.time_ns()}") + f"\nTurn {t+1}: provide the next patch step."
            msgs.append({"role": "user", "content": prompt})
            r = chat_stream(args.url, args.model, msgs, max_tokens=args.osl, temp=1.0, top_p=0.95, ignore_eos=True)
            msgs.append({"role": "assistant", "content": r["text"] or "Applied step."})
            res.append(r)
        return res

    all_res, errs = [], 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.conc) as ex:
        futs = [ex.submit(one_session, i) for i in range(args.conc)]
        for f in concurrent.futures.as_completed(futs):
            try:
                all_res.extend(f.result())
            except Exception as e:
                errs += 1
                print("ERR:", e, file=sys.stderr)

    wall = time.perf_counter() - t_start
    m_after = parse_metrics(args.metrics_url)
    tot_out = sum(r["out"] for r in all_res)
    tot_in = sum(r["in"] for r in all_res)
    out_tps = tot_out / wall
    ttfts = sorted(r["ttft"] for r in all_res)
    tpots = sorted(r["tpot_ms"] for r in all_res)
    p50 = lambda xs: xs[len(xs) // 2] if xs else 0.0
    p95 = lambda xs: xs[min(len(xs) - 1, int(len(xs) * 0.95))] if xs else 0.0
    retr = int(m_after.get("sglang:num_retracted_reqs", 0) - m_before.get("sglang:num_retracted_reqs", 0))
    print(
        f"[Agent {args.turns}T init={args.init_tok} delta={args.delta_tok} osl={args.osl} c={args.conc}] "
        f"turns={len(all_res)}/{args.conc * args.turns} err={errs} retr={retr} wall={wall:.2f}s | "
        f"OUT={out_tps:,.1f} tok/s ({out_tps / args.gpus:.1f}/GPU) | TOT={(tot_in + tot_out)/wall:,.1f} tok/s | "
        f"TTFT p50={p50(ttfts):.2f}s p95={p95(ttfts):.2f}s | TPOT p50={p50(tpots):.1f}ms | "
        f"accept_len={m_after.get('sglang:spec_accept_length', 0):.2f}"
    )


def run_bulk(args):
    chat_stream(args.url, args.model, [{"role": "user", "content": "Hi"}], max_tokens=8, temp=0.0)
    n = args.num_reqs or args.conc
    t_start = time.perf_counter()
    ok, errs = [], 0

    def one(i: int):
        p = make_filler(args.isl, f"bulk-{i}-{time.time_ns()}") + "\nSummarize the bottlenecks."
        return chat_stream(args.url, args.model, [{"role": "user", "content": p}], max_tokens=args.osl, temp=1.0, top_p=0.95, ignore_eos=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.conc) as ex:
        futs = [ex.submit(one, i) for i in range(n)]
        for f in concurrent.futures.as_completed(futs):
            try:
                ok.append(f.result())
            except Exception as e:
                errs += 1
                print("ERR:", e, file=sys.stderr)
    wall = time.perf_counter() - t_start
    tot_out = sum(r["out"] for r in ok)
    tot_in = sum(r["in"] for r in ok)
    out_tps = tot_out / wall
    print(
        f"[Bulk {args.isl}->{args.osl} c={args.conc}] ok={len(ok)}/{n} err={errs} wall={wall:.2f}s | "
        f"OUT={out_tps:,.1f} tok/s ({out_tps / args.gpus:.1f}/GPU) | TOT={(tot_in + tot_out)/wall:,.1f} tok/s | "
        f"TTFT_p50={statistics.median(r['ttft'] for r in ok):.3f}s | TPOT_p50={statistics.median(r['tpot_ms'] for r in ok):.2f}ms"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "accuracy", "agent", "bulk"], default="smoke")
    ap.add_argument("--url", default="http://127.0.0.1:30000", help="Router or server base URL")
    ap.add_argument("--metrics-url", default="http://127.0.0.1:30001", help="SGLang backend URL for /metrics")
    ap.add_argument("--model", default="moonshotai/Kimi-K3.1-Pro")
    ap.add_argument("--wait-sec", type=int, default=600)
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--turn-tokens", type=int, default=2048)
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--init-tok", type=int, default=8192)
    ap.add_argument("--delta-tok", type=int, default=1536)
    ap.add_argument("--isl", type=int, default=6144)
    ap.add_argument("--osl", type=int, default=512)
    ap.add_argument("--conc", type=int, default=96)
    ap.add_argument("--num-reqs", type=int, default=0)
    ap.add_argument("--gpus", type=int, default=16)
    args = ap.parse_args()

    {"smoke": run_smoke, "accuracy": run_accuracy, "agent": run_agent, "bulk": run_bulk}[args.mode](args)


if __name__ == "__main__":
    main()
