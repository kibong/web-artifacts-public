#!/usr/bin/env python3
"""Standalone 3-Tier Verification Gate for DeepSeek-V4.1-Flash-1214 on 8x H200.

Zero third-party dependencies for `--tier fast` and `--tier soak` (Python 3 stdlib only).
For `--tier full` GSM8K n=200, reads a local HuggingFace parquet cache (`pyarrow` or
`datasets`) or a local JSONL file (`--gsm8k-jsonl`).

Tiers (`--tier`):
  - fast : (a) 8-prompt Class-A deterministic greedy probe (flushed cache, SHA256 vs baseline),
           (b) 24Q deterministic math (temperature=0.0, thinking-aware parser),
           (c) 8-session x 4-turn concurrent stateful needle+arithmetic recall (~10K ctx, 32/32).
  - full : All of `fast` PLUS:
           (d) 4-session x 4-turn long-context stateful recall (~28K ctx, 16/16),
           (e) GSM8K n=200 accuracy with 95% Wilson confidence interval.
  - soak : Multi-cycle un-flushed concurrent stress test (0 errors, 0 retractions)
           followed immediately by un-flushed 8x4 (32/32) stateful recall.

Examples:
  python3 verify_dsv41_h200.py --url http://127.0.0.1:30000 --tier fast
  python3 verify_dsv41_h200.py --url http://127.0.0.1:30000 --tier fast --baseline-probe verify_fast_b0.json
  python3 verify_dsv41_h200.py --url http://127.0.0.1:30000 --tier full --gsm8k-n 200
  python3 verify_dsv41_h200.py --url http://127.0.0.1:30000 --tier soak --soak-cycles 3
"""

import argparse
import concurrent.futures
import glob
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

NOISE_LINE = (
    "telemetry_event node=h200-00 rank=3 sm_occ=0.96 nvlink_rx=410.2GBs "
    "csa2_lat_us=44.5 indexer_topk=512 mxfp4_moe_us=115.0 kv_pages=256 status=OK\n"
)

PROBE_8: List[Tuple[str, str]] = [
    ("det_arith", "Compute (37 * 29) - 173. Reply with only the final integer."),
    ("det_list", "List the first 7 prime numbers separated by commas, with no extra words."),
    ("det_json", 'Output valid JSON only: {"gpu":"H200","arch":"Hopper","hbm_gb":141}.'),
    ("det_code", "Write a one-line Python function `sq(x)` returning x*x. No explanation."),
    ("det_logic", "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Answer Yes or No."),
    ("det_hex", "Convert decimal 255 to uppercase hexadecimal without 0x prefix."),
    ("det_rev", "Reverse the string 'DEEPSEEK41' exactly. Output only the reversed string."),
    ("det_fact", "What is the capital of Japan? Reply with one word."),
]

MATH_24: List[Tuple[str, str]] = [
    ("Compute 143 * 27 - 861. Give only the final integer.", "3000"),
    ("What is 15% of 640? Give only the final integer.", "96"),
    ("Solve for x: 7x - 19 = 58. Give only the final integer.", "11"),
    ("A rectangle has perimeter 54 and length 16. What is its area? Give only the final integer.", "176"),
    ("Compute 2^11 - 512. Give only the final integer.", "1536"),
    ("What is the sum of the first 25 positive integers? Give only the final integer.", "325"),
    ("Compute 999 * 17. Give only the final integer.", "16983"),
    ("If 3a + 4b = 43 and a = 5, what is b? Give only the final integer.", "7"),
    ("What is the greatest common divisor of 252 and 198? Give only the final integer.", "18"),
    ("Compute 18^2 + 24^2. Give only the final integer.", "900"),
    ("How many minutes are in 13 hours and 45 minutes? Give only the final integer.", "825"),
    ("What is 4567 modulo 13? Give only the final integer.", "4"),
    ("A train travels 210 km in 3.5 hours. What is its average speed in km/h? Give only the final integer.", "60"),
    ("Compute (125 * 16) / 25. Give only the final integer.", "80"),
    ("What is the 12th Fibonacci number (F1=1, F2=1)? Give only the final integer.", "144"),
    ("Solve for x: (x + 14) / 3 = 19. Give only the final integer.", "43"),
    ("Compute 7! / 5!. Give only the final integer.", "42"),
    ("What is the sum of interior angles of a regular octagon in degrees? Give only the final integer.", "1080"),
    ("If a jacket costs $160 after a 20% discount, what was its original price in dollars? Give only the final integer.", "200"),
    ("Compute 31 * 32 - 900. Give only the final integer.", "92"),
    ("How many prime numbers are strictly between 20 and 40? Give only the final integer.", "4"),
    ("What is sqrt(2025)? Give only the final integer.", "45"),
    ("Compute 11^3 - 331. Give only the final integer.", "1000"),
    ("A box holds 18 apples. How many apples are in 14 boxes? Give only the final integer.", "252"),
]


def http_get(url: str, timeout: int = 15) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def flush_cache(url: str) -> bool:
    try:
        req = urllib.request.Request(f"{url.rstrip('/')}/flush_cache", data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=60):
            return True
    except Exception:
        return False


def detect_model(url: str, requested: str) -> str:
    if requested and requested != "auto":
        return requested
    try:
        obj = json.loads(http_get(f"{url.rstrip('/')}/v1/models", timeout=15))
        data = obj.get("data") or []
        if data and data[0].get("id"):
            return str(data[0]["id"])
    except Exception:
        pass
    return "deepseek-ai/DeepSeek-V4.1-Flash-1214"


def scrape_metrics(url: str) -> Dict[str, float]:
    try:
        body = http_get(f"{url.rstrip('/')}/metrics", timeout=10)
    except Exception:
        return {}
    out: Dict[str, float] = {}
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split()[0]
        if name in (
            "sglang:spec_accept_length",
            "sglang:token_usage",
            "sglang:cache_hit_rate",
            "sglang:num_retracted_reqs",
        ):
            try:
                val = float(line.split()[-1])
            except ValueError:
                continue
            k = name.split(":", 1)[1]
            out[k] = out.get(k, 0.0) + val
    return out


def call_chat(
    url: str,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 1024,
    temperature: float = 0.0,
    top_p: float = 1.0,
    timeout: int = 300,
    extra_body: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    if extra_body:
        body.update(extra_body)
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read().decode("utf-8", errors="ignore"))
    dt = time.perf_counter() - t0
    choice = obj["choices"][0]
    msg = choice["message"]
    usage = obj.get("usage") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason", ""),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "latency_s": dt,
    }


def strip_thinking(content: str) -> str:
    """Return final visible answer after </think> if present."""
    if "</think>" in content:
        return content.split("</think>")[-1].strip()
    return content.strip()


def normalize_num(raw: str) -> str:
    s = raw.replace(",", "").strip()
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
        return f"{f:g}"
    except ValueError:
        return s


def extract_final_number(content: str, reasoning: str = "") -> Optional[str]:
    """Thinking-aware numeric answer extractor handling <think>, \\boxed{}, and ####."""
    text = strip_thinking(content) or reasoning.strip()
    if not text:
        return None
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", boxed[-1])
        if nums:
            return normalize_num(nums[-1])
    hashes = re.findall(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", text)
    if hashes:
        return normalize_num(hashes[-1])
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return normalize_num(nums[-1])
    return None


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def make_noise(target_tokens: int, seed: int) -> str:
    parts = []
    cur = 0
    target_chars = int(target_tokens * 3.6)
    i = seed * 1000
    while cur < target_chars:
        line = f"[{i:06d}] " + NOISE_LINE
        parts.append(line)
        cur += len(line)
        i += 1
    return "".join(parts)


# ------------------------- Gate 1: Class-A Greedy Probe -------------------------


def run_greedy_probe(
    url: str,
    model: str,
    max_tokens: int,
    baseline_path: Optional[str],
    extra_body: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    items = []
    h_all = hashlib.sha256()
    for pid, prompt in PROBE_8:
        flush_cache(url)
        r = call_chat(
            url,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.0,
            top_p=1.0,
            extra_body=extra_body,
        )
        combined = r["reasoning"] + "\n<<<CONTENT>>>\n" + r["content"]
        sha = hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16]
        ans_sha = hashlib.sha256(strip_thinking(r["content"]).encode("utf-8")).hexdigest()[:16]
        h_all.update(f"{pid}:{sha}\n".encode("utf-8"))
        items.append(
            {
                "id": pid,
                "sha16": sha,
                "ans_sha16": ans_sha,
                "finish_reason": r["finish_reason"],
                "out_tok": r["completion_tokens"],
                "answer_preview": strip_thinking(r["content"])[:120],
            }
        )
    overall_sha = h_all.hexdigest()[:16]

    baseline_cmp = None
    if baseline_path and os.path.isfile(baseline_path):
        try:
            with open(baseline_path, encoding="utf-8") as fh:
                base_obj = json.load(fh)
            base_probe = base_obj.get("gates", {}).get("greedy_probe", {})
            base_map = {x["id"]: x for x in base_probe.get("items", [])}
            exact_matches = sum(1 for x in items if base_map.get(x["id"], {}).get("sha16") == x["sha16"])
            ans_matches = sum(1 for x in items if base_map.get(x["id"], {}).get("ans_sha16") == x["ans_sha16"])
            baseline_cmp = {
                "baseline_file": baseline_path,
                "exact_matches": exact_matches,
                "answer_matches": ans_matches,
                "total": len(items),
                "bitwise_identical": exact_matches == len(items),
            }
        except Exception as exc:
            baseline_cmp = {"error": str(exc)}

    ok = all(x["out_tok"] > 0 and x["finish_reason"] != "error" for x in items)
    return {
        "pass": ok,
        "overall_sha16": overall_sha,
        "items": items,
        "baseline_compare": baseline_cmp,
    }


# ------------------------- Gate 2: 24Q Deterministic Math -------------------------


def run_math24(
    url: str,
    model: str,
    max_tokens: int,
    conc: int,
    extra_body: Optional[Dict[str, Any]],
    min_pass: int = 23,
) -> Dict[str, Any]:
    def _one(idx_q_a: Tuple[int, str, str]) -> Dict[str, Any]:
        idx, q, gold = idx_q_a
        try:
            r = call_chat(
                url,
                model,
                [{"role": "user", "content": q}],
                max_tokens=max_tokens,
                temperature=0.0,
                top_p=1.0,
                extra_body=extra_body,
            )
            pred = extract_final_number(r["content"], r["reasoning"])
            return {
                "idx": idx,
                "gold": gold,
                "pred": pred,
                "ok": pred == normalize_num(gold),
                "trunc": r["finish_reason"] == "length",
                "out_tok": r["completion_tokens"],
            }
        except Exception as exc:
            return {"idx": idx, "gold": gold, "pred": None, "ok": False, "error": str(exc)}

    t0 = time.perf_counter()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(_one, (i, q, a)) for i, (q, a) in enumerate(MATH_24)]
        for f in concurrent.futures.as_completed(futs):
            rows.append(f.result())
    rows.sort(key=lambda x: x["idx"])
    passed = sum(1 for r in rows if r["ok"])
    truncs = sum(1 for r in rows if r.get("trunc"))
    errs = sum(1 for r in rows if "error" in r)
    return {
        "pass": passed >= min_pass and errs == 0,
        "passed": passed,
        "total": len(MATH_24),
        "min_pass": min_pass,
        "truncations": truncs,
        "errors": errs,
        "wall_s": round(time.perf_counter() - t0, 2),
        "failures": [r for r in rows if not r["ok"]][:10],
    }


# ------------------------- Gate 3: Multi-Turn Stateful Recall -------------------------


def run_multiturn_recall(
    url: str,
    model: str,
    sessions: int,
    ctx_scale: str,
    max_tokens: int,
    extra_body: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """4-turn concurrent needle + stateful arithmetic recall (~10K or ~28K final context)."""
    if ctx_scale == "28k":
        n1a_tok, n1b_tok, turn_tok = 6500, 6500, 4800
    else:
        n1a_tok, n1b_tok, turn_tok = 1800, 1800, 1800

    def _session(sid: int) -> Tuple[int, int, List[str]]:
        code = f"DSV41ALPHA{sid:02d}X{700 + sid * 13}"
        port = str(19400 + sid * 17)
        b0 = 1000 + sid * 50
        add1 = 250 + sid * 10
        sub2 = 120 + sid * 5
        b1 = b0 + add1
        b2 = b1 - sub2
        fails: List[str] = []

        t1 = (
            f"[Session-{sid}-{ctx_scale}-Recall]\n"
            f"{make_noise(n1a_tok, sid * 10 + 1)}\n"
            f"CONFIG_RECORD: PROJECT_CODE={code}, INITIAL_BUDGET={b0}\n"
            f"{make_noise(n1b_tok, sid * 10 + 2)}\n"
            f"Question: What is the exact PROJECT_CODE from CONFIG_RECORD? Reply with only the code."
        )
        msgs = [{"role": "user", "content": t1}]
        r1 = call_chat(url, model, msgs, max_tokens=max_tokens, temperature=0.0, extra_body=extra_body)
        ok1 = code in (strip_thinking(r1["content"]) + "\n" + r1["reasoning"])
        if not ok1:
            fails.append(f"s{sid}.t1 expected {code} got {strip_thinking(r1['content'])[:80]}")
        msgs.append({"role": "assistant", "content": code})

        t2 = (
            f"Tool log turn 2:\n{make_noise(turn_tok, sid * 10 + 3)}\n"
            f"UPDATE_RECORD: ADD_BUDGET={add1}, SERVICE_PORT={port}\n"
            f"Question: Add ADD_BUDGET to INITIAL_BUDGET from Turn 1. Reply with the new budget integer and SERVICE_PORT."
        )
        msgs.append({"role": "user", "content": t2})
        r2 = call_chat(url, model, msgs, max_tokens=max_tokens, temperature=0.0, extra_body=extra_body)
        txt2 = strip_thinking(r2["content"]) + "\n" + r2["reasoning"]
        ok2 = (str(b1) in txt2) and (port in txt2)
        if not ok2:
            fails.append(f"s{sid}.t2 expected {b1}/{port} got {strip_thinking(r2['content'])[:80]}")
        msgs.append({"role": "assistant", "content": f"BUDGET={b1}, SERVICE_PORT={port}"})

        t3 = (
            f"Tool log turn 3:\n{make_noise(turn_tok, sid * 10 + 4)}\n"
            f"DEDUCT_RECORD: SUBTRACT_BUDGET={sub2}\n"
            f"Question: Subtract SUBTRACT_BUDGET from the Turn 2 budget ({b1}), and repeat Turn 1 PROJECT_CODE."
        )
        msgs.append({"role": "user", "content": t3})
        r3 = call_chat(url, model, msgs, max_tokens=max_tokens, temperature=0.0, extra_body=extra_body)
        txt3 = strip_thinking(r3["content"]) + "\n" + r3["reasoning"]
        ok3 = (str(b2) in txt3) and (code in txt3)
        if not ok3:
            fails.append(f"s{sid}.t3 expected {b2}/{code} got {strip_thinking(r3['content'])[:80]}")
        msgs.append({"role": "assistant", "content": f"BUDGET={b2}, PROJECT_CODE={code}"})

        t4 = (
            f"Tool log turn 4:\n{make_noise(turn_tok, sid * 10 + 5)}\n"
            f"Question: Give a final summary containing exact PROJECT_CODE, SERVICE_PORT, and final budget integer."
        )
        msgs.append({"role": "user", "content": t4})
        r4 = call_chat(url, model, msgs, max_tokens=max_tokens, temperature=0.0, extra_body=extra_body)
        txt4 = strip_thinking(r4["content"]) + "\n" + r4["reasoning"]
        ok4 = (code in txt4) and (port in txt4) and (str(b2) in txt4)
        if not ok4:
            fails.append(f"s{sid}.t4 expected {code}/{port}/{b2} got {strip_thinking(r4['content'])[:80]}")

        return sum(int(x) for x in (ok1, ok2, ok3, ok4)), 4, fails

    t0 = time.perf_counter()
    tot_pass = 0
    tot_turns = 0
    all_fails: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=sessions) as ex:
        futs = [ex.submit(_session, sid + 1) for sid in range(sessions)]
        for f in concurrent.futures.as_completed(futs):
            try:
                p, t, fl = f.result()
                tot_pass += p
                tot_turns += t
                all_fails.extend(fl)
            except Exception as exc:
                tot_turns += 4
                all_fails.append(f"exception: {exc}")

    return {
        "pass": tot_pass == tot_turns and tot_turns > 0,
        "ctx_scale": ctx_scale,
        "passed": tot_pass,
        "total": tot_turns,
        "wall_s": round(time.perf_counter() - t0, 2),
        "failures": all_fails[:12],
    }


# ------------------------- Gate 4: GSM8K n=200 -------------------------


def _discover_gsm8k_parquet(explicit_path: str) -> Optional[str]:
    if explicit_path:
        return explicit_path if os.path.isfile(explicit_path) else None
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    globs = [
        os.path.join(hf_home, "hub/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet"),
        os.path.expanduser("~/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet"),
    ]
    for pat in globs:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    return None


def load_gsm8k(n: int, parquet_path: str = "", jsonl_path: str = "") -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    if jsonl_path:
        with open(jsonl_path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                rows.append((obj["question"], obj["answer"]))
                if len(rows) >= n:
                    break
    else:
        pq_file = _discover_gsm8k_parquet(parquet_path)
        if pq_file:
            try:
                import pyarrow.parquet as pq  # type: ignore

                tbl = pq.read_table(pq_file, columns=["question", "answer"])
                rows = list(zip(tbl["question"].to_pylist()[:n], tbl["answer"].to_pylist()[:n]))
            except ImportError as exc:
                raise RuntimeError(
                    f"Found {pq_file}, but pyarrow is not installed. "
                    "Install pyarrow/datasets or pass --gsm8k-jsonl."
                ) from exc
        else:
            try:
                from datasets import load_dataset  # type: ignore

                ds = load_dataset("openai/gsm8k", "main", split=f"test[:{n}]")
                rows = [(r["question"], r["answer"]) for r in ds]
            except Exception as exc:
                raise FileNotFoundError(
                    "Could not find local GSM8K parquet or load via `datasets`. "
                    "Pass --gsm8k-parquet or --gsm8k-jsonl (or set HF_HOME)."
                ) from exc

    parsed: List[Tuple[str, str]] = []
    for q, a in rows[:n]:
        m = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", a)
        gold = normalize_num(m.group(1)) if m else normalize_num(a.strip().split()[-1])
        parsed.append((q, gold))
    return parsed


def run_gsm8k(
    url: str,
    model: str,
    n: int,
    conc: int,
    max_tokens: int,
    extra_body: Optional[Dict[str, Any]],
    parquet_path: str = "",
    jsonl_path: str = "",
) -> Dict[str, Any]:
    items = load_gsm8k(n, parquet_path=parquet_path, jsonl_path=jsonl_path)

    def _eval(idx_q_g: Tuple[int, str, str]) -> Dict[str, Any]:
        idx, q, gold = idx_q_g
        prompt = q + "\nSolve step by step and put your final numeric answer after ####."
        try:
            r = call_chat(
                url,
                model,
                [{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
                top_p=1.0,
                extra_body=extra_body,
            )
            pred = extract_final_number(r["content"], r["reasoning"])
            return {
                "idx": idx,
                "gold": gold,
                "pred": pred,
                "ok": pred == gold,
                "trunc": r["finish_reason"] == "length",
                "out_tok": r["completion_tokens"],
            }
        except Exception as exc:
            return {"idx": idx, "gold": gold, "pred": None, "ok": False, "error": str(exc)}

    t0 = time.perf_counter()
    res = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(_eval, (i, q, g)) for i, (q, g) in enumerate(items)]
        for f in concurrent.futures.as_completed(futs):
            res.append(f.result())
    res.sort(key=lambda x: x["idx"])
    passed = sum(1 for r in res if r["ok"])
    truncs = sum(1 for r in res if r.get("trunc"))
    errs = sum(1 for r in res if "error" in r)
    lo, hi = wilson_ci(passed, len(items))
    acc = (100.0 * passed / len(items)) if items else 0.0
    return {
        "pass": errs == 0 and acc >= 85.0,
        "passed": passed,
        "total": len(items),
        "accuracy_pct": round(acc, 2),
        "wilson_95_ci_pct": [round(lo * 100.0, 2), round(hi * 100.0, 2)],
        "truncations": truncs,
        "errors": errs,
        "wall_s": round(time.perf_counter() - t0, 2),
        "sample_failures": [r for r in res if not r["ok"]][:10],
    }


# ------------------------- Gate 5: Un-flushed Multi-Cycle Soak -------------------------


def run_soak(
    url: str,
    model: str,
    cycles: int,
    conc: int,
    osl: int,
    recall_max_tokens: int,
    extra_body: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Multi-cycle un-flushed concurrent stress followed immediately by 32/32 recall."""
    m0 = scrape_metrics(url)
    cycle_stats = []
    total_errs = 0

    for cyc in range(cycles):
        t0 = time.perf_counter()
        errs = 0
        tot_out = 0

        def _worker(wid: int) -> int:
            msgs = [{"role": "user", "content": make_noise(1500, cyc * 1000 + wid) + "\nGive a brief status summary."}]
            out = 0
            for t in range(4):
                r = call_chat(url, model, msgs, max_tokens=osl, temperature=1.0, top_p=0.95, extra_body=extra_body)
                out += r["completion_tokens"]
                reply = (r["content"] or r["reasoning"] or "OK")[:400]
                msgs.append({"role": "assistant", "content": reply})
                if t < 3:
                    msgs.append(
                        {"role": "user", "content": make_noise(700, cyc * 1000 + wid * 10 + t + 1) + "\nContinue."}
                    )
            return out

        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            futs = [ex.submit(_worker, i) for i in range(conc)]
            for f in concurrent.futures.as_completed(futs):
                try:
                    tot_out += f.result()
                except Exception:
                    errs += 1
        wall = time.perf_counter() - t0
        m_cur = scrape_metrics(url)
        total_errs += errs
        cycle_stats.append(
            {
                "cycle": cyc + 1,
                "wall_s": round(wall, 2),
                "out_tok_s": round(tot_out / max(1e-6, wall), 2),
                "errors": errs,
                "token_usage": round(m_cur.get("token_usage", 0.0), 4),
                "num_retracted_reqs": int(round(m_cur.get("num_retracted_reqs", 0.0))),
            }
        )

    m1 = scrape_metrics(url)
    retr_delta = int(round(max(0.0, m1.get("num_retracted_reqs", 0.0) - m0.get("num_retracted_reqs", 0.0))))
    post_recall = run_multiturn_recall(
        url, model, sessions=8, ctx_scale="10k", max_tokens=recall_max_tokens, extra_body=extra_body
    )
    return {
        "pass": total_errs == 0 and retr_delta == 0 and post_recall["pass"],
        "cycles": cycle_stats,
        "total_errors": total_errs,
        "retracted_delta": retr_delta,
        "post_soak_recall": post_recall,
    }


def render_md(report: Dict[str, Any]) -> str:
    lines = [
        f"# DeepSeek-V4.1-Flash-1214 Verification Report (tier=`{report['tier']}`)",
        "",
        f"- **Overall**: **{'PASS' if report['overall_pass'] else 'FAIL'}**",
        f"- **Model**: `{report['model']}` | **URL**: `{report['url']}` | **Time**: {report['timestamp']}",
        "",
        "| Gate | Status | Details |",
        "|---|---|---|",
    ]
    g = report["gates"]
    if "greedy_probe" in g:
        gp = g["greedy_probe"]
        cmp_s = ""
        if gp.get("baseline_compare") and "exact_matches" in gp["baseline_compare"]:
            bc = gp["baseline_compare"]
            cmp_s = f", vs baseline: exact {bc['exact_matches']}/{bc['total']} ans {bc['answer_matches']}/{bc['total']}"
        lines.append(f"| Class-A Greedy Probe (8) | {'PASS' if gp['pass'] else 'FAIL'} | sha16=`{gp['overall_sha16']}`{cmp_s} |")
    if "math24" in g:
        m = g["math24"]
        lines.append(f"| Math-24 (temp=0) | {'PASS' if m['pass'] else 'FAIL'} | {m['passed']}/{m['total']} (trunc={m['truncations']}, err={m['errors']}, {m['wall_s']}s) |")
    if "recall_10k" in g:
        r = g["recall_10k"]
        lines.append(f"| 10K 4-Turn Recall | {'PASS' if r['pass'] else 'FAIL'} | {r['passed']}/{r['total']} ({r['wall_s']}s) |")
    if "recall_28k" in g:
        r = g["recall_28k"]
        lines.append(f"| 28K 4-Turn Recall | {'PASS' if r['pass'] else 'FAIL'} | {r['passed']}/{r['total']} ({r['wall_s']}s) |")
    if "gsm8k" in g:
        gm = g["gsm8k"]
        lines.append(
            f"| GSM8K (n={gm['total']}) | {'PASS' if gm['pass'] else 'FAIL'} | "
            f"**{gm['accuracy_pct']:.2f}%** ({gm['passed']}/{gm['total']}, 95% CI {gm['wilson_95_ci_pct']}, trunc={gm['truncations']}, err={gm['errors']}) |"
        )
    if "soak" in g:
        sk = g["soak"]
        pr = sk["post_soak_recall"]
        tps = [c["out_tok_s"] for c in sk["cycles"]]
        lines.append(
            f"| Un-flushed Soak ({len(sk['cycles'])} cyc) | {'PASS' if sk['pass'] else 'FAIL'} | "
            f"out/s={tps}, err={sk['total_errors']}, retr={sk['retracted_delta']}, post-recall={pr['passed']}/{pr['total']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Standalone 3-Tier Verification Gate for DeepSeek-V4.1-Flash-1214 on 8x H200"
    )
    ap.add_argument("--url", default="http://127.0.0.1:30000", help="OpenAI-compatible SGLang server URL")
    ap.add_argument("--model", default="auto", help="Model ID (default: auto-detect from /v1/models)")
    ap.add_argument("--tier", choices=["fast", "full", "soak"], default="fast", help="Verification tier to run")
    ap.add_argument("--baseline-probe", default="", help="Path to baseline verify_fast.json for bitwise SHA comparison")
    ap.add_argument("--output-dir", default="./verify_results", help="Directory to save verify_<tier>.json and .md")
    ap.add_argument("--max-tokens", type=int, default=1024, help="Max tokens for math/recall (generous for thinking)")
    ap.add_argument("--probe-max-tokens", type=int, default=256, help="Max tokens per Class-A greedy probe prompt")
    ap.add_argument("--math24-min-pass", type=int, default=23, help="Min passing questions on Math-24 (default: 23/24)")
    ap.add_argument("--gsm8k-n", type=int, default=200, help="Number of GSM8K test problems for --tier full")
    ap.add_argument("--gsm8k-conc", type=int, default=32, help="Concurrency for GSM8K evaluation")
    ap.add_argument("--gsm8k-max-tokens", type=int, default=2048, help="Max tokens per GSM8K problem")
    ap.add_argument("--gsm8k-parquet", default="", help="Optional path to local GSM8K test parquet file")
    ap.add_argument("--gsm8k-jsonl", default="", help="Optional path to local GSM8K JSONL file ({question, answer})")
    ap.add_argument("--soak-cycles", type=int, default=3, help="Number of un-flushed concurrent stress cycles")
    ap.add_argument("--soak-conc", type=int, default=64, help="Concurrent 4-turn sessions per soak cycle")
    ap.add_argument("--soak-osl", type=int, default=256, help="Max tokens per turn during soak stress")
    ap.add_argument("--extra-body", default="", help="Optional JSON dict merged into each chat request body")
    ap.add_argument("--dry-run", action="store_true", help="Print plan without sending requests")
    args = ap.parse_args()

    extra_body = json.loads(args.extra_body) if args.extra_body else None

    if args.dry_run:
        print(f"[dry-run] url={args.url} tier={args.tier} output_dir={args.output_dir}")
        return 0

    model = detect_model(args.url, args.model)
    os.makedirs(args.output_dir, exist_ok=True)
    gates: Dict[str, Any] = {}

    if args.tier in ("fast", "full"):
        print("[verify] Running Class-A 8-prompt deterministic greedy probe...", flush=True)
        gates["greedy_probe"] = run_greedy_probe(
            args.url, model, args.probe_max_tokens, args.baseline_probe or None, extra_body
        )
        print(
            f"[verify] greedy_probe: sha={gates['greedy_probe']['overall_sha16']} pass={gates['greedy_probe']['pass']}",
            flush=True,
        )

        print("[verify] Running 24Q deterministic math...", flush=True)
        gates["math24"] = run_math24(
            args.url, model, args.max_tokens, conc=12, extra_body=extra_body, min_pass=args.math24_min_pass
        )
        print(
            f"[verify] math24: {gates['math24']['passed']}/{gates['math24']['total']} pass={gates['math24']['pass']}",
            flush=True,
        )

        flush_cache(args.url)
        print("[verify] Running 8x4=32 10K concurrent stateful recall...", flush=True)
        gates["recall_10k"] = run_multiturn_recall(
            args.url, model, sessions=8, ctx_scale="10k", max_tokens=args.max_tokens, extra_body=extra_body
        )
        print(
            f"[verify] recall_10k: {gates['recall_10k']['passed']}/{gates['recall_10k']['total']} pass={gates['recall_10k']['pass']}",
            flush=True,
        )

    if args.tier == "full":
        flush_cache(args.url)
        print("[verify] Running 4x4=16 28K long-context recall...", flush=True)
        gates["recall_28k"] = run_multiturn_recall(
            args.url, model, sessions=4, ctx_scale="28k", max_tokens=args.max_tokens, extra_body=extra_body
        )
        print(
            f"[verify] recall_28k: {gates['recall_28k']['passed']}/{gates['recall_28k']['total']} pass={gates['recall_28k']['pass']}",
            flush=True,
        )

        flush_cache(args.url)
        print(f"[verify] Running GSM8K n={args.gsm8k_n} (conc={args.gsm8k_conc})...", flush=True)
        gates["gsm8k"] = run_gsm8k(
            args.url,
            model,
            args.gsm8k_n,
            args.gsm8k_conc,
            args.gsm8k_max_tokens,
            extra_body,
            parquet_path=args.gsm8k_parquet,
            jsonl_path=args.gsm8k_jsonl,
        )
        print(
            f"[verify] gsm8k: {gates['gsm8k']['accuracy_pct']:.2f}% ({gates['gsm8k']['passed']}/{gates['gsm8k']['total']}) "
            f"CI={gates['gsm8k']['wilson_95_ci_pct']}",
            flush=True,
        )

    if args.tier == "soak":
        print(f"[verify] Running un-flushed soak ({args.soak_cycles} cycles, conc={args.soak_conc})...", flush=True)
        gates["soak"] = run_soak(
            args.url, model, args.soak_cycles, args.soak_conc, args.soak_osl, args.max_tokens, extra_body
        )
        print(
            f"[verify] soak: pass={gates['soak']['pass']} retr={gates['soak']['retracted_delta']} err={gates['soak']['total_errors']}",
            flush=True,
        )

    overall_pass = all(v.get("pass", False) for v in gates.values())
    report = {
        "tier": args.tier,
        "url": args.url,
        "model": model,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "overall_pass": overall_pass,
        "gates": gates,
    }
    json_path = os.path.join(args.output_dir, f"verify_{args.tier}.json")
    md_path = os.path.join(args.output_dir, f"verify_{args.tier}.md")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    md = render_md(report)
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md)
    print("\n" + md)
    print(f"[verify] Saved: {json_path} and {md_path}", flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
