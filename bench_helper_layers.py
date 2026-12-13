#!/usr/bin/env python3
"""
Minimal layer-sweep + latency harness for an oMLX CUDA prefill helper.

Sweeps `prefill_helper_layers` over a list, sends a long prompt for each, and
records TTFT / prefill / decode from the server's `usage` field.

Usage:
    python3 bench_helper_layers.py --base-url http://HOST:8000 \
        --model <model-id> --prompt-tokens 130000 --layers 10 11 12

Notes:
  * Reads the oMLX admin API key from ~/.omlx/settings.json (same host), or pass --api-key.
  * Uses a DISTINCT random prompt per layer count so prefix caching cannot skew results
    (verify `cached_tokens == 0` in the output).
  * Run it detached (`nohup ... &`) if the model also serves an interactive session —
    a long prefill saturates the engine for its duration.
  * ⚠️ Do NOT sweep to a layer count that OOMs the helper without being prepared to
    `docker restart omlx-helper` and reset the layer count to a safe value afterwards.
"""
import argparse
import json
import os
import random
import time
import urllib.request

VOCAB = (
    "the of and a to in is you that it he was for on are as with his they i at be this "
    "have from or one had by word but not what all were we when your can said there use an "
    "each which she do how their if will up other about out many then them these so some her "
    "would make like him into time has look two more write go see number no way could people "
    "my than first water been call who oil its now find long down day did get come made may "
    "part over new sound take only little work know place year live me back give most very "
    "after thing our just name good sentence man think say great where help through much "
    "before line right too means old any same tell boy follow came want show also around form "
    "three small set put end does another well large must big even such because turn here why "
    "asked went men read need land different home us move try kind hand picture again change "
    "off play spell air away animal house point page letter mother answer found study still "
    "learn should america world"
).split()


def load_key(args):
    if args.api_key:
        return args.api_key
    path = os.path.expanduser("~/.omlx/settings.json")
    with open(path) as f:
        return json.load(f)["auth"]["api_key"]


def req(base, key, path, method="GET", data=None, timeout=900):
    r = urllib.request.Request(
        base + path,
        method=method,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        data=json.dumps(data).encode() if data is not None else None,
    )
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read().decode())


def make_prompt(seed, approx_tokens):
    # ~5 chars/token for this vocab; over-shoot slightly and let usage report the truth.
    target_chars = approx_tokens * 5
    rng = random.Random(seed)
    parts, n = [], 0
    while n < target_chars:
        w = VOCAB[rng.randrange(len(VOCAB))]
        parts.append(w)
        n += len(w) + 1
    return " ".join(parts)


def wait_helper_ready(base, key, model, want, tries=90):
    st = {}
    for _ in range(tries):
        try:
            st = req(base, key, f"/admin/api/prefill-helper/models/{model}", timeout=20)
        except Exception:
            time.sleep(2)
            continue
        if st.get("state") in ("ready", "working") and st.get("held") == want:
            return st
        time.sleep(2)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[10, 11, 12])
    ap.add_argument("--prompt-tokens", type=int, default=130000)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()

    key = load_key(args)
    results = []
    for i, n in enumerate(args.layers):
        rec = {"layers": n}
        try:
            req(args.base_url, key, f"/admin/api/models/{args.model}/settings",
                "PUT", {"prefill_helper_layers": n}, timeout=30)
        except Exception as e:
            rec["set_err"] = str(e)

        st = wait_helper_ready(args.base_url, key, args.model, n)
        rec["helper_state"] = st.get("state")
        rec["helper_held"] = st.get("held")
        if st.get("state") not in ("ready", "working"):
            rec["error"] = f"helper not ready: {st.get('reason')}"
            results.append(rec)
            print(json.dumps(rec), flush=True)
            continue

        prompt = make_prompt(1000 + n, args.prompt_tokens)  # distinct per layer count
        body = {"model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": args.max_new, "temperature": 0}
        t0 = time.time()
        try:
            resp = req(args.base_url, key, "/v1/chat/completions", "POST", body, timeout=900)
            u = resp.get("usage", {})
            rec.update({
                "prompt_tokens": u.get("prompt_tokens"),
                "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "ttft_s": u.get("time_to_first_token"),
                "total_s": round(time.time() - t0, 2),
                "prefill_tps": u.get("prompt_tokens_per_second"),
                "gen_tps": u.get("generation_tokens_per_second"),
            })
        except Exception as e:
            rec["req_err"] = repr(e)[:300]
            rec["elapsed_s"] = round(time.time() - t0, 2)

        try:
            st2 = req(args.base_url, key, f"/admin/api/prefill-helper/models/{args.model}", timeout=20)
            rec["oom_after"] = st2.get("out_of_memory")
        except Exception:
            pass
        results.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    print("\n=== summary ===")
    for r in results:
        if "prefill_tps" in r:
            print(f"  {r['layers']:>2} layers | {r['prompt_tokens']:>7} tok | "
                  f"TTFT {r['ttft_s']:>6.2f}s | prefill {r['prefill_tps']:>7.0f} tok/s | "
                  f"gen {r['gen_tps']:>5.1f} tok/s | oom={r.get('oom_after')}")
        else:
            print(f"  {r['layers']:>2} layers | FAILED: {r.get('error') or r.get('req_err')}")


if __name__ == "__main__":
    main()