"""bench.py: decode throughput through the server, as a streaming client sees it, against the engine's
own numbers (the timings it reports).  python bench.py [URL] [N_PER_DATASET] [MAX_TOKENS]

The same prompts as lfm.py bench-draft (models/bench_prompts.json, thinking on, greedy). Client tok/s:
the reply's tokens after the first over the time from the first streamed token to the last.
"""
import glob
import json
import os
import sys
import time
import urllib.request

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8082"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
gen = int(sys.argv[3]) if len(sys.argv) > 3 else 256
# the bench prompts: the first runtime that has them (models/ is not in git)
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_found = sorted(glob.glob(os.path.join(_root, "runtimes", "*", "*", "models", "bench_prompts.json")))
if not _found:
    sys.exit("no runtimes/*/*/models/bench_prompts.json")
prompts = json.load(open(_found[0], encoding="utf-8"))


def one(prompt):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": gen, "stream": True,
                       "stream_options": {"include_usage": True}, "temperature": 0, "repeat_penalty": 1}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t_first = t_last = None
    timings, usage = {}, {}
    t0 = time.perf_counter()
    with urllib.request.urlopen(req) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            c = json.loads(line[6:])
            timings = c.get("timings", timings)
            usage = c.get("usage") or usage
            d = (c.get("choices") or [{}])[0].get("delta", {})
            if d.get("content") or d.get("reasoning_content"):
                t_last = time.perf_counter()
                t_first = t_first or t_last
    return usage.get("completion_tokens", 0), (t_last - t_first) if t_first else 0.0, t_first - t0 if t_first else 0.0, timings


print(f"{n} prompts per dataset, up to {gen} greedy tokens, streaming from {url}")
print(f"{'dataset':10} {'client tok/s':>12} {'engine tok/s':>12} {'first token ms':>15} {'tokens/verify':>14}")
tot = [0, 0.0, 0, 0.0]
for name, ps in prompts.items():
    toks = secs = etoks = esecs = ttft = tpv = 0.0
    for p in ps[:n]:
        k, s, first, t = one(p)
        toks += max(k - 1, 0)
        secs += s
        etoks += t.get("predicted_n", 0)
        esecs += t.get("predicted_ms", 0) / 1e3
        ttft += first
        tpv += t.get("tokens_per_verify", 1.0)
    tot = [tot[0] + toks, tot[1] + secs, tot[2] + etoks, tot[3] + esecs]
    print(f"{name:10} {toks / secs:12.1f} {etoks / esecs:12.1f} {ttft / n * 1e3:15.1f} {tpv / n:14.2f}")
print(f"{'all':10} {tot[0] / tot[1]:12.1f} {tot[2] / tot[3]:12.1f}")
