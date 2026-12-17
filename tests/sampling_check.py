"""An engine's sampling against the distribution it should follow (ENGINE.md), for any runtime.

    python tests/sampling_check.py ENGINE MODEL.bin [--draft DRAFT.bin [--tree]] [--lfm-py DIR] [-N 3000]

1. The first token: N draws (one --serve process, a seed each) against the exact distribution from
   the prompt's FP32 logits (`--dump-logits`): top-k, then top-p and min-p at temperature 1, then the
   temperature, as llama.cpp. A chi-square test, bins with fewer than 5 expected draws pooled.
   With penalty: the same with a repetition penalty (the prompt's last tokens' logits divided, or
   multiplied when negative).
2. With --draft: the 2nd and 3rd tokens of N draws with the drafter against N without it (two-sample
   chi-square), without and with a penalty. Speculative decoding must leave the distribution as it is.
3. With --draft and penalty: greedy with a penalty, the drafter against none, token for token; where they part, both
   tokens must be within TIE of the best penalized logit there (the engine's --dump-logits): a near-tie between two
   arithmetic paths.
PASS when every p-value is above 0.001. Needs an engine whose --capabilities say sampling.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from collections import Counter

import numpy as np

TIE = 0.25  # part 3, in logits: the S26's tree and its plain path part at 0.17 or less; a penalty not applied moves a logit by several


def model_dir(root):
    """The runtime's tokenizer folder in models/: its defaults.json's model_dir, else LFM3-1.7B."""
    p = os.path.join(root, "defaults.json")
    return (json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}).get("model_dir", "LFM3-1.7B")

def p_chi2(x, k):
    """P(chi-square with k degrees of freedom > x), Wilson-Hilferty."""
    if k <= 0:
        return 1.0
    z = ((x / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    return 0.5 * math.erfc(z / math.sqrt(2))


def expected(logits, T, top_k, top_p, min_p, pen=1.0, last_n=64, history=()):
    logits = logits.astype(np.float64).copy()
    for t in set(history[-last_n:]):
        logits[t] = logits[t] / pen if logits[t] > 0 else logits[t] * pen
    order = np.argsort(-logits, kind="stable")[:top_k]
    z = logits[order].astype(np.float64)
    p1 = np.exp(z - z[0])
    p1 /= p1.sum()
    keep = len(z)
    if top_p < 1:
        keep = int(np.searchsorted(np.cumsum(p1), top_p) + 1)
    if min_p > 0:
        small = np.nonzero(p1[:keep] < min_p * p1[0])[0]
        keep = int(small[0]) if len(small) else keep
    w = np.exp((z[:keep] - z[0]) / T)
    return dict(zip(order[:keep].tolist(), (w / w.sum()).tolist()))


def gof(counts, probs, n):
    """Chi-square of observed counts against probabilities (pooling small bins); -> (chi2, dof, p)."""
    exp_, obs, pool_e, pool_o = [], [], 0.0, 0
    for t, pr in probs.items():
        if pr * n >= 5:
            exp_.append(pr * n), obs.append(counts.get(t, 0))
        else:
            pool_e += pr * n
            pool_o += counts.get(t, 0)
    stray = sum(c for t, c in counts.items() if t not in probs)  # (a token outside the support: always a failure)
    if pool_e > 0:
        exp_.append(pool_e), obs.append(pool_o)
    x = sum((o - e) ** 2 / e for o, e in zip(obs, exp_)) + (1e9 if stray else 0)
    return x, len(exp_) - 1, p_chi2(x, len(exp_) - 1)


def two_sample(a, b):
    """Two-sample chi-square of two Counters (bins with fewer than 10 in all pooled); -> (chi2, dof, p)."""
    na, nb = sum(a.values()), sum(b.values())
    keys = [t for t in set(a) | set(b) if a.get(t, 0) + b.get(t, 0) >= 10]
    rest = (na - sum(a.get(t, 0) for t in keys), nb - sum(b.get(t, 0) for t in keys))
    rows = [(a.get(t, 0), b.get(t, 0)) for t in keys] + ([rest] if sum(rest) else [])
    x = 0.0
    for oa, ob in rows:
        tot = oa + ob
        ea, eb = tot * na / (na + nb), tot * nb / (na + nb)
        x += (oa - ea) ** 2 / ea + (ob - eb) ** 2 / eb
    return x, len(rows) - 1, p_chi2(x, len(rows) - 1)


def draws(engine, model, extra, ids, n_tok, N, sampling, seed0):
    p = subprocess.Popen([engine, model, "--serve", "--ctx", "4096", *extra], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True, bufsize=1)
    T, top_k, top_p, min_p, pen, last_n = (tuple(sampling) + (1.0, 64))[:6]
    out = []
    for i in range(N):
        p.stdin.write(f"{n_tok} -1 {','.join(map(str, ids))} {T} {top_k} {seed0 + i} {pen} {last_n} 0 -1 {top_p} {min_p}\n")
        p.stdin.flush()
        toks = []
        for line in p.stdout:
            line = line.strip()
            if line == "end":
                break
            if line.startswith("error"):
                sys.exit(f"engine: {line}")
            toks.append(int(line))
        for line in p.stdout:
            if line.strip() == "done":
                break
        out.append(toks)
    p.stdin.close()
    p.wait()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--draft")
    ap.add_argument("--tree", action="store_true")
    ap.add_argument("--lfm-py")
    ap.add_argument("-N", type=int, default=3000)
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(a.engine))
    sys.path.insert(0, a.lfm_py or root)
    import lfm
    caps = json.loads(subprocess.run([a.engine, "--capabilities"], capture_output=True, text=True, check=True).stdout)
    if not caps.get("sampling"):
        sys.exit("this engine does not sample (--capabilities)")
    tok = lfm.tokenizer(os.path.join(root, "models", model_dir(root)))
    ids = tok.encode("<|startoftext|>The three things I would take to a desert island are", add_special_tokens=False).ids
    ok = True
    dump = "/tmp/_sampling_check_logits.bin"
    subprocess.run([a.engine, a.model, "--tokens", ",".join(map(str, ids)), "-n", "1", "--dump-logits", dump], capture_output=True, check=True)
    logits = np.fromfile(dump, np.float32)
    cases = [(1.0, 50, 1.0, 0.0), (0.7, 40, 0.9, 0.05)] + ([(1.0, 50, 1.0, 0.0, 1.5, 64)] if caps.get("penalty") else [])
    for sampling in cases:
        probs = expected(logits, *sampling, history=ids)
        got = Counter(t[0] for t in draws(a.engine, a.model, [], ids, 1, a.N, sampling, 1000))
        x, k, pv = gof(got, probs, a.N)
        ok &= pv > 1e-3
        print(f"first token, T {sampling[0]} top-k {sampling[1]} top-p {sampling[2]} min-p {sampling[3]}: {len(probs)} tokens possible, "
              f"{len(got)} drawn{', repeat penalty ' + str(sampling[4]) if len(sampling) > 4 else ''}; chi2 {x:.1f} on {k} dof, p {pv:.3f}",
              flush=True)
    if a.draft:
        extra = ["--draft", a.draft] + (["--tree"] if a.tree else [])
        for sampling in [(0.8, 50, 1.0, 0.0)] + ([(0.8, 50, 1.0, 0.0, 1.5, 64)] if caps.get("penalty") else []):
            plain = draws(a.engine, a.model, [], ids, 3, a.N, sampling, 50000)
            spec = draws(a.engine, a.model, extra, ids, 3, a.N, sampling, 90000)
            for pos in (1, 2):
                x, k, pv = two_sample(Counter(t[pos] for t in plain if len(t) > pos), Counter(t[pos] for t in spec if len(t) > pos))
                ok &= pv > 1e-3
                print(f"token {pos + 1}, with the drafter{' (tree)' if a.tree else ''} against without"
                      f"{', repeat penalty ' + str(sampling[4]) if len(sampling) > 4 else ''}: chi2 {x:.1f} on {k} dof, p {pv:.3f}", flush=True)
        if caps.get("penalty"):
            sets = json.load(open(os.path.join(root, "models", "bench_prompts.json")))
            same, ties = 0, []
            prompts = [lfm.chat_ids(tok, p) for v in sets.values() for p in v[:2]]
            for q in prompts:
                g = [draws(a.engine, a.model, x, q, 96, 1, (0, 50, 1.0, 0.0, 1.3, 64), 7)[0] for x in ([], extra)]
                d = next((i for i in range(min(map(len, g))) if g[0][i] != g[1][i]), None)
                if d is None:
                    same += g[0] == g[1]
                    ok &= g[0] == g[1]
                    continue
                # A runtime whose drafter path does its arithmetic apart from its plain one (the S26's NPU tree block) may
                # part ways at a near-tie: both tokens within TIE of the best penalized logit there. Anything else fails.
                pre = q + g[0][:d]
                subprocess.run([a.engine, a.model, "--tokens", ",".join(map(str, pre)), "-n", "1", "--dump-logits", dump],
                               capture_output=True, check=True)
                l = np.fromfile(dump, np.float32).astype(np.float64)
                for t in set(pre[-64:]):
                    l[t] = l[t] / 1.3 if l[t] > 0 else l[t] * 1.3
                gap = max(l.max() - l[g[0][d]], l.max() - l[g[1][d]])
                ties.append(gap)
                ok &= gap < TIE
            print(f"greedy with repeat penalty 1.3, 96 tokens: the drafter's tokens the same as without on {same} of {len(prompts)} prompts"
                  + (f"; the others part at tokens {max(ties):.3f} or less below the best logit (a near-tie: under {TIE})" if ties else ""),
                  flush=True)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
