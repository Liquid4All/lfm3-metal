"""An engine's --serve against its one-shot runs (ENGINE.md), for any runtime.

    python tests/serve_check.py ENGINE MODEL.bin [--draft DRAFT.bin [--tree]] [--lfm-py DIR] [-n 64] [--prompts 6]

One --serve process takes the prompts in turn (long, short, the same again, so a request that leaves
state behind shows), and every reply must equal `ENGINE MODEL --tokens ... -n N` run alone. Then: a
request the engine cannot do (sampling, if --capabilities says it has none) must get an "error:" line,
so must one past the context, and a line sent while a request generates must cancel it (fewer tokens,
then "end" and "done", and the next request still right). With prefix_cache: a three-turn chat, each
prompt the conversation so far, must give one-shot's replies and report the earlier turns as reused; where a reply
parts from one-shot's, both tokens must be within TIE of the best logit there (one-shot's --dump-logits): a near-tie
between two arithmetic paths (an engine that prefills in blocks whose rounding depends on how the rows are split). The prompts are the bench prompts of the
runtime's models/ folder, through the chat template of DIR/lfm.py (default: ENGINE's folder).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np



TIE = 0.25  # in logits, as tests/sampling_check.py's


def model_dir(root):
    """The runtime's tokenizer folder in models/: its defaults.json's model_dir, else LFM3-1.7B."""
    p = os.path.join(root, "defaults.json")
    return (json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}).get("model_dir", "LFM3-1.7B")

def one_shot(a, ids, n):
    cmd = [a.engine, a.model, "--tokens", ",".join(map(str, ids)), "-n", str(n), *a.extra]
    return [int(t) for t in subprocess.run(cmd, capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL).stdout.split()]


class Serve:
    def __init__(self, a):
        self.p = subprocess.Popen([a.engine, a.model, "--serve", "--ctx", str(a.ctx), *a.extra], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)

    def ask(self, line, cancel_after=None):
        """-> (tokens, error lines, timing lines, seconds)"""
        t0 = time.time()
        self.p.stdin.write(line + "\n"), self.p.stdin.flush()
        toks, errs = [], []
        for out in self.p.stdout:
            out = out.strip()
            if out == "end":
                break
            if out.startswith("error"):
                errs.append(out)
                continue
            toks.append(int(out))
            if cancel_after is not None and len(toks) == cancel_after:
                self.p.stdin.write("x\n"), self.p.stdin.flush()
        timing = []
        for out in self.p.stdout:
            if out.strip() == "done":
                break
            timing.append(out.strip())
        return toks, errs, timing, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--draft")
    ap.add_argument("--tree", action="store_true")
    ap.add_argument("--lfm-py")
    ap.add_argument("-n", type=int, default=64)
    ap.add_argument("--prompts", type=int, default=6)
    ap.add_argument("--ctx", type=int, default=4096)
    a = ap.parse_args()
    a.extra = (["--draft", a.draft] if a.draft else []) + (["--tree"] if a.tree else [])
    root = os.path.dirname(os.path.abspath(a.engine))
    sys.path.insert(0, a.lfm_py or root)
    import lfm
    caps = json.loads(subprocess.run([a.engine, "--capabilities"], capture_output=True, text=True, check=True).stdout)
    tok = lfm.tokenizer(os.path.join(root, "models", model_dir(root)))
    sets = json.load(open(os.path.join(root, "models", "bench_prompts.json")))
    texts = [p for v in sets.values() for p in v[:2]][:a.prompts]
    texts.insert(1, "Solve each of the following.\n\n" + "\n\n".join(sets["gsm8k"][:12]))  # a long one between
    texts.append(texts[0])  # the first again, after the others
    eos = tok.token_to_id("<|im_end|>")
    prompts = [lfm.chat_ids(tok, t) for t in texts]
    ok = True
    refs = [one_shot(a, ids, a.n) for ids in prompts]  # before --serve starts: one engine at a time
    refs = [r[:r.index(eos) + 1] if eos in r else r for r in refs]
    s = Serve(a)
    for ids, ref in zip(prompts, refs):
        got, errs, timing, sec = s.ask(f"{a.n} {eos} {','.join(map(str, ids))}")
        same = got == ref
        ok &= same and not errs
        print(f"{len(ids):5d} prompt tokens: {len(got)} tokens, {'same as one-shot' if same else 'DIFFERENT from one-shot'}, "
              f"{sec * 1e3:.0f} ms; {' | '.join(timing)}", flush=True)
    if not caps.get("sampling"):
        _, errs, _, _ = s.ask(f"{a.n} {eos} {','.join(map(str, prompts[0]))} 0.8 40 1")
        print(f"sampling asked of a greedy engine: {'error, as it should' if errs else 'NO ERROR'}")
        ok &= bool(errs)
    _, errs, _, _ = s.ask(f"{a.ctx} {eos} {','.join(map(str, prompts[0]))}")
    print(f"past the context: {'error, as it should' if errs else 'NO ERROR'}")
    ok &= bool(errs)
    long_ids = prompts[0]
    got, errs, _, _ = s.ask(f"512 -1 {','.join(map(str, long_ids))}", cancel_after=5)
    print(f"cancel after 5 of 512 tokens: {len(got)} tokens came")
    ok &= len(got) < 512 and not errs
    got, _, _, _ = s.ask(f"{a.n} {eos} {','.join(map(str, prompts[2]))}")
    print(f"the request after the cancel: {'same as one-shot' if got == refs[2] else 'DIFFERENT'}")
    ok &= got == refs[2]
    turns = []
    if caps.get("prefix_cache"):
        history = [("user", texts[2])]
        for turn in range(3):
            ids = tok.encode(lfm.chat_template(history, thinking=False), add_special_tokens=False).ids
            got, errs, timing, sec = s.ask(f"{a.n} {eos} {','.join(map(str, ids))}")
            turns.append((ids, got, timing, sec))
            history += [("assistant", tok.decode([t for t in got if t != eos])), ("user", texts[3 + turn])]
    s.p.stdin.close()
    s.p.wait(timeout=30)
    for turn, (ids, got, timing, sec) in enumerate(turns):  # the one-shot runs after --serve: one engine at a time
        ref = one_shot(a, ids, a.n)
        ref = ref[:ref.index(eos) + 1] if eos in ref else ref
        cache = next((t for t in timing if t.startswith("cache:")), "no cache line")
        same = got == ref
        how = "same as one-shot"
        if not same:  # a near-tie at the first difference?
            d = next((i for i in range(min(len(got), len(ref))) if got[i] != ref[i]), None)
            if d is None:
                how = "DIFFERENT from one-shot (one a prefix of the other)"
            else:
                dump = "/tmp/_serve_check_logits.bin"
                subprocess.run([a.engine, a.model, "--tokens", ",".join(map(str, ids + ref[:d])), "-n", "1", "--dump-logits", dump],
                               capture_output=True, check=True, stdin=subprocess.DEVNULL)
                lg = np.fromfile(dump, np.float32)
                gap = max(lg.max() - lg[got[d]], lg.max() - lg[ref[d]])
                same = gap < TIE
                how = (f"parts from one-shot at token {d}, both within {gap:.3f} of the best logit" + ("" if same else f" (NOT a near-tie: over {TIE})"))
        ok &= same and (turn == 0 or cache != "no cache line")
        print(f"chat turn {turn + 1}, {len(ids)} prompt tokens: {how}, "
              f"{sec * 1e3:.0f} ms; {cache}; {next((t for t in timing if t.startswith('prefill')), '')}", flush=True)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
