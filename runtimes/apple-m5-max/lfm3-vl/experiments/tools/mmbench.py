"""mmbench.py: the two vision benchmarks whole, on this engine, greedy and at the model card's sampling: MMSpec
(arXiv 2603.14989; its test split, 600 samples, up to 4 turns on one picture, 1,024 tokens a turn as the paper) and
MMSpec-Pro (LiquidAI/MMSpec-Pro_v1: 900 samples, 9 capabilities x 100, to the end of the reply: EOS, or prompt and reply
reach --ctx). Four setups a sample, back to back, the order rotating by one each sample (heat falls on all alike):
  plain        no drafter, greedy
  tree         the default drafter's tree, greedy
  plain-card   no drafter, defaults.json's "sampling" (the model card's: T 0.1, top-k 50, repetition penalty 1.1)
  tree-card    the tree, the same sampling
--alt NAME=D.bin adds a second drafter's tree as the setups NAME and NAME-card (a DFlash2 drafter beside the default
DSpark: --alt dflash2=models/... --setups tree,dflash2,tree-card,dflash2-card). Sampled runs take --seed (default 1) for every generation.
MMSpec runs on this runtime alone: the picture through the engine's own tower (--vision, --image), the prompt from
lfm.py (vl_ids); each setup's later turns have its own replies in the history. --d1: the pipeline the release's numbers
were measured with instead (the same token ids and replies, EXPERIMENTS.md 2026-12-16). MMSpec-Pro has videos, which
this engine does not take yet: its prompts are built as lfm3-dense's runners build them (experiments/tools/vl.py,
mmspecpro.py: the d1 runtime's tower for the media features, --embeds), the same files proctx.py writes. JSON lines out (one a sample, resumable);
the summary per topic or capability: decode tok/s (a setup's reply tokens over its decode time, prefill excluded),
tokens per verify, the tree's speedup over plain with the same decoding, greedy replies equal to plain's.
mmspec runs in this runtime's .venv; pro and --d1 in a venv with pyarrow, PyAV, PIL and transformers' tokenizer.
  PYTHON experiments/tools/mmbench.py mmspec DATASET_DIR OUT.jsonl [--split test] [-n 1024] [--limit K] [--d1]
  PYTHON experiments/tools/mmbench.py pro DATASET_DIR OUT.jsonl [-n 0] [--ctx 32768] [--limit K] [--only CAP[,CAP]]
      both: [--seed 1] [--setups plain,tree,plain-card,tree-card] [--target M.bin] [--draft D.bin] [--alt NAME=D2.bin]
  PYTHON experiments/tools/mmbench.py summary OUT.jsonl [OUT2.jsonl ...]"""
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # (the runtime's folder)
sys.path.insert(0, os.path.join(HERE, "..", "lfm3-dense", "experiments", "tools"))
DFLT = json.load(open(os.path.join(HERE, "defaults.json"), encoding="utf-8"))
EOS = 124900
SETUPS = ("plain", "tree", "plain-card", "tree-card")
CARD = {"temperature": "--temp", "top_k": "--top-k", "top_p": "--top-p", "min_p": "--min-p", "repeat_penalty": "--repeat-penalty"}


def flags(setup, drafts, seed):
    """drafts: {"tree": the default drafter's file, NAME: --alt's}; a setup is plain, tree or NAME, with or without -card."""
    base = setup[:-5] if setup.endswith("-card") else setup
    assert base == "plain" or base in drafts, setup
    f = ["--draft", drafts[base], "--tree"] if base in drafts else []
    if setup.endswith("-card"):
        f += sum(([CARD[k], str(v)] for k, v in DFLT["sampling"].items()), []) + ["--seed", str(seed)]
    return f


def decode(target, ids, emb, n, ctx, extra):
    """One reply after `ids` (emb: the --embeds file, the engine's own media flags as a list, or None): its tokens
    (EOS cut) and the engine's statistics."""
    cmd = [os.path.join(HERE, "lfm"), target, "--tokens", ",".join(map(str, ids)), "-n", str(n), "--eos", str(EOS), "--warmup",
           "--ctx", str(ctx)] + (emb if isinstance(emb, list) else ["--embeds", emb] if emb else []) + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    out = [int(x) for x in r.stdout.split()]
    out = out[:out.index(EOS)] if EOS in out else out
    m = re.search(r"decode: *(\d+) tokens in ([0-9.]+) ms", r.stderr)
    st = {"tokens": int(m.group(1)), "ms": float(m.group(2)), "sha": hashlib.sha1(",".join(map(str, out)).encode()).hexdigest()[:16]}
    m = re.search(r"(\d+) cycles, ([0-9.]+) tokens per verify", r.stderr)
    if m:
        st["cycles"] = int(m.group(1))
    m = re.search(r"prefill: *(\d+) tokens in ([0-9.]+) ms", r.stderr)
    if m:
        st["prefill_ms"] = float(m.group(2))
    return out, st


def summary(paths):
    rs = [json.loads(l) for p in paths for l in open(p)]
    by = collections.defaultdict(list)
    for r in rs:
        by[r["group"]].append(r)
        by["all"].append(r)
    setups = [s for s in SETUPS if s in rs[0]["runs"]] + [s for s in rs[0]["runs"] if s not in SETUPS]
    alts = [s for s in setups if s not in SETUPS and not s.endswith("-card")]  # (--alt's drafters: against the default's tree)
    pairs = [(t, p) for t, p in [("tree", "plain"), ("tree-card", "plain-card")] + [x for a in alts for x in ((a, "tree"), (a + "-card", "tree-card"))]
             if t in setups and p in setups]
    lone = [s for s in setups if s != "plain" and s != "plain-card" and s not in [t for t, _ in pairs]]  # (a tree with nothing to divide by)
    print(f"{'':24s} {'n':>4s} " + " ".join(f"{s + ' tok/s':>16s}" for s in setups)
          + "".join(f" {t + ' / ' + p:>22s} {'tok/verify':>10s}" for t, p in pairs) + "".join(f" {s + ' tok/verify':>22s}" for s in lone)
          + (f" {'tree = plain':>12s}" if "tree" in setups and "plain" in setups else "") + f" {'reply tokens mean / median':>26s}")
    for g in sorted(by, key=lambda k: (k == "all", k)):
        x = by[g]
        tot = {s: (sum(t["tokens"] for r in x for t in r["runs"][s]), sum(t["ms"] for r in x for t in r["runs"][s])) for s in setups}
        rate = {s: 1000 * tot[s][0] / tot[s][1] for s in setups}
        line = f"{g:24s} {len(x):4d} " + " ".join(f"{rate[s]:16.1f}" for s in setups)
        for t, p in pairs:
            line += f" {rate[t] / rate[p]:21.3f}x {tot[t][0] / sum(u['cycles'] for r in x for u in r['runs'][t]):10.2f}"
        for s in lone:
            line += f" {tot[s][0] / sum(u['cycles'] for r in x for u in r['runs'][s]):22.2f}"
        if "tree" in setups and "plain" in setups:
            gens = [(a["sha"], b["sha"]) for r in x for a, b in zip(r["runs"]["plain"], r["runs"]["tree"])]
            line += f" {sum(a == b for a, b in gens):6d}/{len(gens):<5d}"
        ln = sorted(t["tokens"] for r in x for t in r["runs"][setups[0]])
        print(line + f" {sum(ln) / len(ln):14.0f} / {ln[len(ln) // 2]:<6d}")


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    if a[0] == "summary":
        return summary(a[1:])
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d  # noqa: E731
    kind, data, out = a[0], a[1], a[2]
    own = kind == "mmspec" and "--d1" not in a  # (this runtime alone: its tower, its prompt building)
    models = os.path.join(HERE, "models")
    target, draft = opt("--target", os.path.join(models, DFLT["model"])), opt("--draft", os.path.join(models, DFLT["draft"]))
    setups, seed, limit = opt("--setups", ",".join(SETUPS)).split(","), int(opt("--seed", 1)), int(opt("--limit", 10 ** 9))
    draft = {"tree": draft, **dict([opt("--alt").split("=", 1)] if opt("--alt") else [])}
    for s in setups:
        flags(s, draft, seed)  # (an unknown setup stops here, before any run)
    if own:
        import tempfile
        sys.path.insert(0, HERE)
        import lfm
        tok, template, work = lfm.tokenizer(lfm.VL_DIR), lfm.vl_template(), tempfile.mkdtemp(prefix="mmbench_")
        vision = opt("--vision", os.path.join(models, DFLT["vision"]))
    else:
        import vl
        m = vl.VL()
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    t0, k = time.time(), 0

    def emit(f, rec):
        f.write(json.dumps(rec) + "\n")
        f.flush()
        print(f"[{k} {time.time() - t0:.0f}s] {rec['id']} {rec['group']}: " + ", ".join(
            f"{s} {1000 * sum(t['tokens'] for t in rec['runs'][s]) / sum(t['ms'] for t in rec['runs'][s]):.0f}" for s in setups)
            + f" tok/s ({sum(t['tokens'] for t in rec['runs'][setups[0]])} tokens)", flush=True)

    with open(out, "a") as f:
        if kind == "mmspec":  # each setup: the sample's turns in order, its own replies in the history
            split, n = opt("--split", "test"), int(opt("-n", 1024))
            for r in [json.loads(l) for l in open(os.path.join(data, split, "mmspec.jsonl"))][:limit]:
                k += 1
                if r["id"] in done:
                    continue
                image = os.path.join(data, split, "images", r["image"])
                if own:
                    spec = lfm.picture(image, os.path.join(work, "p.rgb"))
                    media = ["--vision", vision, "--image", spec.replace(" ", ",")]
                else:
                    feats, _ = m.features(image)
                runs, texts = {}, {}
                for s in setups[k % len(setups):] + setups[:k % len(setups)]:
                    messages, runs[s], texts[s] = [], [], []
                    for j, q in enumerate(r["turns"]):
                        messages.append({"role": "user", "content": ([{"type": "image"}] if j == 0 else []) + [{"type": "text", "text": q}]})
                        if own:
                            ids = lfm.vl_ids(tok, template, messages, [spec], True)
                            toks, st = decode(target, ids, media, n, len(ids) + n + 64, flags(s, draft, seed))
                            text = tok.decode(toks, skip_special_tokens=False)
                        else:
                            ep = os.path.join(m.work, "e.bin")
                            ids = m.encode(messages, [feats], True, ep)
                            toks, st = decode(target, ids, ep, n, len(ids) + n + 64, flags(s, draft, seed))
                            text = m.tok.decode(toks)
                        runs[s].append({**st, "prompt": len(ids), "capped": len(toks) >= n})
                        texts[s].append(text)
                        messages.append({"role": "assistant", "content": text.split("</think>")[-1].strip() if "</think>" in text else text})
                emit(f, {"id": r["id"], "group": r["topic"], "runs": runs, "text": texts})
        elif kind == "pro":  # one reply a sample, after its gold history
            import mmspecpro
            n, ctx = int(opt("-n", 0)), int(opt("--ctx", 32768))
            only = set(opt("--only").split(",")) if opt("--only") else None
            per = collections.Counter()
            for r in mmspecpro.rows(data, only):
                if per[r["capability"]] >= limit:
                    continue
                per[r["capability"]] += 1
                k += 1
                if r["id"] in done:
                    continue
                msgs, media, _ = mmspecpro.build(m, r)
                assert msgs[-1]["role"] == "user", r["id"]
                ep = os.path.join(m.work, "e.bin")
                ids = m.encode_media(msgs, media, True, ep)
                cap = n or ctx - len(ids) - 64
                runs, texts = {}, {}
                for s in setups[k % len(setups):] + setups[:k % len(setups)]:
                    toks, st = decode(target, ids, ep if media else None, cap, len(ids) + cap + 64, flags(s, draft, seed))
                    runs[s], texts[s] = [{**st, "prompt": len(ids), "capped": len(toks) >= cap}], [m.tok.decode(toks)]
                emit(f, {"id": r["id"], "group": r["capability"], "runs": runs, "text": texts})
        else:
            sys.exit(__doc__)
    summary([out])


if __name__ == "__main__":
    main()
