"""run.py: the speculative-decoding benchmark. SpecForge's prompts (specforge/, 10 a set) through an engine,
thinking on, greedy, up to 8192 tokens a reply: one JSON line a run in --out, then the table.

  python run.py --engine 'ENGINE MODEL [flags]' [--setup NAME='FLAGS']... --out RUNS.jsonl
  python run.py --report RUNS.jsonl...

--engine: any engine of ENGINE.md, as a command line. --setup: a column, the flags it adds (`--draft`, `--tree`...);
the setups run in turn on each
prompt. --model: an LFM3 checkpoint, for the chat template (transformers). --per N: the first N prompts of each set.
--slice i/n: every n-th prompt from the i-th, one slice a machine; --report puts the files together. Runs already in
--out are skipped: rerun to resume.

The table: per set, tok/s (reply tokens over decode time, prefill excluded), tokens a verify in brackets, and how
many replies are the first setup's.
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "runtimes", "apple-m5-max", "lfm3-dense", "models", "LFM3-1.7B")
SETS = ["mtbench", "gsm8k", "humaneval", "math500", "mbpp"]
IDS_SHA256 = "b1e1d0644e3350785a8b3c4b7cc9a19912026809641248aaa8ecbb5714cd0359"  # the ids every number was measured on
EOS, N, CTX = 124900, 8192, 10240  # <|im_end|>; the reply's cap; the context, prompt included


def prompts(model, folder="specforge"):
    """{set: [(id, token ids)]}: each prompt's first turn (after its system prompt) in LFM3's chat template.
    folder: bench/specforge (the 50 prompts, their ids checked) or another folder of the same files (specforge-full:
    the sets whole, build_full.py)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)

    def ids(q):
        if "raw" in q:  # GSM8K's few-shot text: its last question is the user turn
            msgs = [{"role": "user", "content": q["raw"].rsplit("Question:", 1)[1].rsplit("Answer:", 1)[0].strip()}]
        else:
            msgs = [{"role": "system", "content": q["system"]}] if q.get("system") else []
            msgs.append({"role": "user", "content": q["turns"][0]})
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=True, tokenize=False)
        return tok(text, add_special_tokens=False).input_ids

    out = {s: [(q["id"], ids(q)) for q in map(json.loads, open(os.path.join(HERE, folder, s + ".jsonl"), encoding="utf-8"))]
           for s in SETS}
    text = "".join(f"{s} {i} {','.join(map(str, t))}\n" for s in SETS for i, t in out[s])
    sha = hashlib.sha256(text.encode()).hexdigest()
    if folder != "specforge":
        print(f"{folder}: {sum(map(len, out.values()))} prompts, ids sha256 {sha}", file=sys.stderr)
    elif sha != IDS_SHA256:
        sys.exit(f"{model} renders the prompts to other token ids: another tokenizer or chat template?")
    return out


def run(cmd, ids, tries=3):
    """One reply: its tokens, n, decode seconds and verify cycles, from the engine's stdout and stderr."""
    cmd = cmd + ["--tokens", ",".join(map(str, ids)), "-n", str(N), "--eos", str(EOS), "--ctx", str(CTX)]
    for _ in range(tries):  # (a run that printed no decode line is retried)
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        except subprocess.TimeoutExpired:  # a hang, not a dropped connection: no retry
            sys.exit("the engine ran past 30 minutes on one prompt")
        tokens = [int(t) for t in p.stdout.split()]
        if m := re.search(r"decode:\s+(\d+) tokens in ([\d.]+) ms", p.stderr):
            c = re.search(r"speculative: (\d+) cycles", p.stderr)
            return {"tokens": tokens, "n": int(m[1]), "seconds": float(m[2]) / 1e3, "cycles": int(c[1]) if c else 0}
        if p.returncode == 0 and "prefill:" in p.stderr:  # a one-token reply: no decode line
            return {"tokens": tokens, "n": 0, "seconds": 0.0, "cycles": 0}
        print("engine failed:", p.stderr.strip()[-300:], file=sys.stderr)
    sys.exit(f"the engine failed {tries} times")


def table(runs):
    setups = list(dict.fromkeys(r["setup"] for r in runs))
    first = {r["id"]: r["tokens"] for r in runs if r["setup"] == setups[0]}
    print("| set | " + " | ".join(setups) + " |\n|---|" + "---:|" * len(setups))
    for s in [*dict.fromkeys(r["set"] for r in runs), "all"]:
        cells = []
        for u in setups:
            rs = [r for r in runs if r["setup"] == u and s in ("all", r["set"])]
            n, sec, cyc = (sum(r[k] for r in rs) for k in ("n", "seconds", "cycles"))
            cell = f"{n / sec:.1f}" + (f" ({n / cyc:.2f})" if cyc else "") if sec else "-"
            same = [r["tokens"] == first[r["id"]] for r in rs if u != setups[0] and r["tokens"] and first.get(r["id"])]
            cells.append(cell + (f", {sum(same)}/{len(same)} same" if same else ""))
        print(f"| {s} | " + " | ".join(cells) + " |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine")
    p.add_argument("--setup", action="append", default=[], metavar="NAME=FLAGS")
    p.add_argument("--out")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--prompts", default="specforge", metavar="FOLDER", help="in bench/: specforge (default), specforge-full")
    p.add_argument("--per", type=int)
    p.add_argument("--slice", default="0/1", metavar="i/n")
    p.add_argument("--report", nargs="+", metavar="RUNS")
    a = p.parse_args()
    load = lambda paths: [json.loads(line) for path in paths for line in open(path)]  # noqa: E731
    if a.report:
        return table(load(a.report))
    if not (a.engine and a.out):
        p.error("--engine and --out, or --report")
    setups = [(name, shlex.split(flags)) for name, _, flags in (s.partition("=") for s in a.setup)] or [("run", [])]
    done = {(r["id"], r["setup"]) for r in load([a.out])} if os.path.exists(a.out) else set()
    i, n = map(int, a.slice.split("/"))
    with open(a.out, "a") as out:
        for s, rows in prompts(a.model, a.prompts).items():
            for pid, ids in rows[:a.per][i::n]:
                for name, flags in setups:
                    if (pid, name) in done:
                        continue
                    r = {"set": s, "id": pid, "setup": name, **run(shlex.split(a.engine) + flags, ids)}
                    out.write(json.dumps(r) + "\n")
                    out.flush()
                    tpv = f" ({r['n'] / r['cycles']:.2f} a verify)" if r["cycles"] else ""
                    tps = f", {r['n'] / r['seconds']:.1f} tok/s" if r["seconds"] else ""
                    print(f"{s:10} {pid:14} {name:12} {r['n']:5} tokens{tps}{tpv}", flush=True)
    table(load([a.out]))


if __name__ == "__main__":
    main()
