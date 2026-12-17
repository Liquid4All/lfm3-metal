"""chat.py: a minimal terminal chat with LFM3-VL-2B on this engine, pictures included, with the speed of every turn
(apple-m5-max/lfm3-dense's chat.py, with pictures and this runtime's defaults).

  .venv/bin/python chat.py                 # LFM3-VL-2B QAD Q4_0, the DFlash2 drafter, draft tree (15 nodes)
  .venv/bin/python chat.py --chain         # speculative with a chain instead of the tree
  .venv/bin/python chat.py --plain         # no drafter
  .venv/bin/python chat.py --model M.bin --draft D.bin --ctx 32768 [-n 1024] --no-think
  .venv/bin/python chat.py --greedy        # greedy decoding (default: the model card's sampling, defaults.json's "sampling")
  .venv/bin/python chat.py --temp 0.8 --top-k 50 --top-p 0.95 --min-p 0.05 --repeat-penalty 1.05 [--seed 1]
  .venv/bin/python chat.py --ane 'models/ane/L%d_lut4km_s%d.mlpackage'   # prefill split with the Neural Engine

Commands: /image PATH (a picture for the next message), /reset (new conversation), /think (thinking on / off), /greedy
(greedy decoding on / off), /plain, /chain, /tree, /quit. Sampling draws a new seed every turn unless --seed fixes it. Each turn runs the engine on the whole conversation (the checkpoint's chat template; every picture
in it through the vision tower), streams the reply
(reasoning dimmed) and prints prefill and decode time and speed, and the drafts' acceptance.
A reply runs until the model ends it (or Ctrl-C), up to the context: --ctx tokens of conversation
and reply together (default 16384; the drafter was trained on 32k; about 30 KB of KV cache per
token). -n caps the reply instead.
"""
import json
import os
import random
import re
import readline  # noqa: F401  (line editing and history for input())
import subprocess
import sys
import tempfile

from lfm import ENGINE, HERE, VISION, VL_DIR, picture, tokenizer, vl_ids, vl_template

DIM, CYAN, BOLD, RESET = "\033[2m", "\033[36m", "\033[1m", "\033[0m"


def stats(err):
    """The engine's timing lines (stderr) as one summary: prefill and decode speed, then acceptance."""
    def find(pat):
        m = re.search(pat, err)
        return m.groups() if m else None
    parts = []
    vis = find(r"vision: (\d+) pictures, (\d+) features in ([\d.]+) ms")
    if vis:
        parts.append(f"vision {BOLD}{float(vis[2]):.1f} ms{RESET}{CYAN} ({vis[0]} pictures, {vis[1]} rows)")
    pre = find(r"prefill: (\d+) tokens in ([\d.]+) ms \(([\d.]+) tok/s\)")
    if pre:
        parts.append(f"prefill {BOLD}{float(pre[2]):,.0f} tok/s{RESET}{CYAN} ({pre[0]} tokens, {float(pre[1]):.1f} ms)")
    dec = find(r"decode:\s+(\d+) tokens in ([\d.]+) ms \(([\d.]+) tok/s\)")
    if dec:
        parts.append(f"decode {BOLD}{float(dec[2]):,.0f} tok/s{RESET}{CYAN} ({dec[0]} tokens, {float(dec[1]):.0f} ms)")
    out = " | ".join(parts)
    spec = find(r"speculative: (\d+) cycles, ([\d.]+) tokens per verify")
    if spec:
        out += f"\n{float(spec[1]):.2f} tokens per verify over {spec[0]} cycles"
        tree = find(r"tree: (\d+) of (\d+) cycles")
        if tree:
            out += f", {tree[0]} ended off the chain"
    return out


def main():
    args = sys.argv[1:]
    if "--help" in args or "-h" in args:
        print(__doc__.strip())
        return
    opt = lambda name, default: args[args.index(name) + 1] if name in args else default  # noqa: E731
    model = opt("--model", os.path.join(HERE, "models", "lfm3-vl-2b-qad-q4.bin"))
    draft = opt("--draft", os.path.join(HERE, "models", "lfm3-vl-2b-dflash2-q4g32-mix96k.bin"))
    ctx = int(opt("--ctx", 16384))
    n_cap = int(opt("-n", 0))  # 0: as long as the context allows
    ane = opt("--ane", None)  # lfm --ane-auto's models (lfm.py ane-models)
    mode = "plain" if "--plain" in args else "chain" if "--chain" in args else "tree"
    thinking = "--no-think" not in args
    card = json.load(open(os.path.join(HERE, "defaults.json"), encoding="utf-8")).get("sampling", {})  # (the model card's settings)
    samp = {flag: opt(flag, card.get(key, none)) for flag, key, none in (
        ("--temp", "temperature", 0), ("--top-k", "top_k", 50), ("--top-p", "top_p", 1), ("--min-p", "min_p", 0),
        ("--repeat-penalty", "repeat_penalty", 1))}
    greedy, seed = "--greedy" in args, opt("--seed", None)

    def decoding():
        if greedy or (float(samp["--temp"]) <= 0 and float(samp["--repeat-penalty"]) == 1):
            return "greedy"
        return (f"T {samp['--temp']}, top-k {samp['--top-k']}" + (f", top-p {samp['--top-p']}" if float(samp["--top-p"]) < 1 else "")
                + (f", min-p {samp['--min-p']}" if float(samp["--min-p"]) > 0 else "")
                + (f", repeat penalty {samp['--repeat-penalty']}" if float(samp["--repeat-penalty"]) != 1 else ""))
    tok, template = tokenizer(VL_DIR), vl_template()
    eos, think_end = tok.token_to_id("<|im_end|>"), tok.token_to_id("</think>")
    history, specs, pending = [], [], None  # the messages; the pictures in them ("FILE W H HB WB"); one for the next message
    work = tempfile.mkdtemp(prefix="chat_")
    print(f"{CYAN}{os.path.basename(model)}, {mode}{'' if mode == 'plain' else ' with ' + os.path.basename(draft)}, "
          f"thinking {'on' if thinking else 'off'}, {decoding()}, {ctx}-token context. "
          f"/image PATH /reset /think /greedy /plain /chain /tree /quit{RESET}")
    while True:
        try:
            user = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not user:
            continue
        if user in ("/quit", "/exit"):
            return
        if user.startswith("/image "):
            path = os.path.expanduser(user[7:].strip())
            try:
                pending = picture(path, os.path.join(work, f"{len(specs)}.rgb"))
            except Exception as e:  # noqa: BLE001
                print(f"{CYAN}{e}{RESET}")
                continue
            w, h, hb, wb = pending.split()[1:]
            print(f"{CYAN}{os.path.basename(path)}: {w} x {h}, {int(hb) // 32 * (int(wb) // 32)} image rows; now your question{RESET}")
            continue
        if user == "/reset":
            history, specs, pending = [], [], None
            print(f"{CYAN}new conversation{RESET}")
            continue
        if user == "/think":
            thinking = not thinking
            print(f"{CYAN}thinking {'on' if thinking else 'off'}{RESET}")
            continue
        if user == "/greedy":
            greedy = not greedy
            print(f"{CYAN}{decoding()}{RESET}")
            continue
        if user in ("/plain", "/chain", "/tree"):
            mode = user[1:]
            print(f"{CYAN}{mode}{RESET}")
            continue
        if pending:
            history.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user}]})
            specs.append(pending)
            pending = None
        else:
            history.append({"role": "user", "content": user})
        ids = vl_ids(tok, template, history, specs, thinking)
        n = ctx - len(ids) if not n_cap else min(n_cap, ctx - len(ids))
        if n <= 0:
            print(f"{CYAN}the conversation fills the {ctx}-token context: /reset, or start with a larger --ctx{RESET}")
            if isinstance(history.pop()["content"], list):
                specs.pop()
            continue
        cmd = [ENGINE, model, "--tokens", ",".join(map(str, ids)), "-n", str(n), "--ctx", str(ctx), "--eos", str(eos), "--warmup"]
        if specs:
            cmd += ["--vision", VISION] + sum((["--image", sp.replace(" ", ",")] for sp in specs), [])
        if mode != "plain":
            cmd += ["--draft", draft] + (["--tree"] if mode == "tree" else [])
        if ane:
            cmd += ["--ane-auto", ane]
        if decoding() != "greedy":
            cmd += sum(([k, str(v)] for k, v in samp.items()), []) + ["--seed", str(seed if seed is not None else random.getrandbits(31))]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, in_think = [], thinking
        shown = ""
        if in_think:
            sys.stdout.write(DIM)
        try:
            for line in p.stdout:
                t = int(line)
                if t == eos:
                    break
                out.append(t)
                if t == think_end:
                    in_think = False
                    sys.stdout.write(RESET + "\n")
                    shown = tok.decode(out)
                    continue
                text = tok.decode(out)
                sys.stdout.write(text[len(shown):])
                sys.stdout.flush()
                shown = text
        except KeyboardInterrupt:
            p.kill()
        err = p.communicate()[1]
        sys.stdout.write(RESET + "\n")
        if p.returncode not in (0, None, -9):
            print(err.strip())
            if isinstance(history.pop()["content"], list):
                specs.pop()
            continue
        reply = tok.decode(out[out.index(think_end) + 1:] if think_end in out else out).strip()
        history.append({"role": "assistant", "content": reply})
        print(f"{CYAN}{stats(err)}{RESET}")


if __name__ == "__main__":
    main()
