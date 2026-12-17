"""chat.py: a minimal terminal chat on the lfm-m5 engine, with the speed of every turn
(apple-m4-max's chat.py, with this engine's defaults).

  .venv/bin/python chat.py                 # LFM3-1.7B QAD Q4_0, the DFlash2 drafter, draft tree (15 nodes)
  .venv/bin/python chat.py --chain         # speculative with a chain instead of the tree
  .venv/bin/python chat.py --plain         # no drafter
  .venv/bin/python chat.py --model M.bin --draft D.bin --ctx 32768 [-n 1024] --no-think
  .venv/bin/python chat.py --ane 'models/ane/L%d_lut4km_s%d.mlpackage'   # prefill split with the Neural Engine

Commands: /reset (new conversation), /think (thinking on / off), /plain, /chain, /tree, /quit.
Each turn runs the engine on the whole conversation (LFM3's chat template), streams the reply
(reasoning dimmed) and prints prefill and decode time and speed, and the drafts' acceptance.
A reply runs until the model ends it (or Ctrl-C), up to the context: --ctx tokens of conversation
and reply together (default 16384; the drafter was trained on 32k; about 30 KB of KV cache per
token). -n caps the reply instead.
"""
import os
import re
import readline  # noqa: F401  (line editing and history for input())
import subprocess
import sys

from lfm import ENGINE, HERE, chat_template, tokenizer

DIM, CYAN, BOLD, RESET = "\033[2m", "\033[36m", "\033[1m", "\033[0m"


def stats(err):
    """The engine's timing lines (stderr) as one summary: prefill and decode speed, then acceptance."""
    def find(pat):
        m = re.search(pat, err)
        return m.groups() if m else None
    parts = []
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
    model = opt("--model", os.path.join(HERE, "models", "lfm3-1.7b-qad-q4.bin"))
    draft = opt("--draft", os.path.join(HERE, "models", "lfm3-1.7b-dflash2-q4g32-mix48k.bin"))
    ctx = int(opt("--ctx", 16384))
    n_cap = int(opt("-n", 0))  # 0: as long as the context allows
    ane = opt("--ane", None)  # lfm --ane-auto's models (lfm.py ane-models)
    mode = "plain" if "--plain" in args else "chain" if "--chain" in args else "tree"
    thinking = "--no-think" not in args
    tok = tokenizer(os.path.join(HERE, "models", "LFM3-1.7B"))
    eos, think_end = tok.token_to_id("<|im_end|>"), tok.token_to_id("</think>")
    history = []  # (role, text)
    print(f"{CYAN}{os.path.basename(model)}, {mode}{'' if mode == 'plain' else ' with ' + os.path.basename(draft)}, "
          f"thinking {'on' if thinking else 'off'}, {ctx}-token context. /reset /think /plain /chain /tree /quit{RESET}")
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
        if user == "/reset":
            history = []
            print(f"{CYAN}new conversation{RESET}")
            continue
        if user == "/think":
            thinking = not thinking
            print(f"{CYAN}thinking {'on' if thinking else 'off'}{RESET}")
            continue
        if user in ("/plain", "/chain", "/tree"):
            mode = user[1:]
            print(f"{CYAN}{mode}{RESET}")
            continue
        history.append(("user", user))
        ids = tok.encode(chat_template(history, thinking), add_special_tokens=False).ids
        n = ctx - len(ids) if not n_cap else min(n_cap, ctx - len(ids))
        if n <= 0:
            print(f"{CYAN}the conversation fills the {ctx}-token context: /reset, or start with a larger --ctx{RESET}")
            history.pop()
            continue
        cmd = [ENGINE, model, "--tokens", ",".join(map(str, ids)), "-n", str(n), "--ctx", str(ctx), "--eos", str(eos), "--warmup"]
        if mode != "plain":
            cmd += ["--draft", draft] + (["--tree"] if mode == "tree" else [])
        if ane:
            cmd += ["--ane-auto", ane]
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
            history.pop()
            continue
        reply = tok.decode(out[out.index(think_end) + 1:] if think_end in out else out).strip()
        history.append(("assistant", reply))
        print(f"{CYAN}{stats(err)}{RESET}")


if __name__ == "__main__":
    main()
