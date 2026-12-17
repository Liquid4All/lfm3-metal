"""chat.py: a terminal chat with LFM3 and its DFlash2 drafter, with the speed of every turn.

  uv run chat.py             # LFM3-1.7B
  uv run chat.py --vision    # LFM3-VL-2B: /image PATH attaches a picture to the next message
  uv run chat.py --plain     # no drafter
  uv run chat.py --greedy    # greedy decoding (default: the model card's sampling)
  uv run chat.py --nodes 8   # the draft tree's size (default 15; up to 15 with sampling, 31 with --greedy)
  uv run chat.py --ctx 32768 --no-think --seed 1

The first run downloads the GGUF files and prepares the engine's files (lfm.py). Commands: /image PATH,
/reset, /think, /greedy, /plain, /tree, /quit. A reply runs until the model ends it (or Ctrl-C).
"""
import os
import random
import re
import readline  # noqa: F401  (line editing and history for input())
import subprocess
import sys
import tempfile

import lfm

DIM, CYAN, BOLD, RESET = "\033[2m", "\033[36m", "\033[1m", "\033[0m"
LOGO = """
        ▟▄
       ▟██▙
     ▗▄▝███▙▖          ███         ▟██                          ██▙          ███
    ▗██▙▝████▖         ███         ▀▀▀                          ▀▀▀          ███
   ▟███▛ ▝▜███▖        ███         ▄▄▄    ▄▄▄▄▄ ▗▄▄ ▄▄▄     ▄▄▄ ▄▄▄   ▗▄▄▄▄▄ ███
  ▟███▛    ▜███▙       ███         ███  ▟███▀▀█████ ███     ███ ███ ▗▟███▀▀█████
▗████▛      ▜███▙      ███         ███ ▟██▘    ▝███ ███     ███ ███ ███▘    ▝███
▜████▖      ▐█▛▀▀▘     ███         ███ ███      ▐██ ███     ███ ███▐██▌      ███
 ▝████▄    ▄▄▄▟█▘      ███         ███ ███      ▟██ ███     ███ ███▝██▙      ███
  ▝████▀▗▟████▛▘       ███▄▄▄▄▄▄▄▄▖███ ▝███▄▄▄▄▟███ ▜██▙▄▄▄▟███ ███ ▀██▙▄▄▄▄████
   ▝▀▀▗██████▛         ███████████▌▜██   ▀▜███▛▀▜██  ▀▜███▛▀███ ██▛  ▝▀████▛▀███
                                                ███
                                                ███
"""


def stats(err):
    """The engine's timing lines (stderr) as one summary."""
    parts = []
    for name, pat in (("vision", r"vision: \d+ pictures, \d+ features in ([\d.]+ ms)"),
                      ("prefill", r"prefill: \d+ tokens in [\d.]+ ms \(([\d.]+ tok/s)\)"),
                      ("decode", r"decode:\s+\d+ tokens in [\d.]+ ms \(([\d.]+ tok/s)\)"),
                      ("accepted per pass", r"speculative: \d+ cycles, ([\d.]+) tokens per verify")):
        m = re.search(pat, err)
        if m:
            parts.append(f"{name} {BOLD}{m.group(1)}{RESET}{CYAN}")
    return ", ".join(parts)


def main():
    args = sys.argv[1:]
    if "--help" in args or "-h" in args:
        return print(__doc__.strip())
    opt = lambda name, default: args[args.index(name) + 1] if name in args else default  # noqa: E731
    vision, plain, greedy, thinking = "--vision" in args, "--plain" in args, "--greedy" in args, "--no-think" not in args
    ctx, seed, nodes = int(opt("--ctx", 16384)), opt("--seed", None), int(opt("--nodes", 15))
    if not 1 <= nodes <= (31 if greedy else 15):
        sys.exit("--nodes N: 1 to 15, or up to 31 with --greedy")
    print(LOGO)
    files = lfm.prepare("vision" if vision else "text")
    tok = lfm.tokenizer(files["dir"])
    template = lfm.vl_template(files["dir"]) if vision else None
    eos, think_end = tok.token_to_id("<|im_end|>"), tok.token_to_id("</think>")
    history, specs, pending = [], [], None  # the turns; the pictures in them; a picture for the next message
    work = tempfile.mkdtemp(prefix="chat_")
    print(f"{CYAN}{os.path.basename(files['target'])}. /reset /think /greedy /plain /tree /quit{' /image PATH' if vision else ''}{RESET}")
    while True:
        try:
            user = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            return print()
        if not user:
            continue
        if user in ("/quit", "/exit"):
            return
        if user == "/reset":
            history, specs, pending = [], [], None
        elif user == "/think":
            thinking = not thinking
        elif user == "/greedy":
            if greedy and nodes > 15:
                print(f"{CYAN}sampling takes a tree of at most 15 nodes; this one has {nodes}{RESET}")
            else:
                greedy = not greedy
        elif user in ("/plain", "/tree"):
            plain = user == "/plain"
        elif user.startswith("/image ") and vision:
            try:
                pending = lfm.picture(os.path.expanduser(user[7:].strip()), os.path.join(work, f"{len(specs)}.rgb"), files["dir"])
            except Exception as e:  # noqa: BLE001
                print(f"{CYAN}{e}{RESET}")
        if user.startswith("/"):
            print(f"{CYAN}{'plain' if plain else 'tree'}, {'greedy' if greedy else 'sampling'}, thinking {'on' if thinking else 'off'}"
                  f"{', picture attached' if pending else ''}{RESET}")
            continue
        if vision:
            history.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user}] if pending else user})
            specs, pending = specs + ([pending] if pending else []), None
            ids = lfm.vl_ids(tok, template, history, specs, thinking)
        else:
            history.append(("user", user))
            ids = tok.encode(lfm.chat_template(history, thinking), add_special_tokens=False).ids
        if len(ids) >= ctx:
            print(f"{CYAN}the conversation fills the {ctx}-token context: /reset{RESET}")
            continue
        cmd = [lfm.ENGINE, files["target"], "--tokens", ",".join(map(str, ids)), "-n", str(ctx - len(ids)), "--ctx", str(ctx),
               "--eos", str(eos), "--warmup"]
        if specs:
            cmd += ["--vision", files["tower"]] + sum((["--image", sp.replace(" ", ",")] for sp in specs), [])
        if not plain:
            cmd += ["--draft", files["draft"], "--tree", "--nodes", str(nodes)]
        if not greedy:
            cmd += lfm.SAMPLING + ["--seed", str(seed if seed is not None else random.getrandbits(31))]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, shown = [], ""
        sys.stdout.write(DIM if thinking else "")
        try:
            for line in p.stdout:
                if int(line) == eos:
                    break
                out.append(int(line))
                text = tok.decode(out)
                sys.stdout.write((RESET + "\n") if out[-1] == think_end else text[len(shown):])
                sys.stdout.flush()
                shown = text
        except KeyboardInterrupt:
            p.kill()
        err = p.communicate()[1]
        sys.stdout.write(RESET + "\n")
        if p.returncode not in (0, -9):
            print(err.strip())
        reply = tok.decode(out[out.index(think_end) + 1:] if think_end in out else out).strip()
        history.append({"role": "assistant", "content": reply} if vision else ("assistant", reply))
        print(f"{CYAN}{stats(err)}{RESET}")


if __name__ == "__main__":
    main()
