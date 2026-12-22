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
from contextlib import ExitStack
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


class Worker:
    """One engine per chat, restarted on a change of drafter or interruption."""

    def __init__(self, model):
        self.model = model
        self.process = None

    def close(self):
        if self.process is not None:
            p, self.process = self.process, None
            with p:
                p.kill()

    def generate(self, args, on_token):
        if any("\t" in arg or "\n" in arg for arg in args):
            raise ValueError("chat arguments cannot contain tabs or newlines")
        try:
            if self.process is None:
                self.process = subprocess.Popen(
                    [lfm.ENGINE, self.model, "--chat"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, start_new_session=True)
            p = self.process
            p.stdin.write("\t".join(args) + "\n")
            p.stdin.flush()
            diagnostics = []
            for line in p.stdout:
                if line == "done\n":
                    return "".join(diagnostics)
                if line.strip().isdigit():
                    on_token(int(line))
                else:
                    diagnostics.append(line)
            raise RuntimeError("".join(diagnostics).strip() or "lfm exited before completing the reply")
        except BaseException:
            self.close()
            raise


def main(resources):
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
    worker = Worker(files["target"])
    resources.callback(worker.close)
    work = resources.enter_context(tempfile.TemporaryDirectory(prefix="chat_"))
    history, specs, pending = [], [], None  # the turns; the pictures in them; a picture for the next message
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
            if plain != (user == "/plain"):
                worker.close()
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
        previous_pictures = len(specs)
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
        cmd = ["--tokens", ",".join(map(str, ids)), "-n", str(ctx - len(ids)), "--ctx", str(ctx),
               "--eos", str(eos), "--warmup"]
        if specs:
            cmd += ["--vision", files["tower"]] + sum((["--image", sp.replace(" ", ",")] for sp in specs), [])
        if not plain:
            cmd += ["--draft", files["draft"], "--tree", "--nodes", str(nodes)]
        if not greedy:
            cmd += lfm.SAMPLING + ["--seed", str(seed if seed is not None else random.getrandbits(31))]
        out, shown = [], ""
        sys.stdout.write(DIM if thinking else "")

        def emit(token):
            nonlocal shown
            if token == eos:
                return
            out.append(token)
            text = tok.decode(out)
            sys.stdout.write((RESET + "\n") if token == think_end else text[len(shown):])
            sys.stdout.flush()
            shown = text

        err = ""
        try:
            err = worker.generate(cmd, emit)
        except KeyboardInterrupt:
            pass
        except (OSError, RuntimeError, ValueError) as exc:
            print(RESET + str(exc))
            history.pop()
            if vision and len(specs) > previous_pictures:
                pending = specs.pop()
            continue
        finally:
            sys.stdout.write(RESET + "\n")
        reply = tok.decode(out[out.index(think_end) + 1:] if think_end in out else out).strip()
        history.append({"role": "assistant", "content": reply} if vision else ("assistant", reply))
        print(f"{CYAN}{stats(err)}{RESET}")


if __name__ == "__main__":
    with ExitStack() as resources:
        main(resources)
