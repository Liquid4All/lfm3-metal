"""server.py: an OpenAI-compatible HTTP server on any runtime's engine (ENGINE --serve), with streaming.

  python server/server.py                                          # this machine's runtime, QAD Q4_0 + its drafter's tree, port 8082
  python server/server.py --runtime runtimes/apple-m5-max/lfm3-dense --ctx 32768
  python server/server.py --model .../lfm3-1.7b-f16.bin --no-draft   # plain decoding

The runtime (default: this machine's chip, runtimes/<chip>/lfm3-dense, from the CPU's brand string:
"Apple M5 Max" -> apple-m5-max) gives the engine (its lfm) and the model files (its models/: the target and
drafter its defaults.json names). The engine says what it can do
(`ENGINE --capabilities`, ENGINE.md at the repository's root; an engine without the flag is taken as
having everything below); the server starts it with what it has and asks it only
for that. A request for sampling or a repetition penalty from an engine that decodes greedily only
is decoded greedily, and a repetition penalty from an engine without one is left out (stderr says so
once; --strict: a 400 instead); a response_format it cannot constrain is a 400.

Endpoints: POST /v1/chat/completions (stream or not; tools; reasoning_content), POST /v1/completions
(a raw prompt), GET /health, GET /v1/models, GET /props (n_ctx, as llama-server; the default
sampling, the engine's capabilities, the drafter's block), GET / (the chat app, app/index.html).

Minimal on purpose: one engine process, one request at a time (others wait their turn), the
standard library's HTTP server. Per token the server does a pipe read and an incremental
detokenize (microseconds against the engine's ~2.7 ms a token), so the throughput is the engine's.

- Chat template: the model's own chat_template.jinja (tools, thinking), rendered with jinja2.
- Output: <think> ... </think> goes to reasoning_content, the rest to content; LFM3 tool calls
  (<tool_call><function=NAME><parameter=ARG>VALUE ...) to tool_calls (arguments as a JSON string).
- Sampling: temperature (0: greedy), top_k (<= 64, default 50 when sampling), top_p, min_p, seed,
  repeat_penalty and repeat_last_n (as llama.cpp's; <= 256, default 64). A field a request leaves out
  takes the runtime's default (its defaults.json's "sampling": the model card's settings), else greedy
  without a penalty; GET /props shows them.
- response_format json_schema / json_object: the reply (after the thinking) follows the schema,
  with speculative decoding: xgrammar gives each row of each draft tree its allowed tokens
  (the engine then runs a cycle at a time, the masks between the draft and the verify).
- Pictures (an engine with `vision`, e.g. apple-m5-max/lfm3-vl): image_url parts (data: URLs) in a message's content.
  The server decodes each (Pillow), works out the processor's grid, expands the template's <|image|> to that many rows
  and hands the engine the raw pixels ("image FILE W H HB WB" lines, ENGINE.md); the engine does the rest.
- A client that disconnects mid-stream cancels its generation; `stop` strings end it.
- usage, and llama-server style timings (the engine's prefill / decode speed and acceptance).
"""
import argparse
import base64
import glob
import io
import math
import tempfile
import json
import mmap
import os
import re
import select
import socket
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from jinja2 import nodes
from jinja2.ext import Extension, loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # the repository
TOPK_MAX = 64  # (the engine's --capabilities: top_k_max)
VMAX = 16  # the engine's largest head (verify rows): the masks' shared memory holds this many (vmax)
# An engine without --capabilities is taken as having all of these.
LEGACY_CAPS = {"runtime": "unknown", "protocol": 1, "serve": True, "cancel": True, "speculative": True, "tree": True,
               "sampling": True, "penalty": True, "grammar": True, "prefix_cache": True, "top_k_max": 64, "vmax": 16}


def draft_block(path):
    """The drafter's block (drafts a cycle) from its model file's header ("block N"), or None."""
    try:
        with open(path, "rb") as f:
            head = f.read(1 << 16).split(b"\0")[0].decode(errors="replace")
        return next((int(l.split()[1]) for l in head.splitlines() if l.startswith("block ")), None)
    except OSError:
        return None


def capabilities(exe):
    """ENGINE --capabilities (ENGINE.md), or LEGACY_CAPS for an engine that does not know the flag."""
    try:
        r = subprocess.run([exe, "--capabilities"], capture_output=True, text=True, timeout=30)
        if r.returncode == 0 and r.stdout.strip().startswith("{"):
            return json.loads(r.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    return dict(LEGACY_CAPS)


# ---------------------------------------------------------------- grammars (response_format)
class Grammar:
    """A JSON schema's grammar on one reply (xgrammar), and the engine's masks for each head: row 0 is
    the reply so far, rows 1 .. are a draft tree's (token, parent row). While the model thinks (until
    </think>) nothing is constrained; the grammar starts after it."""

    def __init__(self, compiled, vocab, think_end, thinking):
        import xgrammar as xgr
        self.xgr, self.m = xgr, xgr.GrammarMatcher(compiled, max_rollback_tokens=64)
        self.think_end, self.in_think = think_end, thinking
        self.bm = xgr.allocate_token_bitmask(VMAX, vocab)

    def accept(self, t):  # a token of the reply
        if self.in_think:
            self.in_think = t != self.think_end
        elif not self.m.is_terminated():
            self.m.accept_token(t)

    def masks(self, rows):
        """rows: [(token, parent)] of rows 1 ..; -> the masks of rows 0 .. as bytes, or None (no constraint)."""
        n = len(rows) + 1
        children = [[] for _ in range(n)]
        for r, (_, par) in enumerate(rows, 1):
            children[par].append(r)
        if self.in_think and not any(t == self.think_end for t, _ in rows):
            return None
        m, bm = self.m, self.bm

        def walk(r, thinking, valid):
            if valid and not thinking and not m.is_terminated():
                m.fill_next_token_bitmask(bm, r)
            else:  # (unconstrained, or a row no reply can reach: never accepted, its mask unused)
                bm[r].fill_(-1)
            for c in children[r]:
                t = rows[c - 1][0]
                if not valid or thinking:
                    walk(c, thinking and t != self.think_end, valid)
                elif not m.is_terminated() and m.accept_token(t):
                    walk(c, False, True)
                    m.rollback(1)
                else:
                    walk(c, False, False)
        walk(0, self.in_think, True)
        return bm[:n].numpy().tobytes()


# ---------------------------------------------------------------- engine
class Engine:
    """lfm.exe --serve: a request is "N EOS ids TEMP TOPK SEED PENALTY LAST_N"; the reply is the token ids one per line,
    "end", the timing lines, "done". Any line while it generates cancels the request."""

    def __init__(self, exe, model, ctx, caps, draft=None, tree=True, nodes=None, vision=None):
        if not caps.get("serve"):
            raise SystemExit(f"{exe} has no --serve (ENGINE.md)")
        self.caps = caps
        cmd = [exe, model, "--serve", "--ctx", str(ctx)] + (["--vision", vision] if vision and caps.get("vision") else [])
        if draft:
            cmd += ["--draft", draft] + (["--tree"] if tree and caps.get("tree") else [])
            if nodes and tree and caps.get("tree"):
                cmd += ["--nodes", str(nodes)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.lock = threading.Lock()  # one request at a time
        self.shm = None  # the grammar masks' shared memory (the engine's "lfm-masks-PID")

    def generate(self, ids, n, eos, temp, top_k, seed, cancel, penalty=1.0, last_n=64, grammar=None, top_p=1.0, min_p=0.0, images=()):
        """Yields token ids; then returns the timing lines (dict). cancel(): checked between tokens.
        grammar: a Grammar; the engine asks for each head's masks ("rows ..."), answered through shm.
        images: the pictures' "FILE W H HB WB" (raw RGB files, in prompt order)."""
        for spec in images:
            self.p.stdin.write(f"image {spec}\n")
        line = f"{n} {eos} {','.join(map(str, ids))}"
        if self.caps.get("sampling") or self.caps.get("penalty") or self.caps.get("grammar"):  # (a greedy engine: the line's first fields)
            line += (f" {temp} {top_k} {seed} {penalty} {last_n} {int(grammar is not None)} "
                     f"{grammar.think_end if grammar is not None and grammar.in_think else -1} {top_p} {min_p}")  # (the grammar starts after </think>)
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        cancelled, error = False, None
        for line in self.p.stdout:
            line = line.strip()
            if line == "end":
                break
            if line.startswith("error"):
                error = line
                continue
            if line.startswith("rows"):
                if cancelled:  # (the engine takes the "x" already sent as this reply)
                    continue
                f = list(map(int, line.split()[1:]))
                masks = grammar.masks(list(zip(f[1::2], f[2::2])))
                if masks is not None:
                    if self.shm is None:
                        self.shm = mmap.mmap(-1, VMAX * 4000 * 4, tagname=f"lfm-masks-{self.p.pid}")
                    self.shm[:len(masks)] = masks
                self.p.stdin.write("m\n" if masks is not None else "a\n")
                self.p.stdin.flush()
                continue
            if not cancelled:
                yield int(line)
                if cancel():
                    cancelled = True
                    self.p.stdin.write("x\n")  # (the engine stops at its next step; the tokens until then are dropped)
                    self.p.stdin.flush()
        report = {}
        for line in self.p.stdout:
            line = line.strip()
            if line == "done":
                break
            if m := re.match(r"prefill: (\d+) tokens in ([\d.]+) ms", line):
                report["prompt_n"], report["prompt_ms"] = int(m[1]), float(m[2])
            elif m := re.match(r"decode:\s+(\d+) tokens in ([\d.]+) ms", line):
                report["predicted_n"], report["predicted_ms"] = int(m[1]), float(m[2])
            elif m := re.match(r"speculative: (\d+) cycles, ([\d.]+) tokens per verify", line):
                report["cycles"], report["tokens_per_verify"] = int(m[1]), float(m[2])
            elif m := re.match(r"cache: (\d+) of (\d+) prompt tokens reused", line):
                report["cached"] = int(m[1])
            elif m := re.match(r"vision: (\d+) features in ([\d.]+) ms", line):
                report["vision_n"], report["vision_ms"] = int(m[1]), float(m[2])
        if error:
            raise ValueError(error)
        return report


class Detok:
    """Incremental detokenization: the text a new token adds (held back while it ends in a partial
    UTF-8 character), decoding a short window instead of everything so far."""

    def __init__(self, tok):
        self.tok, self.ids, self.prefix, self.read = tok, [], 0, 0

    def add(self, t):
        self.ids.append(t)
        before = self.tok.decode(self.ids[self.prefix:self.read], skip_special_tokens=False)
        text = self.tok.decode(self.ids[self.prefix:], skip_special_tokens=False)
        if text.endswith("�") or len(text) <= len(before):
            return ""
        self.prefix, self.read = self.read, len(self.ids)
        return text[len(before):]


# ---------------------------------------------------------------- output parsing
class Splitter:
    """The reply's text into reasoning (until </think>), content and raw tool-call blocks; a tag that
    may still be arriving is held back."""
    TAGS = ("</think>", "<tool_call>")

    def __init__(self, thinking):
        self.mode = "reason" if thinking else "content"
        self.buf, self.calls, self.lead = "", [], False  # lead: newlines right after a tag are dropped

    def feed(self, text):
        """-> list of (kind, text), kind in reason / content."""
        self.buf += text
        out = []
        while self.buf:
            if self.lead:
                self.buf = self.buf.lstrip("\n")
                if not self.buf:
                    return out
                self.lead = False
            if self.mode == "call":
                i = self.buf.find("</tool_call>")
                if i < 0:
                    return out
                self.calls.append(self.buf[:i])
                self.buf, self.mode, self.lead = self.buf[i + len("</tool_call>"):], "content", True
                continue
            # (in content a stray </think> is dropped: with thinking off the model sometimes writes one)
            tags = ("</think>",) if self.mode == "reason" else ("<tool_call>", "</think>")
            i, tag = min(((self.buf.find(t), t) for t in tags if self.buf.find(t) >= 0), default=(-1, None))
            if i >= 0:
                if i:
                    out.append((self.mode, self.buf[:i]))
                self.buf = self.buf[i + len(tag):]
                if self.mode == "reason":
                    self.mode, self.lead = "content", True
                elif tag == "<tool_call>":
                    self.mode = "call"
                continue
            keep = max((next((k for k in range(min(len(t) - 1, len(self.buf)), 0, -1) if t.startswith(self.buf[-k:])), 0) for t in tags))
            emit = self.buf[:len(self.buf) - keep]
            if emit:
                out.append((self.mode, emit))
            self.buf = self.buf[len(self.buf) - keep:]
            return out
        return out

    def flush(self):
        out = [(self.mode, self.buf)] if self.buf and self.mode != "call" else []
        if self.mode == "call" and self.buf.strip():
            self.calls.append(self.buf)
        self.buf = ""
        return out


def parse_call(block, tools):
    """<function=NAME>\\n<parameter=ARG>\\nVALUE\\n</parameter>...</function> -> an OpenAI tool call. A value
    is a string where the tool's schema says string, else JSON when it parses."""
    m = re.search(r"<function=([^>\n]+)>", block)
    if not m:
        return None
    name = m[1].strip()
    props = {}
    for t in tools or []:
        fn = t.get("function", t)
        if fn.get("name") == name:
            props = (fn.get("parameters") or {}).get("properties") or {}
    args = {}
    for pm in re.finditer(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", block, re.S):
        key, val = pm[1].strip(), pm[2]
        if (props.get(key) or {}).get("type") != "string":
            try:
                val = json.loads(val)
            except ValueError:
                pass
        args[key] = val
    return {"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


# ---------------------------------------------------------------- chat template
class Generation(Extension):
    """HF's {% generation %} ... {% endgeneration %} (marks the assistant's tokens): a pass-through here."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def load_template(model_dir):
    def raise_exception(msg):
        raise ValueError(msg)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, loopcontrols])
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, separators=None, sort_keys=False: json.dumps(
        x, indent=indent, ensure_ascii=ensure_ascii, separators=separators, sort_keys=sort_keys)
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda f: time.strftime(f)
    return env.from_string(open(os.path.join(model_dir, "chat_template.jinja"), encoding="utf-8").read())


def chat_messages(messages):
    """OpenAI messages for the template: tool-call arguments as mappings (the template wants them so)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                c = json.loads(json.dumps(c))
                fn = c.get("function", c)
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"] or "{}")
                calls.append(c)
            m["tool_calls"] = calls
        out.append(m)
    return out


# ---------------------------------------------------------------- pictures
IMAGE_MARK = "<|vision_start|><|image|><|vision_end|>"


def picture_grid(w, h, model_dir):
    """The processor's grid for a w x h picture (LFM3-VL's smart resize: multiples of 32 pixels, the area within the
    processor's shortest_edge .. longest_edge): (hb, wb) pixels, (hb / 32) (wb / 32) image rows."""
    size = json.load(open(os.path.join(model_dir, "processor_config.json"), encoding="utf-8"))["image_processor"]["size"]
    lo_px, hi_px, f = size["shortest_edge"], size["longest_edge"], 32
    hb, wb = round(h / f) * f, round(w / f) * f
    if hb * wb > hi_px:
        beta = math.sqrt(h * w / hi_px)
        hb, wb = max(f, math.floor(h / beta / f) * f), max(f, math.floor(w / beta / f) * f)
    elif hb * wb < lo_px:
        beta = math.sqrt(lo_px / (h * w))
        hb, wb = math.ceil(h * beta / f) * f, math.ceil(w * beta / f) * f
    return hb, wb


def picture_messages(messages, model_dir, workdir):
    """OpenAI image_url parts -> the template's {"type": "image"}, each picture decoded (RGB) to a raw file in workdir:
    (messages, the pictures' "FILE W H HB WB" in order). Only data: URLs."""
    out, specs = [], []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            out.append(m)
            continue
        parts = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                parts.append(part)
                continue
            url = part["image_url"]["url"] if isinstance(part.get("image_url"), dict) else part.get("image_url")
            if not isinstance(url, str) or not url.startswith("data:") or ";base64," not in url:
                raise ValueError("image_url: data URLs only (data:image/...;base64,...)")
            try:
                from PIL import Image
            except ImportError:
                raise ValueError("pictures need Pillow in the server's Python (pip install pillow)")
            try:
                im = Image.open(io.BytesIO(base64.b64decode(url.split(";base64,", 1)[1]))).convert("RGB")
            except Exception as e:  # noqa: BLE001  (not a picture: the client's)
                raise ValueError(f"image_url: {e}")
            w, h = im.size
            hb, wb = picture_grid(w, h, model_dir)
            path = os.path.join(workdir, f"{uuid.uuid4().hex}.rgb")
            with open(path, "wb") as f:
                f.write(im.tobytes())
            specs.append(f"{path} {w} {h} {hb} {wb}")
            parts.append({"type": "image"})
        out.append({**m, "content": parts})
    return out, specs


def expand_pictures(text, specs):
    """Each picture's <|image|> in the rendered template repeated for its rows."""
    pieces = text.split(IMAGE_MARK)
    if len(pieces) != len(specs) + 1:
        raise ValueError(f"{len(pieces) - 1} pictures in the prompt for {len(specs)} given")
    out = pieces[0]
    for spec, rest in zip(specs, pieces[1:]):
        hb, wb = map(int, spec.split()[3:5])
        out += "<|vision_start|>" + "<|image|>" * ((hb // 32) * (wb // 32)) + "<|vision_end|>" + rest
    return out


# ---------------------------------------------------------------- HTTP
class Server:
    def __init__(self, a):
        self.a = a
        self.tok = Tokenizer.from_file(os.path.join(a.model_dir, "tokenizer.json"))
        self.compiler, self.grammars = None, {}  # (xgrammar: loaded on the first response_format)
        self.template = load_template(a.model_dir)
        self.eos = self.tok.token_to_id("<|im_end|>")
        global TOPK_MAX, VMAX
        self.caps = capabilities(a.engine)
        self.dsamp = dict(getattr(a, "sampling", None) or {})  # (the runtime's defaults.json: what a request leaves out)
        TOPK_MAX, VMAX = int(self.caps.get("top_k_max") or 1), int(self.caps.get("vmax") or 16)
        self.engine = Engine(a.engine, a.model, a.ctx, self.caps, None if a.no_draft else a.draft, not a.no_tree, a.nodes, a.vision)
        self.work = tempfile.mkdtemp(prefix="lfm-server-")  # (the pictures' raw pixels, for the engine; each removed after its request)
        self.warned = set()
        self.ready = False

    def warm(self):
        with self.engine.lock:
            for _ in self.engine.generate(self.tok.encode("Hello").ids, 4, self.eos, 0, 1, 0, lambda: False):
                pass
        self.ready = True

    def unsupported(self, what, instead="decoding greedily"):
        """A request asks for something the engine cannot do: a 400 with --strict, else without it (said once on stderr)."""
        rt = self.caps.get("runtime", "?")
        if self.a.strict:
            raise ValueError(f"{what}: this engine ({rt}) does not have it")
        if what not in self.warned:
            self.warned.add(what)
            print(f"server: {what} asked of an engine without it ({rt}): {instead}", file=sys.stderr, flush=True)

    def sampling(self, body):
        if not self.caps.get("sampling"):
            if float(body.get("temperature", 0) or 0) > 0 or (body.get("top_p") is not None and float(body["top_p"]) < 1) or \
                    float(body.get("min_p") or 0) > 0:
                self.unsupported("sampling")
            if not self.caps.get("penalty") and float(body.get("repeat_penalty") or 1.0) != 1.0:
                self.unsupported("repeat_penalty", "without the penalty")
            return 0.0, 1, 0, 1.0, 64, 1.0, 0.0
        g = lambda k: body[k] if body.get(k) is not None else self.dsamp.get(k)  # noqa: E731  (the request's, else the runtime's default)
        temp = float(g("temperature") or 0)
        top_k = int(g("top_k") or 50)
        if top_k <= 0 or top_k > TOPK_MAX:
            top_k = TOPK_MAX  # (top_k 0 / -1 means "all" elsewhere: the engine's largest)
        top_p = float(g("top_p")) if g("top_p") is not None else 1.0
        min_p = float(g("min_p")) if g("min_p") is not None else 0.0
        if not (0 < top_p <= 1) or not (0 <= min_p <= 1):
            raise ValueError("top_p needs 0 < top_p <= 1 and min_p 0 <= min_p <= 1")
        min_p = min(min_p, 0.999)
        seed = body.get("seed")
        penalty = float(g("repeat_penalty") or 1.0)
        if penalty != 1.0 and not self.caps.get("penalty"):
            self.unsupported("repeat_penalty", "without the penalty")
            penalty = 1.0
        last_n = int(g("repeat_last_n") or 64)
        if last_n < 0 or last_n > 256:
            last_n = 256  # (-1: "the context" elsewhere; the engine looks back at most 256)
        return (temp, top_k, int(seed) if seed is not None else int.from_bytes(os.urandom(4), "little"), penalty, max(last_n, 1),
                top_p, min_p)

    def grammar(self, body, thinking):
        """response_format json_schema / json_object -> a Grammar for this reply (None: no constraint)."""
        rf = body.get("response_format") or {}
        kind = rf.get("type")
        if kind not in ("json_schema", "json_object"):
            return None
        if not self.caps.get("grammar"):
            raise ValueError(f"this engine ({self.caps.get('runtime', '?')}) cannot constrain its output")
        if os.name != "nt":
            raise ValueError("the grammar masks' shared memory is Windows-only for now (ENGINE.md)")
        import xgrammar as xgr
        if self.compiler is None:
            from transformers import AutoTokenizer
            info = xgr.TokenizerInfo.from_huggingface(AutoTokenizer.from_pretrained(self.a.model_dir), vocab_size=128000,
                                                      stop_token_ids=[self.eos])
            self.compiler = xgr.GrammarCompiler(info)
        schema = (rf.get("json_schema") or {}).get("schema") if kind == "json_schema" else None
        key = json.dumps(schema, sort_keys=True) if schema is not None else "json"
        if key not in self.grammars:
            # at most 20 whitespace characters in a row: pretty-printed JSON fits, but a greedy model can
            # not loop on whitespace forever (fp16 did: 1,500 tokens of '\t  ' and no task)
            self.grammars[key] = self.compiler.compile_json_schema(json.dumps(schema if schema is not None else {"type": "object"}),
                                                                   max_whitespace_cnt=20)
            Grammar(self.grammars[key], 128000, -1, False).masks([])  # (warm: a grammar's first masks are slow)
        return Grammar(self.grammars[key], 128000, self.tok.token_to_id("</think>"), thinking)

    def run(self, ids, body, emit, cancel, thinking=False, images=()):
        """Runs one request: emit(text) per piece of reply text; -> (finish_reason, n_tokens, timings)."""
        try:
            grammar = self.grammar(body, thinking)
        except Exception as e:  # noqa: BLE001  (a schema xgrammar cannot compile: the client's)
            raise ValueError(f"response_format: {e}")
        room = self.a.ctx - len(ids)
        if room <= 1:
            raise ValueError(f"the prompt ({len(ids)} tokens) fills the {self.a.ctx}-token context")
        n = min(int(body.get("max_tokens") or body.get("max_completion_tokens") or room), room)
        temp, top_k, seed, penalty, last_n, top_p, min_p = self.sampling(body)
        stops = body.get("stop") or []
        stops = [stops] if isinstance(stops, str) else stops
        detok, count, finish, tail = Detok(self.tok), 0, "length", ""
        stopped = [False]
        with self.engine.lock:
            gen = self.engine.generate(ids, n, self.eos, temp, top_k, seed, lambda: stopped[0] or cancel(), penalty, last_n, grammar,
                                       top_p, min_p, images)
            try:
                while True:
                    t = next(gen)
                    count += 1
                    if grammar:
                        grammar.accept(t)
                    if t == self.eos:
                        finish = "stop"
                        continue
                    if stopped[0]:
                        continue
                    piece = detok.add(t)
                    if stops and piece:
                        tail += piece
                        hit = min((i for i in (tail.find(s) for s in stops) if i >= 0), default=-1)
                        if hit >= 0:
                            emit(tail[:hit])
                            stopped[0], finish = True, "stop"
                            continue
                        keep = max(len(s) for s in stops) - 1
                        emit(tail[:max(len(tail) - keep, 0)])
                        tail = tail[max(len(tail) - keep, 0):]
                    elif piece:
                        emit(piece)
            except StopIteration as e:
                report = e.value or {}
        if tail and not stopped[0]:
            emit(tail)
        timings = {}
        if report:
            pn, pm = report.get("prompt_n", len(ids)), report.get("prompt_ms", 0.0)
            dn, dm = report.get("predicted_n", 0), report.get("predicted_ms", 0.0)
            timings = {"prompt_n": pn, "prompt_ms": pm, "prompt_per_second": pn / pm * 1e3 if pm else 0.0, "cache_n": report.get("cached", 0),
                       "predicted_n": dn, "predicted_ms": dm, "predicted_per_second": dn / dm * 1e3 if dm else 0.0}
            if "tokens_per_verify" in report:
                timings["tokens_per_verify"] = report["tokens_per_verify"]
            if "vision_ms" in report:
                timings["vision_n"], timings["vision_ms"] = report["vision_n"], report["vision_ms"]
        return finish, count, timings


def make_handler(srv):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if srv.a.verbose:
                super().log_message(fmt, *args)

        def send_json(self, code, obj):
            data = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def error(self, code, msg):
            self.send_json(code, {"error": {"message": msg, "type": "invalid_request_error" if code == 400 else "server_error", "code": code}})

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):  # the chat app (app/index.html at the repository's root)
                try:
                    data = open(os.path.join(ROOT, "app", "index.html"), "rb").read()
                except OSError:
                    return self.error(404, "no app/index.html")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                return self.wfile.write(data)
            if path == "/health":
                return self.send_json(200 if srv.ready else 503, {"status": "ok" if srv.ready else "loading model"})
            if path == "/v1/models":
                return self.send_json(200, {"object": "list", "data": [{"id": srv.a.alias, "object": "model", "owned_by": "lfm"}]})
            if path == "/props":
                return self.send_json(200, {"default_generation_settings": {"n_ctx": srv.a.ctx, "sampling": srv.dsamp}, "total_slots": 1,
                                            "model_path": srv.a.model, "chat_template": "(the model's chat_template.jinja)",
                                            "capabilities": srv.caps, "runtime": srv.caps.get("runtime", srv.a.runtime),
                                            "draft": None if srv.a.no_draft else {"file": os.path.basename(srv.a.draft),
                                                                                  "block": draft_block(srv.a.draft),
                                                                                  "tree": bool(srv.caps.get("tree")) and not srv.a.no_tree}})
            self.error(404, "not found")

        def do_POST(self):
            path = self.path.split("?")[0]
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                return self.error(400, "the body is not JSON")
            if not srv.ready:
                return self.error(503, "loading model")
            chat = path == "/v1/chat/completions"
            if not chat and path != "/v1/completions":
                return self.error(404, "not found")
            images = []
            try:
                if chat:
                    kw = dict(body.get("chat_template_kwargs") or {})
                    thinking = kw.get("enable_thinking", True)
                    tools = body.get("tools") if body.get("tool_choice") != "none" else None
                    messages = body.get("messages") or []
                    if any(isinstance(m.get("content"), list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
                           for m in messages):
                        if not srv.caps.get("vision") or not srv.a.vision:
                            return self.error(400, f"pictures: {srv.caps.get('runtime', srv.a.runtime)} has no vision tower "
                                                   "(a runtime with `vision`, e.g. runtimes/apple-m5-max/lfm3-vl)")
                        try:
                            messages, images = picture_messages(messages, srv.a.model_dir, srv.work)
                        except ValueError as e:
                            return self.error(400, str(e))
                    text = srv.template.render(messages=chat_messages(messages), tools=tools, add_generation_prompt=True,
                                               bos_token="<|startoftext|>", **kw)
                    if images:
                        text = expand_pictures(text, images)
                    ids = srv.tok.encode(text, add_special_tokens=False).ids
                else:
                    prompt = body.get("prompt", "")
                    ids = srv.tok.encode(prompt if isinstance(prompt, str) else "".join(prompt), add_special_tokens=False).ids
                    thinking, tools = False, None
            except Exception as e:  # noqa: BLE001  (template errors: the client's request)
                for spec in images:
                    os.remove(spec.split()[0])
                return self.error(400, f"template: {e}")
            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
            created, stream = int(time.time()), bool(body.get("stream"))
            include_usage = stream and (body.get("stream_options") or {}).get("include_usage", False)
            split = Splitter(thinking) if chat else None
            obj = "chat.completion.chunk" if chat else "text_completion"

            def chunk(delta=None, finish=None, extra=None):
                c = {"id": rid, "object": obj, "created": created, "model": srv.a.alias}
                if chat:
                    c["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish}]
                else:
                    c["choices"] = [{"index": 0, "text": (delta or {}).get("content", ""), "finish_reason": finish}]
                if extra:
                    c.update(extra)
                return c

            gone = [False]
            parts = {"reason": [], "content": []}
            polls = [0]

            def client_gone():
                """Not streaming: has the client closed its socket (a peek every 8 tokens)?"""
                polls[0] += 1
                if stream or polls[0] % 8:
                    return False
                try:
                    readable = select.select([self.connection], [], [], 0)[0]
                    gone[0] = bool(readable) and not self.connection.recv(1, socket.MSG_PEEK)
                except OSError:
                    gone[0] = True
                return gone[0]

            def send_sse(c):
                if gone[0]:
                    return
                try:
                    self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                except OSError:  # the client went away: cancel the generation
                    gone[0] = True

            def emit(text):
                pieces = split.feed(text) if split else [("content", text)]
                for kind, t in pieces:
                    if stream:
                        send_sse(chunk({"reasoning_content": t} if kind == "reason" else {"content": t}))
                    else:
                        parts[kind].append(t)

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                if chat:
                    send_sse(chunk({"role": "assistant", "content": ""}))
            try:
                finish, n_out, timings = srv.run(ids, body, emit, lambda: gone[0] or client_gone(), thinking, images)
            except ValueError as e:
                if stream:
                    send_sse({"error": {"message": str(e), "code": 400}})
                    return
                return self.error(400, str(e))
            finally:
                for spec in images:  # (the engine has read them)
                    os.remove(spec.split()[0])
            if split:
                for kind, t in split.flush():
                    if stream:
                        send_sse(chunk({"reasoning_content": t} if kind == "reason" else {"content": t}))
                    else:
                        parts[kind].append(t)
            calls = [c for c in (parse_call(b, tools) for b in (split.calls if split else [])) if c]
            if calls:
                finish = "tool_calls"
            usage = {"prompt_tokens": len(ids), "completion_tokens": n_out, "total_tokens": len(ids) + n_out,
                     "prompt_tokens_details": {"cached_tokens": timings.get("cache_n", 0)}}
            if stream:
                for i, c in enumerate(calls):
                    send_sse(chunk({"tool_calls": [dict(c, index=i)]}))
                send_sse(chunk({}, finish, {"timings": timings}))
                if include_usage:
                    send_sse({"id": rid, "object": obj, "created": created, "model": srv.a.alias, "choices": [], "usage": usage})
                if not gone[0]:
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except OSError:
                        pass
                return
            if chat:
                msg = {"role": "assistant", "content": "".join(parts["content"]) or (None if calls else "")}
                if parts["reason"]:
                    msg["reasoning_content"] = "".join(parts["reason"])
                if calls:
                    msg["tool_calls"] = calls
                choice = {"index": 0, "message": msg, "finish_reason": finish}
            else:
                choice = {"index": 0, "text": "".join(parts["content"]), "finish_reason": finish}
            self.send_json(200, {"id": rid, "object": "chat.completion" if chat else "text_completion", "created": created,
                                 "model": srv.a.alias, "choices": [choice], "usage": usage, "timings": timings})
    return H


def this_chip():
    """runtimes/<chip> for this machine: the CPU's brand string ("Apple M5 Max" -> apple-m5-max); None if unknown."""
    if os.name == "nt":
        return None
    try:
        brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5).stdout
    except OSError:
        return None
    return "-".join(brand.lower().split()) or None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    chip = this_chip()
    ap.add_argument("--runtime", help=f"a runtime's folder (from the repository's root): its engine and models/ (default: this machine's, "
                                      f"runtimes/{chip or '<chip>'}/lfm3-dense)")
    ap.add_argument("--model", help="default: the runtime's defaults.json, else its models/lfm3-1.7b-qad-q4.bin")
    ap.add_argument("--draft", help="default: the runtime's defaults.json")
    ap.add_argument("--no-draft", action="store_true", help="plain decoding")
    ap.add_argument("--no-tree", action="store_true", help="speculative decoding with a chain, not a tree")
    ap.add_argument("--nodes", type=int, help="draft tree nodes (default: the engine's; 10 for an engine without --capabilities)")
    ap.add_argument("--model-dir", help="tokenizer.json and chat_template.jinja (default: the runtime's defaults.json model_dir, else "
                                        "its models/LFM3-1.7B)")
    ap.add_argument("--engine", help="default: the runtime's lfm.exe or lfm")
    ap.add_argument("--strict", action="store_true", help="a 400 for sampling asked of a greedy engine, instead of greedy")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--alias", help="the model's name in /v1/models (default: the runtime's defaults.json, else lfm3-1.7b)")
    ap.add_argument("--vision", help="the vision tower (an engine with `vision`; default: the runtime's defaults.json)")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if not a.runtime:
        a.runtime = os.path.join("runtimes", chip or "<chip>", "lfm3-dense")
        if not chip or not os.path.isdir(os.path.join(ROOT, a.runtime)):
            have = sorted(os.path.relpath(d, ROOT) for d in glob.glob(os.path.join(ROOT, "runtimes", "*", "*")) if os.path.isdir(d))
            sys.exit(f"no runtime for this machine's chip ({chip or 'unknown'}); pass --runtime, one of: {', '.join(have)}")
    rt = a.runtime if os.path.isabs(a.runtime) else os.path.join(ROOT, a.runtime)
    models = os.path.join(rt, "models")
    dflt = {"model": "lfm3-1.7b-qad-q4.bin", "draft": "lfm3-1.7b-dflash2-q4g32-mix48k.bin"}
    if os.path.exists(os.path.join(rt, "defaults.json")):  # a runtime's own default target and drafter (file names in models/)
        dflt.update(json.load(open(os.path.join(rt, "defaults.json"), encoding="utf-8")))
    a.model = a.model or os.path.join(models, dflt["model"])
    a.draft = a.draft or os.path.join(models, dflt["draft"])
    a.model_dir = a.model_dir or os.path.join(models, dflt.get("model_dir", "LFM3-1.7B"))
    a.vision = a.vision or (os.path.join(models, dflt["vision"]) if dflt.get("vision") else None)
    a.alias = a.alias or dflt.get("alias", "lfm3-1.7b")
    a.sampling = dflt.get("sampling") or {}  # (what a request leaves out; none: greedy)
    a.engine = a.engine or next((e for e in (os.path.join(rt, "lfm.exe"), os.path.join(rt, "lfm")) if os.path.exists(e)),
                                os.path.join(rt, "lfm"))
    if a.nodes is None and capabilities(a.engine) == LEGACY_CAPS:
        a.nodes = 10
    with socket.socket() as probe:  # (the port first: a busy one fails here, before the engine loads)
        probe.bind((a.host, a.port))
    srv = Server(a)
    ThreadingHTTPServer.allow_reuse_address = False  # (on Windows reuse lets a second server bind a port in use)
    httpd = ThreadingHTTPServer((a.host, a.port), make_handler(srv))
    httpd.daemon_threads = True
    threading.Thread(target=srv.warm, daemon=True).start()
    spec = "" if a.no_draft else ", drafter " + ("chain" if a.no_tree or not srv.caps.get("tree") else "tree" + (f" of {a.nodes}" if a.nodes else ""))
    print(f"lfm server on http://{a.host}:{a.port} ({srv.caps.get('runtime', a.runtime)}: {os.path.basename(a.model)}{spec}, "
          f"{a.ctx}-token context; {', '.join(k for k in ('sampling', 'penalty', 'grammar', 'prefix_cache') if srv.caps.get(k)) or 'greedy only'}"
          f"{'; pictures' if a.vision and srv.caps.get('vision') else ''}"
          f"{'; a request without sampling fields: ' + ', '.join(f'{k} {v}' for k, v in srv.dsamp.items()) if srv.dsamp else ''})",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.engine.p.kill()


if __name__ == "__main__":
    main()
