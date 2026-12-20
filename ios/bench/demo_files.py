"""The app's demo files: vocab.bin (each token id's bytes, so the phone can show text) and demo.json (the question
and its prompt ids, thinking on, as chat.py builds them).

  uv run python ios/bench/demo_files.py models/LFM3-1.7B models "A train leaves at 9:40 ..."
"""
import json
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import lfm  # noqa: E402


def byte_decoder():
    """The ByteLevel pre-tokenizer's char -> byte table (GPT-2's bytes_to_unicode, inverted)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, extra = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main():
    tok_dir, out_dir, question = sys.argv[1:4]
    tok = lfm.tokenizer(tok_dir)
    spec = json.load(open(os.path.join(tok_dir, "tokenizer.json")))
    dec = byte_decoder()
    n = tok.get_vocab_size(with_added_tokens=True)
    pieces = [b""] * n
    for s, i in spec["model"]["vocab"].items():
        pieces[i] = bytes(dec[c] for c in s)
    for a in spec["added_tokens"]:
        pieces[a["id"]] = b"" if a["special"] else a["content"].encode()
    think_end, eos = tok.token_to_id("</think>"), tok.token_to_id("<|im_end|>")
    pieces[think_end] = b""  # the app switches from the reasoning to the answer on it

    prompt = tok.encode(lfm.chat_template([("user", question)]), add_special_tokens=False).ids
    sample = tok.encode("Grüße, 東京! 9:40 + 2.5 h = 12:10. ∑ x² 🙂\n\tdef f(x):\n    return x", add_special_tokens=False).ids
    for ids in (prompt, sample, list(range(n))):
        ids = [i for i in ids if i != think_end]
        want = tok.decode(ids, skip_special_tokens=True)
        got = b"".join(pieces[i] for i in ids).decode(errors="replace")  # the whole vocab in id order splits UTF-8 sequences
        assert got == want, (ids[:20], got[:80], want[:80])

    offsets = [0]
    for p in pieces:
        offsets.append(offsets[-1] + len(p))
    with open(os.path.join(out_dir, "vocab.bin"), "wb") as f:
        f.write(struct.pack(f"<{n + 2}I", n, *offsets))
        f.write(b"".join(pieces))
    with open(os.path.join(out_dir, "demo.json"), "w") as f:
        json.dump({"question": question, "prompt": prompt, "think_end": think_end, "eos": eos}, f)
    print(f"vocab.bin: {n} tokens, {offsets[-1]} bytes; demo.json: {len(prompt)} prompt tokens")


main()
