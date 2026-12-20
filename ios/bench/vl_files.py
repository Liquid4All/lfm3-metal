"""The app's files for `run --vl`: the pictures as lfm.py's picture() writes them (pictureN.rgb), vl-pictures.txt
("FILE W H HB WB" a line, in prompt order) and vl-prompt.txt (the prompt's ids, thinking on, as chat.py --vision
builds them).

  uv run python ios/bench/vl_files.py OUT_DIR "question" PICTURE...
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import lfm  # noqa: E402


def main():
    out, question, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(out, exist_ok=True)
    model_dir = lfm.prepare("vision")["dir"]
    # "FILE W H HB WB" with FILE as the phone sees it (Documents/lfm3), so a space in OUT_DIR cannot shift the fields
    specs = [" ".join([f"picture{i}.rgb"] + lfm.picture(p, os.path.join(out, f"picture{i}.rgb"), model_dir).rsplit(maxsplit=4)[1:])
             for i, p in enumerate(paths)]
    tok = lfm.tokenizer(model_dir)
    content = [{"type": "image"} for _ in paths] + [{"type": "text", "text": question}]
    ids = lfm.vl_ids(tok, lfm.vl_template(model_dir), [{"role": "user", "content": content}], specs)
    assert ids.count(tok.token_to_id("<|image|>")) == sum((int(s.split()[3]) // 32) * (int(s.split()[4]) // 32) for s in specs)
    with open(os.path.join(out, "vl-pictures.txt"), "w") as f:
        f.writelines(s + "\n" for s in specs)
    with open(os.path.join(out, "vl-prompt.txt"), "w") as f:
        f.write(",".join(map(str, ids)))
    print(f"{len(specs)} pictures, {len(ids)} prompt ids in {out}")


main()
