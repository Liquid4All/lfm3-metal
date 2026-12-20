"""The quick SpecForge set (50 prompts) as the iOS app's prompts.txt: one `SET ID IDS` line a prompt, ids rendered by
run.py's prompts(). The file's text is what run.py hashes, so its sha256 is run.py's IDS_SHA256.

  uv run --with transformers python ios/bench/phone_prompts.py MODEL_DIR OUT
"""
import hashlib
import sys

import run

model, out = sys.argv[1:]
rows = run.prompts(model)  # exits unless the ids hash to IDS_SHA256
text = "".join(f"{s} {i} {','.join(map(str, t))}\n" for s in run.SETS for i, t in rows[s])
assert hashlib.sha256(text.encode()).hexdigest() == run.IDS_SHA256
open(out, "w").write(text)
print(f"{out}: {sum(map(len, rows.values()))} prompts, sha256 {run.IDS_SHA256}")
