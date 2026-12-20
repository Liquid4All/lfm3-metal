"""The drafter bench/README.md's numbers were measured with: lfm.prepare's drafter steps, from the BF16 GGUF instead
of the Q4_0 one.

  uv run python ios/bench/bf16_drafter.py OUT
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import lfm  # noqa: E402

from huggingface_hub import hf_hub_download  # noqa: E402

k = lfm.KINDS["text"]
d = os.path.join(lfm.MODELS, k["hf"].split("/")[1])
src = hf_hub_download(k["draft"][0], "LFM3-1.7B-DFlash2-BF16.gguf", local_dir=lfm.MODELS)
cfg = lfm.json.load(open(os.path.join(d, "config.json")))
types = "".join({"conv": "c", "full_attention": "f", "sliding_attention": "s"}[t] for t in cfg["layer_types"])
embed = lfm.load_gguf_tensors(hf_hub_download(*k["target"], local_dir=lfm.MODELS), cfg, types)["embed"]
lines, tensors = lfm.load_dflash2_tensors(src)
ids = lfm.draft_vocab(np.load(os.path.join(lfm.HERE, "token_freq_mix.npy")), k["vocab"], d)
tensors["lm_head"], tensors["sel_succ"] = embed[ids], tensors["sel_succ"][ids]
tensors["dvocab"] = ids.astype(np.int32)
lfm.write_model(sys.argv[1], ["LFM1", "kind draft", *lines, f"draft_vocab {k['vocab']}", "format int4", "group 32"], tensors, True, 32)
