# lfm3-metal

![The chat answering a question at about 1,900 tokens per second](demo.gif)

A terminal chat for LFM3-1.7B and LFM3-VL-2B on Apple silicon, with DFlash2 speculative decoding. One Metal
engine written for batch size 1, the published GGUF files as weights.

## Run

Needs an M5-family Mac (Metal 4), Xcode's command line tools and [uv](https://docs.astral.sh/uv/).

```bash
make
uv run chat.py            # LFM3-1.7B
uv run chat.py --vision   # LFM3-VL-2B; /image PATH attaches a picture
```

The first run downloads the Q4_0 GGUF files from Hugging Face (about 1.5 GB for text, 2.4 GB for vision) and
prepares the engine's files in `models/`, which takes about a minute. `--plain` runs without the drafter,
`--greedy` with greedy decoding, `--nodes N` sets the size of the draft tree (15 by default); `uv run chat.py --help` lists the rest. The Python packages are listed in
`pyproject.toml`; uv installs them on the first run.

`token_freq_mix.npy` holds token frequencies: the drafter proposes only the most frequent 48k (text) or 96k
(vision) of the 128k tokens.

## Models

- [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)
- [LiquidAI/LFM3-1.7B-DFlash2-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF)
- [LiquidAI/LFM3-VL-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF)
- [LiquidAI/LFM3-VL-2B-DFlash2-GGUF](https://huggingface.co/LiquidAI/LFM3-VL-2B-DFlash2-GGUF)
