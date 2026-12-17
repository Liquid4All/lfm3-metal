# lfm3-metal

![The chat answering a question at over 2,000 tokens per second](demo.gif)

A terminal chat for LFM3-1.7B and LFM3-VL-2B on Apple silicon, with DFlash2 speculative decoding. One Metal
engine written for batch size 1, the published GGUF files as weights.

Measured on a MacBook Pro M5 Max with the model cards' sampling (temperature 0.1, top-k 50, repetition
penalty 1.1): about 1,200 tokens per second for LFM3-1.7B and 1,090 for LFM3-VL-2B, against 344 and 389
without a drafter.

## Run

Needs an M5-family Mac (Metal 4), Xcode's command line tools and [uv](https://docs.astral.sh/uv/).

```bash
make
uv run chat.py            # LFM3-1.7B
uv run chat.py --vision   # LFM3-VL-2B; /image PATH attaches a picture
```

The first run downloads the Q4_0 GGUF files from Hugging Face (about 1.5 GB for text, 2.4 GB for vision) and
prepares the engine's files in `models/`, which takes about a minute. The models are
[LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) with its
[DFlash2 drafter](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF), and
[LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF) with
[its drafter](https://huggingface.co/LiquidAI/LFM3-VL-2B-DFlash2-GGUF). `--plain` runs without the drafter,
`--greedy` with greedy decoding; `uv run chat.py --help` lists the rest. The Python packages are listed in
`pyproject.toml`; uv installs them on the first run.

## Files

| File | What it is |
|---|---|
| `lfm.mm`, `lfm.metal` | The engine: the target model, the drafter, the draft tree and sampling, all on the GPU. |
| `vision.h`, `vision.metal` | The vision tower of LFM3-VL. |
| `lfm.py` | Downloads the GGUFs, writes the engine's files, turns a conversation into token ids. |
| `chat.py` | The terminal chat. |
| `token_freq_mix.npy` | Token frequencies: the drafter proposes only the most frequent 48k (text) or 96k (vision) of 128k tokens. |

The engine can also be run directly: `./lfm MODEL.bin --tokens 1,2,3 -n 256 --draft DRAFT.bin --tree`.
