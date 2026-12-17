# lfm3-metal

LFM3 inference for Apple silicon: a Metal engine for [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) and
[LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) with DFlash2 speculative decoding, one request at a time.

On a MacBook Pro with an M5 Max, with the model card's sampling (temperature 0.1, top-k 50, repetition penalty 1.1):

| Model (QAD Q4_0) | Benchmark | No drafter | With DFlash2 | Greedy, with DFlash2 |
|---|---|---:|---:|---:|
| LFM3-1.7B | SpecForge's five sets, 2,320 prompts | 344 tok/s | 1,196 tok/s | 1,512 tok/s |
| LFM3-VL-2B | MMSpec, 600 samples | 389 tok/s | 1,088 tok/s | 1,210 tok/s |

Decode speed, prefill excluded. [bench/](bench/README.md) and the vision runtime's README have the commands that
reproduce each row from the published model files.

## What is here

| Path | What |
|---|---|
| `runtimes/apple-m5-max/lfm3-dense/` | The text engine (`lfm.mm`, `lfm.metal`), its converter (`lfm.py`) and a terminal chat |
| `runtimes/apple-m5-max/lfm3-vl/` | The same engine with LFM3-VL's vision tower: pictures in the prompt |
| `server/`, `app/` | An OpenAI-compatible HTTP server on either engine, and a small chat page |
| `bench/` | The text benchmark: prompts, runner, table |
| `tests/` | Checks of sampling and of the server protocol against one-shot runs |
| `ENGINE.md` | The command-line contract the engines keep |

## Requirements

- A Mac with an M5-family chip. The engine uses the GPU's tensor operations of Metal 4 and was built and measured on
  an M5 Max (MacBook Pro Mac17,6, 48 GB, macOS 27). It has not been run on other chips.
- Xcode's command-line tools (`clang++`), and [uv](https://docs.astral.sh/uv/) or another way to make a Python 3.12
  environment.

## Quickstart: LFM3-1.7B

```bash
cd runtimes/apple-m5-max/lfm3-dense
make
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python numpy safetensors "tokenizers<1" huggingface_hub gguf jinja2 transformers

# the checkpoint (tokenizer, chat template, the embedding for the drafter's head), the target and the drafter
.venv/bin/hf download LiquidAI/LFM3-1.7B --local-dir models/LFM3-1.7B --exclude "assets/*"
.venv/bin/hf download LiquidAI/LFM3-1.7B-GGUF LFM3-1.7B-QAD-Q4_0.gguf --local-dir models
.venv/bin/hf download LiquidAI/LFM3-1.7B-DFlash2-GGUF LFM3-1.7B-DFlash2-Q4_0.gguf --local-dir models

# into the engine's own files (about a minute)
.venv/bin/python lfm.py convert models/LFM3-1.7B-QAD-Q4_0.gguf models/lfm3-1.7b-qad-q4.bin models/LFM3-1.7B
.venv/bin/python lfm.py convert models/LFM3-1.7B-DFlash2-Q4_0.gguf models/lfm3-1.7b-dflash2-q4g32-mix48k.bin \
  --q4 --group 32 --sym --vocab 49152 token_freq_mix.npy models/LFM3-1.7B

.venv/bin/python chat.py
```

The server, from the repository's root (then open `http://127.0.0.1:8082/`):

```bash
runtimes/apple-m5-max/lfm3-dense/.venv/bin/python server/server.py
```

LFM3-VL-2B, with pictures: [runtimes/apple-m5-max/lfm3-vl](runtimes/apple-m5-max/lfm3-vl/README.md).

## How it works, in short

- **The target** is the QAD Q4_0 model (4-bit weights), run in fp16 on the GPU. The converter keeps the GGUF's 4-bit
  values exactly.
- **The drafter** (DFlash2: 5 layers, a block of 16 positions) proposes 16 candidate tokens at each position in one
  pass; a small selector scores the candidates given the token before them, and the 15 most likely continuations form a
  tree.
- **The target verifies the whole tree in one pass** and keeps the longest path it agrees with: about 5 tokens per
  pass with sampling, 6 with greedy decoding. Greedy output is the target's own greedy output, up to fp16 near-ties;
  sampling keeps the target's distribution.
- **The drafter's output head** covers the most frequent tokens only (49,152 of 128,000 for text; `--vocab` at
  conversion, counted in `token_freq_mix.npy`). Tokens outside it are never drafted and still come from the target.

## Model files

| Hugging Face repository | File | Used as |
|---|---|---|
| `LiquidAI/LFM3-1.7B-GGUF` | `LFM3-1.7B-QAD-Q4_0.gguf` | the text target |
| `LiquidAI/LFM3-1.7B-DFlash2-GGUF` | `LFM3-1.7B-DFlash2-Q4_0.gguf` (or `-BF16`) | its drafter |
| `LiquidAI/LFM3-VL-2B-GGUF` | `LFM3-VL-2B-QAD-Q4_0.gguf` | the vision-language target |
| `LiquidAI/LFM3-VL-2B-DFlash2-GGUF` | `LFM3-VL-2B-DFlash2-Q4_0.gguf` (or `-BF16`) | its drafter |

The drafter GGUFs are in llama.cpp's draft layout. The BF16 files convert to exactly the drafter files the numbers
above were measured with; the Q4_0 files give the same speed and acceptance within run-to-run noise.
