# apple-m5-max/lfm3-vl

LFM3-VL-2B on the Apple M5 Max with DFlash2 speculative decoding: the text engine of
[lfm3-dense](../lfm3-dense/README.md) with LFM3-VL's vision tower in the same process (`vision.h`, `vision.metal`).
Pictures go in as pixels; the engine resizes them, runs the tower and puts the features in the prompt. Videos are not
supported yet.

## Setup

```bash
cd runtimes/apple-m5-max/lfm3-vl
make
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python numpy safetensors "tokenizers<1" huggingface_hub gguf jinja2 pillow

.venv/bin/hf download LiquidAI/LFM3-VL-2B --local-dir models/LFM3-VL-2B --exclude "assets/*"
.venv/bin/hf download LiquidAI/LFM3-VL-2B-GGUF LFM3-VL-2B-QAD-Q4_0.gguf --local-dir models
.venv/bin/hf download LiquidAI/LFM3-VL-2B-DFlash2-GGUF LFM3-VL-2B-DFlash2-Q4_0.gguf --local-dir models

.venv/bin/python lfm.py convert models/LFM3-VL-2B-QAD-Q4_0.gguf models/lfm3-vl-2b-qad-q4.bin models/LFM3-VL-2B
.venv/bin/python lfm.py convert-vision models/LFM3-VL-2B models/lfm3-vl-2b-vision-f16.bin
.venv/bin/python lfm.py convert models/LFM3-VL-2B-DFlash2-Q4_0.gguf models/lfm3-vl-2b-dflash2-q4g32-mix96k.bin \
  --q4 --group 32 --sym --vocab 98304 ../lfm3-dense/token_freq_mix.npy models/LFM3-VL-2B
```

## Running

```bash
.venv/bin/python lfm.py vl models/lfm3-vl-2b-qad-q4.bin PICTURE.jpg "What is in this picture?" \
  --draft models/lfm3-vl-2b-dflash2-q4g32-mix96k.bin --tree
.venv/bin/python chat.py                 # a terminal chat (the model card's sampling; --greedy)
```

The server with pictures (OpenAI `image_url` parts with data URLs; the chat page has a Picture button), from the
repository's root:

```bash
runtimes/apple-m5-max/lfm3-vl/.venv/bin/python server/server.py --runtime runtimes/apple-m5-max/lfm3-vl --port 8091
```

## The MMSpec benchmark

`experiments/tools/mmbench.py` runs MMSpec's test split (600 samples, up to 4 turns on one picture, 1,024 tokens a
turn) with the setups of a sample back to back. The published numbers used the drafter made from the BF16 GGUF:

```bash
.venv/bin/hf download LiquidAI/LFM3-VL-2B-DFlash2-GGUF LFM3-VL-2B-DFlash2-BF16.gguf --local-dir models
.venv/bin/python lfm.py convert models/LFM3-VL-2B-DFlash2-BF16.gguf models/lfm3-vl-2b-dflash2-bf16-mix96k.bin \
  --q4 --group 32 --sym --vocab 98304 ../lfm3-dense/token_freq_mix.npy models/LFM3-VL-2B
shasum -a 256 models/lfm3-vl-2b-qad-q4.bin models/lfm3-vl-2b-dflash2-bf16-mix96k.bin   # 14abc39f3636aba3..., 15132cdb90d81f61...
.venv/bin/python experiments/tools/mmbench.py mmspec PATH/MMSpec/dataset/MMSpec mmspec_test.jsonl \
  --alt dflash2=models/lfm3-vl-2b-dflash2-bf16-mix96k.bin --setups plain-card,dflash2,dflash2-card
.venv/bin/python experiments/tools/mmbench.py summary mmspec_test.jsonl
```

`plain-card` is no drafter at the model card's sampling, `dflash2` the tree with greedy decoding, `dflash2-card` the
tree at the card's sampling. Measured on an M5 Max (AC power, idle): 388.7, 1,210.3 and 1,088.5 tok/s, 4.85 and 4.51
tokens per pass. The no-drafter number is from an earlier session than the other two; the command runs the three
together.
