# apple-m5-max/lfm3-dense

Batch-size-1 inference for LFM3-1.7B on the Apple M5 Max with DFlash2 speculative decoding: one Metal file of kernels
(`lfm.metal`), one Objective-C++ file that runs the model (`lfm.mm`), `lfm.py` for conversion and checks, and a
terminal chat (`chat.py`). The engine keeps the contract in [ENGINE.md](../../../ENGINE.md), so `server/` and
`bench/` drive it. Setup: the repository's [README](../../../README.md).

## Running

```bash
.venv/bin/python chat.py                 # the target with the DFlash2 drafter's tree (defaults.json)
.venv/bin/python chat.py --plain         # no drafter
.venv/bin/python chat.py --no-think      # thinking off
.venv/bin/python lfm.py run models/lfm3-1.7b-qad-q4.bin --draft models/lfm3-1.7b-dflash2-q4g32-mix48k.bin --tree "What is C. elegans?"
```

The engine itself takes and prints token ids:

```bash
./lfm models/lfm3-1.7b-qad-q4.bin --tokens 1,2,3 -n 128 --draft models/lfm3-1.7b-dflash2-q4g32-mix48k.bin --tree
./lfm models/lfm3-1.7b-qad-q4.bin ... --temp 0.1 --top-k 50 --repeat-penalty 1.1 --seed 1     # the model card's sampling
```

A DFlash2 drafter runs with `--tree` (15 nodes by default, `--nodes N`); `chat.py`'s `/chain` mode is for other
drafters.

## Converting

```bash
# the target: the GGUF's 4-bit values kept exactly; the checkpoint folder gives the configuration
.venv/bin/python lfm.py convert models/LFM3-1.7B-QAD-Q4_0.gguf models/lfm3-1.7b-qad-q4.bin models/LFM3-1.7B
# the drafter: its matrices in 4 bits (32 values a scale, as Q4_0), its head on the 49,152 most frequent tokens
.venv/bin/python lfm.py convert models/LFM3-1.7B-DFlash2-Q4_0.gguf models/lfm3-1.7b-dflash2-q4g32-mix48k.bin \
  --q4 --group 32 --sym --vocab 49152 token_freq_mix.npy models/LFM3-1.7B
```

- `token_freq_mix.npy`: token counts over chat, math and code text, which pick the drafter's vocabulary
  (SHA-256 `ad0b5eac2e21c3e79fec0a35472c3db936a4771faa6681928bff1d40b9ea146a`).
- `--vocab K`: the size of the drafter's head. On this machine 40k to 56k are level; 32k and the full vocabulary are
  1.5% and 3% slower.
- From `LFM3-1.7B-DFlash2-BF16.gguf` the same command gives the drafter the published numbers were measured with
  (SHA-256 `3f6318eb...`); the target file's is `18cb0767...`.

## Checks

```bash
uv pip install --python .venv/bin/python datasets
.venv/bin/python -c "import lfm; lfm.bench_prompts(20)"     # the checks' prompts, once: models/bench_prompts.json
D=models/lfm3-1.7b-dflash2-q4g32-mix48k.bin
.venv/bin/python ../../../tests/sampling_check.py ./lfm models/lfm3-1.7b-qad-q4.bin --draft $D --tree   # sampling against the exact distribution
.venv/bin/python ../../../tests/serve_check.py ./lfm models/lfm3-1.7b-qad-q4.bin --draft $D --tree      # --serve against one-shot runs
```

Both end with `PASS`. Greedy decoding with the drafter gives the target's own greedy tokens except where two tokens
are within fp16 rounding of each other; from such a point a reply continues differently (`lfm.py check-draft MODEL
DRAFT` shows where).

The benchmark: [bench/](../../../bench/README.md).
