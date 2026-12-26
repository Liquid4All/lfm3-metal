# lfm3-metal

![The chat answering a question at over 2,000 tokens per second](demo.gif)

A Metal 4 inference engine for LFM3-1.7B and LFM3-VL-2B on Mac and iPhone, with DFlash2 speculative decoding.
Written for batch size 1 using the published GGUF files as weights.

## Requirements

Requires Apple silicon with **Metal 4 Neural Accelerators** (`MTLGPUFamilyApple10` or newer — the per-core matrix/tensor units introduced in A19 and M5):

- **Mac**: M5 / M6 family, Xcode Command Line Tools, and [uv](https://docs.astral.sh/uv/)
- **iPhone**: iPhone 17 / 18 family (A19 / A20), iOS 27+, and Xcode

## Run (Mac)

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

## iPhone

![LFM3-1.7B running at 619 tokens per second on an iPhone 18 Pro](ios/demo.gif)

The same engine runs on iPhone (both LFM3-1.7B text and LFM3-VL-2B vision) via `lfm.h` and the iOS test app in [`ios/`](ios/README.md).

Full benchmark means (Q4_0 target & drafter, thinking on, `--nodes 15`), decode tok/s (tokens per verify):

| Device | Benchmark | plain-card | dflash2 (greedy) | dflash2-card (sampled) |
|---|---|---:|---:|---:|
| M5 Max | SpecForge (2,320 text) | 400.0 | 1,596 (5.88) | 1,353 (5.09) |
| iPhone 18 Pro | SpecForge (2,320 text) | 104.9 | 461.1 (5.88) | 395.6 (5.09) |
| M5 Max | MMSpec (600 vision) | 426.0 | 1,389 (5.00) | 1,283 (4.66) |
| iPhone 18 Pro | MMSpec (600 vision) | 106.7 | 382.9 (5.00) | 352.3 (4.66) |
| iPhone 17 Pro | SpecForge (50 quick) | 69.1 | 277.2 (5.49) | 246.0 (4.92) |

## Models

- [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)
- [LiquidAI/LFM3-1.7B-DFlash2-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF)
- [LiquidAI/LFM3-VL-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF)
- [LiquidAI/LFM3-VL-2B-DFlash2-GGUF](https://huggingface.co/LiquidAI/LFM3-VL-2B-DFlash2-GGUF)

## License

Copyright 2026 Liquid AI, Inc. The code is under the [LFM Open License v1.0](LICENSE), which does not license commercial use by companies with annual revenue of $10 million or more.

The prompts in `ios/bench/specforge/` are not Liquid AI's and keep their own terms: GSM8K (openai/grade-school-math), MT-Bench (lm-sys/FastChat), HumanEval (openai/human-eval), MATH-500 (HuggingFaceH4/MATH-500) and MBPP (google-research-datasets/mbpp), selected as in SpecForge (sgl-project/SpecForge).
