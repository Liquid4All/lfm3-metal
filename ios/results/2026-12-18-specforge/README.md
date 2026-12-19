# SpecForge bench on iPhone 17 Pro and iPhone 18 Pro, 2026-12-18

Piotr's speculative-decoding benchmark (`bench/run.py` before 4c8345a, restored in `ios/bench/`) run through the iOS
app's `bench` command, on two phones held out of the Boston farm. Runs started from 22:54 UTC on 2026-12-18 and the last
one started at 00:41 UTC on 2026-12-19.

These numbers are for the engine on main 85cf4b2, before #2 changed the kernels and dropped a weight copy, and for a
Debug build. Commits 58f4932 and 2442124 below are on that base.

## Setup

| | iPhone 17 Pro | iPhone 18 Pro |
|---|---|---|
| Model id | iPhone18,1 | iPhone19,2 |
| GPU | Apple A19 Pro GPU | Apple A20 Pro GPU |
| iOS | 27.0.1 (24A446) | 27.0.1 (24A446) |
| Farm unit | bos02-iphone-17pro-6 | bos02-iphone-18pro-5 |

- **Phones:** both on the rack's active coolers and on a charger at every run. Low Power Mode was off.
- **Build:** commit 58f4932, Debug configuration, iOS 27.0 target, signed on bos02-macstudio-m3-1. Every record
  carries the commit.
- **Target:** `models/LFM3-1.7B-QAD-Q4_0.bin` from `lfm.prepare('text')`, sha256 `18cb076755c818e2...`. That is the
  target file of Piotr's numbers.
- **Drafter:** `models/LFM3-1.7B-DFlash2-BF16.bin` from `ios/bench/bf16_drafter.py`, sha256
  `f3a8a732db8f879c764e411ca515033fc28959d9786775d09fd84d9c280c9cb7`. It is built from the BF16 GGUF, as Piotr's was.
  His file's sha256 differs (`3f6318eb...`): it came from the converter that 4c8345a removed.
- **Prompts:** `run.py`'s 50 quick prompts (10 a set), rendered by its `prompts()`. The ids hash to its `IDS_SHA256`,
  `b1e1d0644e3350785a8b3c4b7cc9a19912026809641248aaa8ecbb5714cd0359`.

## Method

`run.py`'s, on the phone:
- **Reply limit:** up to 8,192 reply tokens in a 10,240-token context, with thinking on and eos `<|im_end|>`.
- **Setups:** interleaved per prompt, with the card's sampling `--temp 0.1 --top-k 50 --repeat-penalty 1.1 --seed 1`:
  - `plain-card`: no drafter, the card's sampling,
  - `dflash2`: the drafter with a tree of 15 nodes, greedy,
  - `dflash2-card`: the drafter with the card's sampling.
- **Each run:** a fresh model load, after the charger wait and the readiness gate. The gate runs again before the
  decode: thermal state nominal, SoC die under 36 C, under one busy core.
- **Counting:** as `run.py` counts:
  - tok/s: all reply tokens of a set over all their decode time, prefill excluded,
  - tokens per verify: reply tokens over cycles.

The app wrote one record per run, 150 per phone, and the records are kept outside the repository. A record carries
`run.py`'s fields plus:
- the build, device, iOS, flags and start time,
- load and prefill times, GPU time and footprints,
- the gate's readings before the load and before the run,
- one reading of the same criteria after the run.

The tables below are the output of `python ios/bench/run.py --report <file>` on each phone's records.

## Results

iPhone 17 Pro, tok/s (tokens per verify):

| set | plain-card | dflash2 | dflash2-card |
|---|---:|---:|---:|
| mtbench | 71.0 | 230.4 (4.81) | 193.7 (4.10) |
| gsm8k | 70.6 | 281.7 (6.14) | 267.6 (5.70) |
| humaneval | 67.8 | 232.9 (5.35) | 204.2 (4.76) |
| math500 | 67.5 | 244.5 (5.86) | 214.4 (5.17) |
| mbpp | 69.8 | 242.5 (5.53) | 221.6 (5.08) |
| all | 68.9 | 243.7 (5.54) | 215.3 (4.94) |

iPhone 18 Pro, tok/s (tokens per verify):

| set | plain-card | dflash2 | dflash2-card |
|---|---:|---:|---:|
| mtbench | 106.9 | 350.2 (4.81) | 294.0 (4.10) |
| gsm8k | 106.6 | 437.0 (6.14) | 408.9 (5.70) |
| humaneval | 104.4 | 366.6 (5.35) | 321.9 (4.76) |
| math500 | 104.1 | 389.5 (5.86) | 342.2 (5.17) |
| mbpp | 105.6 | 382.9 (5.53) | 347.7 (5.08) |
| all | 105.1 | 382.7 (5.54) | 337.5 (4.94) |

`run.py` also prints "0/N same" for both drafted columns. It compares each reply with `plain-card`'s, which samples,
so the greedy and sampled drafted replies never match it.

- **Speed-up over plain-card:**
  - 17 Pro: 3.54 times with `dflash2`, 3.13 times with `dflash2-card`,
  - 18 Pro: 3.64 times with `dflash2`, 3.21 times with `dflash2-card`.
- **Same tokens on both phones:** all 150 replies have the same token ids on both phones, in all three setups. The cycles
  and accepted tokens are identical too, so the speed difference comes from the chips alone, not from the drafting.
- **Against Piotr's M5 Max numbers:** 344.5, 1,512.0 (6.15) and 1,195.9 (5.33) on all 2,320 prompts.
  - 17 Pro: 20.0%, 16.1% and 18.0% of those,
  - 18 Pro: 30.5%, 25.3% and 28.2%.

  The drafted setups lose more on the phones than plain decoding does. This is the 50-prompt quick set, not his full
  set, so the tokens per verify don't compare strictly.
- **Replies at the cap:** 9 replies a phone reached the 8,192-token cap. These are the same prompts on both phones.

| Phone | Setup | Runs | Reply tokens | Decode s | Prefill ms (median) | Load ms (median) | Gate wait s (total) | Die before run C | Die after run C | Footprint loaded MiB |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| iPhone 17 Pro | plain-card | 50 | 84448 | 1226 | 131 | 171 | 1235 | 20 to 36 | 49 to 80 | 2083 to 2115 |
| iPhone 17 Pro | dflash2 | 50 | 99409 | 408 | 130 | 206 | 1692 | 33 to 36 | 41 to 81 | 2584 to 2618 |
| iPhone 17 Pro | dflash2-card | 50 | 93973 | 437 | 131 | 204 | 1241 | 34 to 36 | 41 to 81 | 2584 to 2618 |
| iPhone 18 Pro | plain-card | 50 | 84448 | 803 | 75 | 142 | 707 | 22 to 36 | 42 to 73 | 2070 to 2102 |
| iPhone 18 Pro | dflash2 | 50 | 99409 | 260 | 71 | 164 | 707 | 32 to 36 | 40 to 84 | 2571 to 2605 |
| iPhone 18 Pro | dflash2-card | 50 | 93973 | 278 | 73 | 164 | 701 | 33 to 36 | 40 to 85 | 2572 to 2606 |

- **The gate dominates wall time:** it waited longer in total than the phones decoded.
  - 17 Pro: 4,169 s of waiting against 2,070 s of decode,
  - 18 Pro: 2,114 s against 1,341 s.

  The die reached 73 to 85 C after long replies, and the gate holds the next run until it is back under 36 C.
- **The 17 Pro was slower to finish:** it decodes slower, cools longer and finished 46 minutes after the 18 Pro (00:42 against 23:56 UTC).
- **Load:** 142 to 206 ms (median) per run.
- **Footprint after the load:** 2,070 to 2,115 MiB without the drafter and 2,571 to 2,618 MiB with it.

## Rerun with the iOS wait and no prefetch, 2026-12-19

The same bench on the same phones and files with commit 2442124. On iOS only, it waits on the command buffer instead
of spinning a core and skips the verify prefetch. Runs started from 03:22 UTC; the last one started at 04:59 UTC (17 Pro)
and 04:14 UTC (18 Pro).

iPhone 17 Pro, tok/s (tokens per verify):

| set | plain-card | dflash2 | dflash2-card |
|---|---:|---:|---:|
| mtbench | 70.9 | 243.2 (4.81) | 204.4 (4.10) |
| gsm8k | 70.7 | 302.8 (6.14) | 283.7 (5.70) |
| humaneval | 67.9 | 254.9 (5.35) | 224.1 (4.76) |
| math500 | 67.5 | 271.7 (5.86) | 238.2 (5.17) |
| mbpp | 69.8 | 264.7 (5.53) | 241.5 (5.08) |
| all | 68.9 | 265.7 (5.54) | 234.7 (4.94) |

iPhone 18 Pro, tok/s (tokens per verify):

| set | plain-card | dflash2 | dflash2-card |
|---|---:|---:|---:|
| mtbench | 106.8 | 368.8 (4.81) | 308.4 (4.10) |
| gsm8k | 106.6 | 461.1 (6.14) | 428.3 (5.70) |
| humaneval | 104.4 | 395.0 (5.35) | 346.4 (4.76) |
| math500 | 104.2 | 423.9 (5.86) | 370.4 (5.17) |
| mbpp | 105.6 | 407.3 (5.53) | 370.0 (5.08) |
| all | 105.2 | 409.6 (5.54) | 360.6 (4.94) |

- **Same tokens as the first run:** all 150 replies on each phone have the token ids of the 2026-12-18 run.
- **Faster drafted setups, same plain:**
  - 17 Pro: `dflash2` 243.7 to 265.7 (+9.0%), `dflash2-card` 215.3 to 234.7 (+9.0%),
  - 18 Pro: `dflash2` 382.7 to 409.6 (+7.0%), `dflash2-card` 337.5 to 360.6 (+6.8%).
- **Gate wait:** 3,598 s against 2,000 s of decode on the 17 Pro, 1,621 s against 1,306 s on the 18 Pro (4,169 s and
  2,114 s before).
