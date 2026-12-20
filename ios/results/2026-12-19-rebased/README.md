# SpecForge bench on iPhone 17 Pro and iPhone 18 Pro after #2 and #3, 2026-12-19

The same bench as `2026-12-18-specforge`, on the engine after #2 (new kernels, one weight copy per model) and #3, with
a Release build and the repo's Q4_0 drafter. Runs started from 19:33 UTC. The 18 Pro finished at 20:58 UTC, the 17 Pro
at 22:22 UTC.

#4 came later. `2026-12-19-pr4` measures it on the phones: it leaves the speed and the `dflash2` ids as they are and
changes 28 of the 50 `plain-card` replies.

## Setup

| | iPhone 17 Pro | iPhone 18 Pro |
|---|---|---|
| Model id | iPhone18,1 | iPhone19,2 |
| GPU | Apple A19 Pro GPU | Apple A20 Pro GPU |
| iOS | 27.0.1 (24A446) | 27.0.1 (24A446) |
| Farm unit | bos02-iphone-17pro-7 | bos02-iphone-18pro-4 |

- **Phones:** other units of the same models than the 2026-12-18 runs, on the rack's active coolers and on a charger at
  every run. Low Power Mode was off.
- **Build:** Xcode 27.0 (27A266a), Release configuration, iOS 27.0 target, signed on bos02-macstudio-m3-1. The bench
  ran commit 7e0d039. The BF16 pass and the A/B runs ran a local build of it (9384d52, not pushed) that adds an
  environment variable for the Mac's prefetch budgets and a `--setup` filter for `bench`. Every record carries the
  commit and the configuration.
- **Target:** `models/LFM3-1.7B-QAD-Q4_0.bin` from `lfm.prepare('text')`, sha256 `18cb076755c818e2...`, as before.
- **Drafters:**
  - Q4_0: `models/LFM3-1.7B-DFlash2-Q4_0.bin` from `lfm.prepare('text')`, sha256 `f98328815072ee4f...`,
  - BF16: `models/LFM3-1.7B-DFlash2-BF16.bin` from `ios/bench/bf16_drafter.py`, sha256 `f3a8a732db8f879c...`, the
    drafter of the earlier numbers.

  Both are int4 files of the same size. The names say which GGUF they were made from.
- **Prompts and method:** as in `2026-12-18-specforge`: `run.py`'s 50 quick prompts, three setups interleaved per
  prompt, one fresh load per run after the charger wait and the readiness gate.

## Results

`python ios/bench/run.py --report <file>`, "all" row, tok/s (tokens per verify):

| Phone | Run | plain-card | dflash2 | dflash2-card |
|---|---|---:|---:|---:|
| iPhone 17 Pro | before #2, Debug, BF16 drafter (2442124) | 68.9 | 265.7 (5.54) | 234.7 (4.94) |
| iPhone 17 Pro | after #2 and #3, Release, BF16 drafter | | 279.4 (5.50) | |
| iPhone 17 Pro | after #2 and #3, Release, Q4_0 drafter | 69.4 | 278.2 (5.49) | 247.0 (4.92) |
| iPhone 18 Pro | before #2, Debug, BF16 drafter (2442124) | 105.2 | 409.6 (5.54) | 360.6 (4.94) |
| iPhone 18 Pro | after #2 and #3, Release, BF16 drafter | | 432.7 (5.50) | |
| iPhone 18 Pro | after #2 and #3, Release, Q4_0 drafter | 105.5 | 432.0 (5.49) | 384.8 (4.92) |

Per set, Q4_0 drafter:

| set | 17 Pro plain-card | 17 Pro dflash2 | 17 Pro dflash2-card | 18 Pro plain-card | 18 Pro dflash2 | 18 Pro dflash2-card |
|---|---:|---:|---:|---:|---:|---:|
| mtbench | 71.4 | 231.3 (4.39) | 220.0 (4.20) | 107.4 | 357.0 (4.39) | 339.2 (4.20) |
| gsm8k | 71.2 | 317.5 (6.12) | 281.4 (5.37) | 107.3 | 488.9 (6.12) | 432.9 (5.37) |
| humaneval | 69.0 | 267.1 (5.32) | 238.8 (4.78) | 105.2 | 416.7 (5.32) | 373.4 (4.78) |
| math500 | 68.6 | 295.3 (5.99) | 264.0 (5.40) | 104.8 | 461.1 (5.99) | 413.8 (5.40) |
| mbpp | 69.0 | 277.9 (5.49) | 241.8 (4.85) | 105.1 | 430.8 (5.49) | 376.8 (4.85) |

- **Faster drafted setups, same plain:**
  - 17 Pro: `dflash2` +4.7%, `dflash2-card` +5.2%, `plain-card` +0.7%,
  - 18 Pro: `dflash2` +5.5%, `dflash2-card` +6.7%, `plain-card` +0.3%.

  The gain mixes the engine change, Release against Debug and other phone units: these runs do not separate them.
- **The drafter makes no difference to speed:** with the BF16 drafter `dflash2` is 279.4 and 432.7 tok/s, with the
  Q4_0 drafter 278.2 and 432.0.
- **About 1 GB less memory:** the footprint after the load is 1,070 to 1,104 MiB without the drafter and 1,498 to
  1,538 MiB with it, against 2,070 to 2,115 and 2,571 to 2,618 MiB before #2.
- **Same tokens on both phones:** all 150 replies of the bench and all 50 of the BF16 pass have the same token ids,
  cycles and accepted tokens on both phones.
- **Tokens against the earlier runs:** the new kernels round differently, and long replies part from the earlier ones.
  The phone gives no logits, so whether each split is a near tie is not checked:
  - `plain-card`: 21 of 50 replies identical (it uses no drafter),
  - `dflash2` with the same BF16 drafter: 33 of 50,
  - `dflash2` with the Q4_0 drafter against the BF16 one: 34 of 50.
- **Replies at the cap:** none reached the 8,192-token cap.

| Phone | Setup | Runs | Reply tokens | Decode s | Prefill ms (median) | Load ms (median) | Gate wait s (total) | Die before run C | Die after run C | Footprint loaded MiB |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| iPhone 17 Pro | plain-card | 50 | 90736 | 1308 | 111 | 117 | 974 | 23 to 36 | 47 to 78 | 1083 to 1104 |
| iPhone 17 Pro | dflash2 | 50 | 93550 | 336 | 118 | 144 | 1659 | 33 to 36 | 40 to 76 | 1511 to 1538 |
| iPhone 17 Pro | dflash2-card | 50 | 104635 | 424 | 116 | 145 | 944 | 34 to 36 | 40 to 77 | 1511 to 1538 |
| iPhone 18 Pro | plain-card | 50 | 90736 | 860 | 64 | 104 | 454 | 18 to 36 | 40 to 61 | 1070 to 1091 |
| iPhone 18 Pro | dflash2 | 50 | 93550 | 217 | 63 | 123 | 484 | 32 to 36 | 36 to 79 | 1498 to 1525 |
| iPhone 18 Pro | dflash2-card | 50 | 104635 | 272 | 62 | 124 | 421 | 31 to 36 | 35 to 81 | 1498 to 1525 |

- **The gate still takes as long as the decode:** 3,577 s of waiting against 2,068 s of decode on the 17 Pro, 1,359 s
  against 1,349 s on the 18 Pro.

## Prefetch and tree size, on the Q4_0 drafter

Five prompts (one a set), three interleaved rounds, the local build 9384d52. Every round gave the same token ids and
tok/s within 0.3 tok/s.

| Phone | Variant | tok/s | Tokens per verify | GPU ms per cycle |
|---|---|---:|---:|---:|
| iPhone 17 Pro | plain-card, no prefetch (the iOS default) | 71.1 | | |
| iPhone 17 Pro | plain-card, the Mac's prefetch | 69.9 (-1.7%) | | |
| iPhone 17 Pro | dflash2, no prefetch (the iOS default) | 271.4 | 5.18 | 19.07 |
| iPhone 17 Pro | dflash2, the Mac's prefetch | 257.1 (-5.3%) | 5.18 | 20.13 |
| iPhone 17 Pro | dflash2, 7 nodes | 227.4 (-16.2%) | 4.34 | 19.10 |
| iPhone 17 Pro | dflash2, 31 nodes | 267.9 (-1.3%) | 6.36 | 23.73 |
| iPhone 18 Pro | plain-card, no prefetch (the iOS default) | 107.0 | | |
| iPhone 18 Pro | plain-card, the Mac's prefetch | 105.7 (-1.2%) | | |
| iPhone 18 Pro | dflash2, no prefetch (the iOS default) | 417.8 | 5.18 | 12.38 |
| iPhone 18 Pro | dflash2, the Mac's prefetch | 392.7 (-6.0%) | 5.18 | 13.17 |
| iPhone 18 Pro | dflash2, 7 nodes | 352.0 (-15.7%) | 4.34 | 12.34 |
| iPhone 18 Pro | dflash2, 31 nodes | 399.7 (-4.3%) | 6.36 | 15.90 |

- **Prefetch stays off on iOS:** the Mac's budgets slow both setups on both phones.
- **15 nodes stays the default:** 7 nodes verifies as fast but accepts fewer tokens, 31 accepts more but a cycle takes
  24% to 28% longer.

## One short prompt

`run -n 256 --warmup` on the 18-token haiku prompt of `2026-12-18`, one run per phone and mode, Q4_0 drafter:

| Phone | Mode | Decode tok/s | Tokens per verify | Prefill ms | Footprint MiB |
|---|---|---:|---:|---:|---:|
| iPhone 17 Pro | plain | 72.8 (72.6 before) | | 28.5 (18.3 to 20.3 before) | 952 (1953 before) |
| iPhone 17 Pro | DFlash2 | 337.2 (312.4 before) | 6.29 | 17.7 | 1324 (2399 before) |
| iPhone 18 Pro | plain | 109.8 (109.8 before) | | 19.8 (15.2 to 15.4 before) | 946 (1943 before) |
| iPhone 18 Pro | DFlash2 | 516.7 (470.9 before) | 6.29 | 12.6 | 1312 (2385 before) |

- **Same tokens:** all four runs have the ids of `2026-12-18`.
- **Slower short plain prefill:** since #2, plain prefill of a few rows reads the plain weight copy, and that is slower
  than the tile copy it read before. Getting it back would cost about 1 GB, the copy #2 dropped.

The records and the console logs are kept outside the repository.
