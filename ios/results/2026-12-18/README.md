# LFM3-1.7B on iPhone 17 Pro and iPhone 18 Pro, 2026-12-18

The engine through the iOS app in `ios/`, plain decoding and DFlash2, on two phones held out of the Boston farm.
Measured from 22:00 to 22:09 UTC.

These numbers are for the engine on main 85cf4b2, before #2 changed the kernels and dropped a weight copy, and for a
Debug build. They do not describe a later engine.

## Setup

| | iPhone 17 Pro | iPhone 18 Pro |
|---|---|---|
| Model id | iPhone18,1 | iPhone19,2 |
| GPU | Apple A19 Pro GPU (Apple10) | Apple A20 Pro GPU (Apple10, Apple11) |
| iOS | 27.0.1 (24A446) | 27.0.1 (24A446) |
| Farm unit | bos02-iphone-17pro-6 | bos02-iphone-18pro-5 |

- **Phones:** both sit on the rack's active coolers and run on a charger ("plugged in, full" at every run).
- **Build:** Xcode 27.0 (27A266a), Debug configuration, iOS 27.0 deployment target. The build was signed on
  bos02-macstudio-m3-1 and installed with devicectl.
- **Model:** `LFM3-1.7B-QAD-Q4_0.gguf` (sha256 `43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452`).
- **Drafter:** `LFM3-1.7B-DFlash2-Q4_0.gguf` (sha256 `21f902addbb3c402f022a63fc2b06f94393eccc091de3c9da7f61451ddd63707`).
- **Engine files:** made with `lfm.prepare('text')`.
- **Prompt:** the chat template around "Write a haiku about the sea.", 18 tokens, thinking on:
  `124894,124899,5922,207,22497,267,2706,24418,836,278,5046,22,124900,207,124899,63514,207,124901`.

## Method

- **Cells:** one per row below, each run `run -n 256 --warmup` with:
  - plain: no extra flags,
  - DFlash2: `--draft`, a tree of 15 nodes,
  - sampled: `--draft --temp 0.1 --top-k 50 --repeat-penalty 1.1 --seed 1`, chat.py's sampling settings with a
    fixed seed.
- **Repetitions:** 5 per phone and cell. Each run is a fresh app launch. The order is interleaved: repetition by
  repetition, phone by phone, cell by cell.
- **Waits before a run:** the app waits for the charger, then for the readiness gate before the model loads and
  again before the measured run. The gate is internal-pipette-clients': thermal state nominal, SoC die under 36 C,
  under one busy core. No run had to wait.
- **What each run reports:**
  - prefill: the 18-token prompt after a warm-up prefill,
  - decode: 255 tokens after the prefill's one,
  - tokens per verify: accepted tokens per DFlash2 cycle,
  - peak footprint: `ledger_phys_footprint_peak`.
- **Spread:** mean ± sample standard deviation over the 5 runs.

## Results

| Phone | Mode | Runs | Prefill tok/s | Decode tok/s | Tokens per verify | Peak footprint MiB | Die at the gates | Same ids every run |
|---|---|---|---|---|---|---|---|---|
| iPhone 17 Pro | plain, greedy | 5/5 | 908 ± 44 | 72.6 ± 0.1 | - | 1953 ± 0 | 19 to 23 C | yes |
| iPhone 17 Pro | DFlash2, greedy | 5/5 | 924 ± 40 | 312.4 ± 1.1 | 6.29 ± 0.00 | 2399 ± 0 | 20 to 32 C | yes |
| iPhone 17 Pro | DFlash2, sampled | 5/5 | 941 ± 56 | 257.9 ± 1.2 | 5.29 ± 0.00 | 2399 ± 0 | 21 to 32 C | yes |
| iPhone 18 Pro | plain, greedy | 5/5 | 1178 ± 5 | 109.8 ± 0.1 | - | 1943 ± 0 | 18 to 21 C | yes |
| iPhone 18 Pro | DFlash2, greedy | 5/5 | 1261 ± 57 | 470.9 ± 0.7 | 6.29 ± 0.00 | 2385 ± 0 | 19 to 27 C | yes |
| iPhone 18 Pro | DFlash2, sampled | 5/5 | 1215 ± 66 | 388.3 ± 0.8 | 5.29 ± 0.00 | 2387 ± 0 | 20 to 27 C | yes |

- **Speed-up from DFlash2:**
  - greedy: 4.3 times plain on both phones (312.4 against 72.6 tok/s, and 470.9 against 109.8 tok/s),
  - sampled: 3.5 times plain on both phones.
- **Same tokens everywhere:**
  - the greedy ids are identical on both phones, in plain and DFlash2 mode, in every run,
  - the sampled ids are identical between the phones.
- **Memory:** the drafter adds 446 MiB on the 17 Pro and 442 MiB on the 18 Pro.
- **No Mac reference:** these ids were not compared with a Mac. The engine prints wrong ids on an M3 Max, and no M5
  Mac was used.
- **One run repeated:** the first try of 17 Pro DFlash2 repetition 2 never started the app. devicectl failed with
  `CoreDeviceError 1010`, "Unexpected EOF while reading socket ID", and the launch was repeated at 22:09 UTC.

Greedy output, the same on both phones and in both modes:

```text
We need to write a haiku about the sea. A haiku is a traditional Japanese poem with three lines: typically 5 syllables in the first line, 7 in the second, and 5 in the third. Often it's about nature, seasons, etc. For the sea, we can capture waves, ocean, salt, etc. Let me craft one.

First line: 5 syllables. Something like "Waves crash on the shore" - that's 5? Waves (1) crash (1) on (1) the (1) shore (1) = 5? Actually "Waves crash on the shore" is 5 syllables? Let's count: Waves (1), crash (1), on (1), the (1), shore (1) = 5. Yes. But maybe more evocative.

Second line: 7 syllables. "The deep blue ocean sighs" - The (1) deep (1) blue (1) o- (1) cean (1) sighs (1) = 6? Let's count properly: "The deep blue ocean sighs" -> The(1) deep(1) blue(1) o(1)
```

Each run's console output is kept outside the repository: the token ids, one per line, then the app's summary
lines.
