# #4 on iPhone 17 Pro and iPhone 18 Pro, 2026-12-19

#4 (a simpler decode matvec, a concurrent start of the speculative cycle, finer verify prefetch) against main before
it, through the iOS app's `bench`, on six phones held out of the Boston farm. Runs started at 22:52 UTC on 2026-12-19;
the last phone finished at 00:00 UTC on 2026-12-20.

## Setup

- **Phones:** four iPhone 17 Pros (bos02-iphone-17pro-6 to 9, iPhone18,1, A19 Pro GPU) and two iPhone 18 Pros
  (bos02-iphone-18pro-4 and 5, iPhone19,2, A20 Pro GPU), iOS 27.0.1 (24A446), on the rack's active coolers and on a
  charger at every run. Low Power Mode was off.
- **Builds:** Release, iOS 27.0 target, Xcode 27.0 (27A266a), signed on bos02-macstudio-m3-1. Each is this branch's
  app with a `--setup` filter for `bench` (local, not pushed):
  - `base`: on main 8077661, before #4 (9384d52),
  - `qgemv`: on #4's first commit, the matvec alone (eb787f6),
  - `all`: on all of #4 (0133429). Its last commit changes prefetch chunks only, and iOS runs no prefetch, so `all`
    against `qgemv` measures the concurrent cycle start.
- **Files:** the target and the Q4_0 drafter of `2026-12-19-rebased` (sha256 `18cb076755c818e2...` and
  `f98328815072ee4f...`).
- **Prompts:** `run.py`'s 50 quick prompts, each run on one 17 Pro and one 18 Pro: prompt line i went to 17 Pro i mod 4
  and 18 Pro i mod 2.
- **Order:** on each phone, chunks of 3 prompts; each chunk ran every build on `plain-card` and `dflash2`, in the order
  base, qgemv, all, and the reverse for the next chunk. Every run is a fresh load after the charger wait and the
  readiness gate.

## Results

All 50 prompts, tok/s as `run.py` counts it (tokens per verify), and the GPU time per DFlash2 cycle:

| Phones | Setup | base | qgemv | all |
|---|---|---:|---:|---:|
| 17 Pro | plain-card | 69.5 | 69.2 (-0.4%) | 69.2 (-0.4%) |
| 17 Pro | dflash2 | 279.3 (5.49), 19.665 ms | 279.3 (5.49), 19.664 ms | 279.5 (5.49), 19.652 ms |
| 18 Pro | plain-card | 105.6 | 105.7 (+0.1%) | 105.8 (+0.2%) |
| 18 Pro | dflash2 | 431.1 (5.49), 12.736 ms | 431.4 (5.49), 12.728 ms | 431.9 (5.49), 12.713 ms |

Per phone, `all` against `base`:

| Phone | Prompts | plain-card | Same plain-card ids | dflash2 | GPU ms per cycle |
|---|---:|---:|---:|---:|---|
| 17pro-6 | 13 | -0.0% | 5/13 | -0.0% | 18.977 to 18.979 |
| 17pro-7 | 13 | -0.4% | 4/13 | +0.1% | 20.060 to 20.032 |
| 17pro-8 | 12 | -0.4% | 5/12 | -0.0% | 19.616 to 19.618 |
| 17pro-9 | 12 | -0.7% | 8/12 | +0.1% | 19.672 to 19.652 |
| 18pro-4 | 25 | +0.3% | 10/25 | +0.1% | 12.579 to 12.572 |
| 18pro-5 | 25 | +0.2% | 12/25 | +0.3% | 12.852 to 12.817 |

- **No change in speed:** `dflash2` moves 0.0% to +0.3% and `plain-card` -0.7% to +0.3%. The concurrent cycle start
  saves at most 0.035 ms of a 12.7 to 20.1 ms cycle.
- **Same DFlash2 tokens:** all 50 `dflash2` replies have the same ids in all three builds.
- **Different plain tokens:** 28 of 50 `plain-card` replies differ from `base`, first at reply token 3 to 2,136. The
  matvec alone causes all of them: `qgemv` and `all` give the same ids.
- **Same tokens on both phone models:** for every prompt and build, the 17 Pro and the 18 Pro give the same ids.
- **Memory:** peak footprint 1,521 to 1,542 MiB in every build.
- **Conditions:** no reply reached the 8,192-token cap. The die was under the gate's 36 C before every run and up to 80 C after one.
  Two runs lost their devicectl session (`CoreDeviceError 1010`) and resumed.

The records and the console logs are kept outside the repository.
