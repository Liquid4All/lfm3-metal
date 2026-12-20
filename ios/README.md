# iOS test app

![The app answering a question at 619 tokens per second on an iPhone 18 Pro, recorded by iOS](demo.gif)

A test app that runs the engine on an iPhone through `lfm.h`. It decodes a prompt prepared on the Mac and reports
the CLI's timing lines plus memory. It has no tokenizer and no chat; pictures go through LFM3-VL (`run --vl`, below).

The bundle id is `ai.liquid.liquid-pipette`, the internal-pipette-clients app's. The farm iPhones are provisioned
for that id, and their Single App Mode launches no other. Installing this app replaces Pipette on the phone but keeps
Pipette's data. Never uninstall it, because that deletes Pipette's models and identity. Before using a farm phone,
take it off the farm: stop and mask its `pipette-mediator@<phone>` unit on bos02-gw-2. When the unit starts again,
the proxy puts Pipette back.

## Files, on the Mac

```bash
uv run python -c "import lfm; print(lfm.prepare('text'))"   # models/*.bin; the drafter needs a Hugging Face login
uv run python -c "import lfm; t = lfm.tokenizer('models/LFM3-1.7B'); \
  print(','.join(map(str, t.encode(lfm.chat_template([('user', 'Write a haiku about the sea.')]), add_special_tokens=False).ids)))" > prompt.txt
./lfm models/LFM3-1.7B-QAD-Q4_0.bin --tokens $(cat prompt.txt) -n 128 --eos 124900   # reference ids, plain
./lfm models/LFM3-1.7B-QAD-Q4_0.bin --draft models/LFM3-1.7B-DFlash2-Q4_0.bin --tree \
  --tokens $(cat prompt.txt) -n 128 --eos 124900                                       # reference ids, DFlash2
```

The reference needs an M5-family Mac: on an M3 Max the same commands print wrong ids.

## Build, install, run

```bash
(cd ios && xcodegen)   # only after editing project.yml
xcodebuild -project ios/Pipette.xcodeproj -scheme Pipette -configuration Release -destination generic/platform=iOS \
  -derivedDataPath build -allowProvisioningUpdates LFM_COMMIT=$(git describe --always --dirty) build   # team 353N5JSDGZ
xcrun devicectl device install app --device <device> build/Build/Products/Release-iphoneos/Pipette.app
xcrun devicectl device copy to --device <device> --domain-type appDataContainer \
  --domain-identifier ai.liquid.liquid-pipette --source models/LFM3-1.7B-QAD-Q4_0.bin --destination Documents/lfm3/model.bin
# the same for models/LFM3-1.7B-DFlash2-Q4_0.bin as Documents/lfm3/draft.bin, and prompt.txt
xcrun devicectl device process launch --console --terminate-existing --device <device> ai.liquid.liquid-pipette \
  run [--vl] [--draft] [-n 128] [--warmup] [--nodes 15] [--temp T --top-k K --seed S --repeat-penalty R] \
  [--max-wait 300] [--skip-thermal]
```

`--nodes` is 1 .. 31, at most 15 when sampling. Records name the build configuration: time a Release build.

First the app waits until the phone is charging, or plugged in and full, as the internal-pipette-clients app does.
Then, before the model loads and again before the run, it waits for that app's readiness gate. The gate waits until the thermal state is nominal, the SoC die is under 36 C, and under one core is busy. Both
waits poll every 3 s and fail with `device_not_ready` after `--max-wait` seconds. `--skip-thermal` waives the thermal
state and the die temperature, but not the CPU check.

The die temperature is the app's only private API. `App/Thermal.m` reads the PMU die sensors through IOHID, as
internal-pipette-clients does, because the public thermal state cannot tell a cool die from a hot one: in all 5,871
gate readings on these phones it was nominal, with the die at up to 72 C. Everything else (thermal state, charger,
CPU load, memory footprint, Metal) uses public APIs. Because of the die sensor, never submit this app to the App
Store or TestFlight.

The app is driven headless, one command per launch, and each command exits when done:
- `status` prints the build, the files, the charger, the readiness criteria and memory.
- `run` prints the token ids, the CLI's timing lines, the load time, memory and one JSON record.
- `bench` runs the SpecForge benchmark below.
- `demo` runs the recorded demo below.
- `clean` deletes `Documents/lfm3`, results included. Run it before the phone goes back to the farm.

Opened on the phone, the app shows status. Its Status, Plain, DFlash2, Bench and Clean buttons run the same commands.

The app's `--draft` is the CLI's `--draft DRAFT.bin --tree`. With the same flags, the phone's ids should match the
Mac's.

## Pictures

`run --vl` runs LFM3-VL-2B: its model (`vl-model.bin`), drafter (`vl-draft.bin`) and vision tower (`vision.bin`), and
the pictures in `vl-pictures.txt`, which take the place of the prompt's `<|image|>` rows in `vl-prompt.txt`. The app
compiles `vision.metal` when it loads the model, as the CLI does; that time is in `load_ms`. The tower's GPU time is
the `vision:` line and the record's `vision_ms`.

The phone's limit is the picture's size: a picture takes one feature per 32 x 32 pixels of its grid, and iOS discards
a GPU command buffer that runs too long. The tower commits one a layer, which lets MMSpec's largest picture (3184 x
2070, 6,500 features) run on an iPhone 17 Pro in 6.7 s, but one layer of a 48 MP photo (8064 x 6048, 16,170
features) still runs too long: the run fails with `vision: GPU error: Discarded`. The Mac runs it. Lifting this
would split a layer's attention across command buffers.

```bash
uv run python -c "import lfm; print(lfm.prepare('vision'))"   # models/LFM3-VL-2B-*.bin, mmproj-LFM3-VL-2B-F16.bin
uv run python ios/bench/vl_files.py models/vl "Describe this picture." photo.jpg   # pictureN.rgb, vl-pictures.txt, vl-prompt.txt
# copy to Documents/lfm3/: the model as vl-model.bin, the drafter as vl-draft.bin, the mmproj file as vision.bin,
# and everything in models/vl
xcrun devicectl device process launch --console --terminate-existing --device <device> ai.liquid.liquid-pipette \
  run --vl [--draft] [-n 256]
```

## The SpecForge benchmark

`bench/run.py` and `bench/specforge/` are the benchmark `bench/` held before 4c8345a: SpecForge's five sets, the
first 10 prompts of each, thinking on, up to 8,192 tokens a reply. On the phone, `bench` runs that file's three
setups, interleaved per prompt:
- `plain-card`: no drafter, the model card's sampling,
- `dflash2`: the drafter, greedy,
- `dflash2-card`: the drafter with the card's sampling.

Each run is the same as a `run`: the charger wait, the gate, the model loaded, the gate again. Each run appends one
JSON line to `Documents/lfm3/bench.jsonl` with `run.py`'s fields (`set`, `id`, `setup`, `tokens`, `n`, `seconds`,
`cycles`). The line also carries the build commit, device, iOS, flags, start time, load and prefill times, GPU time,
footprints, power, Low Power Mode, and the gate's readings before the load, before the run and after the run. Runs
already in the file are skipped, so relaunching resumes. A run matches by set, id and setup, not by build, so give
each build or drafter its own `--out`.

```bash
hf download LiquidAI/LFM3-1.7B tokenizer_config.json chat_template.jinja special_tokens_map.json \
  --local-dir models/LFM3-1.7B   # run.py renders with transformers' chat template; prepare fetches only the tokenizer
uv run --with transformers python ios/bench/phone_prompts.py models/LFM3-1.7B models/prompts.txt   # run.py's ids
uv run python ios/bench/bf16_drafter.py models/LFM3-1.7B-DFlash2-BF16.bin   # only to compare with Piotr's numbers
xcrun devicectl device copy to --device <device> --domain-type appDataContainer \
  --domain-identifier ai.liquid.liquid-pipette --source models/prompts.txt --destination Documents/lfm3/prompts.txt
# draft.bin is lfm.prepare's Q4_0 drafter; copy the BF16 one over it to compare with Piotr's numbers
xcrun devicectl device process launch --console --terminate-existing --device <device> ai.liquid.liquid-pipette \
  bench [--per N] [--out NAME] [--max-wait 300] [--skip-thermal]
xcrun devicectl device copy from --device <device> --domain-type appDataContainer \
  --domain-identifier ai.liquid.liquid-pipette --source Documents/lfm3/bench.jsonl --destination bench.jsonl
python ios/bench/run.py --report bench.jsonl   # run.py's table: per set, tok/s (tokens a verify), same as plain-card
```

`phone_prompts.py` exits unless the ids hash to `run.py`'s `IDS_SHA256`, the ids Piotr's numbers were measured on.
His numbers used a drafter made from `LFM3-1.7B-DFlash2-BF16.gguf`. `bf16_drafter.py` makes one from it with
`lfm.prepare`'s steps. Its sha256 differs from his `3f6318eb...`, because his converter was removed in 4c8345a, but
the source is the same. `lfm.prepare`'s own drafter comes from the Q4_0 GGUF, whose selector codebooks are Q8_0, so its acceptance can differ.

## The demo

`demo` shows one question the way `chat.py` does, with DFlash2, greedy, thinking on, and iOS records the app's screen
(ReplayKit) into `Documents/lfm3/demo.mp4`. The phone has no tokenizer: `demo_files.py` writes the question's prompt
ids and each token's bytes. The result lines also go to `Documents/lfm3/demo.txt`.

iOS asks "Allow screen capture in LFM3?" before it records. Nobody is at the farm phones, so the UI test
`DemoReplayKit` launches `demo` and taps Record Screen. `AllowLocalNetwork` taps Allow on the local network prompt
Pipette leaves on the farm phones, which would cover the app. The recording leaves out the status bar, and iOS writes
a frame only when the screen changes. `demo --no-record` runs without asking. Recording cost about 3% of the decode
speed on the iPhone 18 Pro.

```bash
uv run python ios/bench/demo_files.py models/LFM3-1.7B models \
  "A train leaves at 9:40 and travels 150 km at 60 km/h. When does it arrive?"   # models/demo.json, models/vocab.bin
# copy both to Documents/lfm3/ as above, then build, install and run in one step (UDID: devicectl list devices)
xcodebuild -project ios/Pipette.xcodeproj -scheme Pipette -configuration Release \
  -destination platform=iOS,id=<hardware UDID> -allowProvisioningUpdates -only-testing:PipetteUITests/DemoReplayKit test
xcrun devicectl device uninstall app --device <device> ai.liquid.liquid-pipette.uitests.xctrunner   # the test's runner only
xcrun devicectl device copy from --device <device> --domain-type appDataContainer \
  --domain-identifier ai.liquid.liquid-pipette --source Documents/lfm3/demo.mp4 --destination demo.mp4
ffmpeg -i demo.mp4 -an -vf "fps=30,tpad=stop_mode=clone:stop_duration=3,scale=402:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse" demo.gif
```
