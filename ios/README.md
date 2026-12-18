# iOS test app

A test app that runs the engine on an iPhone through `lfm.h`. It decodes a prompt prepared on the Mac and reports
the CLI's timing lines plus memory. There is no tokenizer and no chat.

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
xcodebuild -project ios/Pipette.xcodeproj -scheme Pipette -destination generic/platform=iOS \
  -derivedDataPath build -allowProvisioningUpdates build   # signs for team 353N5JSDGZ
xcrun devicectl device install app --device <device> build/Build/Products/Debug-iphoneos/Pipette.app
xcrun devicectl device copy to --device <device> --domain-type appDataContainer \
  --domain-identifier ai.liquid.liquid-pipette --source models/LFM3-1.7B-QAD-Q4_0.bin --destination Documents/lfm3/model.bin
# the same for models/LFM3-1.7B-DFlash2-Q4_0.bin as Documents/lfm3/draft.bin, and prompt.txt
xcrun devicectl device process launch --console --terminate-existing --device <device> ai.liquid.liquid-pipette \
  run [--draft] [-n 128] [--warmup] [--nodes 15] [--temp T --top-k K --seed S --repeat-penalty R] \
  [--max-wait 300] [--skip-thermal]
```

First the app waits until the phone is charging, or plugged in and full, as the internal-pipette-clients app does.
Then, before the model loads and again before the run, it waits for that app's readiness gate. The gate waits until the thermal state is nominal, the SoC die is under 36 C, and under one core is busy. Both
waits poll every 3 s and fail with `device_not_ready` after `--max-wait` seconds. `--skip-thermal` waives the thermal
state and the die temperature, but not the CPU check. The die temperature comes from private IOHID sensors, so never
submit this app to the App Store or TestFlight.

The app is driven headless, one command per launch: `status` prints the files, the charger, the readiness criteria
and memory; `run` prints the token ids, the CLI's timing lines and the memory footprint; `clean` deletes
`Documents/lfm3`. Each exits when done. Opened on the phone, it shows status, and its Status, Plain, DFlash2 and Clean
buttons run the same commands. Run `clean` before the phone goes back to the farm.

The app's `--draft` is the CLI's `--draft DRAFT.bin --tree`. With the same flags, the phone's ids should match the
Mac's.
