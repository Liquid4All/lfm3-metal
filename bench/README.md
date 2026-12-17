# bench/

The text benchmark for speculative decoding: SpecForge's five sets (MT-Bench, GSM8K, HumanEval, MATH-500, MBPP),
thinking on, up to 8,192 tokens a reply.

- `specforge/*.jsonl`: the first 10 prompts of each set (50), for a quick run.
- `specforge-full/*.jsonl`: the sets whole (2,320 prompts: GSM8K 1,319, MATH-500 500, MBPP 257, HumanEval 164,
  MT-Bench 80). `build_full.py` rebuilds them from the public sources named in its docstring.
- `run.py`: the prompts through an engine, one or more setups interleaved per prompt, one JSON line a run, then the
  table. `--per N`: the first N prompts of each set. A run already in `--out` is skipped, so a stopped run resumes.

`run.py` renders each prompt with LFM3's chat template (`--model`: the checkpoint folder; transformers) and passes the
engine token ids.

## The published numbers

In `runtimes/apple-m5-max/lfm3-dense`, after the repository README's setup. The numbers were measured with the drafter
made from the BF16 GGUF:

```sh
.venv/bin/hf download LiquidAI/LFM3-1.7B-DFlash2-GGUF LFM3-1.7B-DFlash2-BF16.gguf --local-dir models
.venv/bin/python lfm.py convert models/LFM3-1.7B-DFlash2-BF16.gguf models/lfm3-1.7b-dflash2-bf16-mix48k.bin \
  --q4 --group 32 --sym --vocab 49152 token_freq_mix.npy models/LFM3-1.7B
shasum -a 256 models/lfm3-1.7b-qad-q4.bin models/lfm3-1.7b-dflash2-bf16-mix48k.bin   # 18cb076755c818e2..., 3f6318eb...
F=models/lfm3-1.7b-dflash2-bf16-mix48k.bin
C="--temp 0.1 --top-k 50 --repeat-penalty 1.1 --seed 1"
.venv/bin/python ../../../bench/run.py --prompts specforge-full --model models/LFM3-1.7B \
  --engine './lfm models/lfm3-1.7b-qad-q4.bin' \
  --setup "plain-card=$C" --setup "dflash2=--draft $F --tree" --setup "dflash2-card=--draft $F --tree $C" \
  --out specforge_full.jsonl
.venv/bin/python ../../../bench/run.py --prompts specforge-full --report specforge_full.jsonl
```

On an M5 Max (AC power, idle; about 9 hours for four setups, `--per N` for a part):

| all 2,320 prompts | tok/s | tokens per pass |
|---|---:|---:|
| no drafter, the model card's sampling | 344.5 | |
| DFlash2 tree, greedy | 1,512.0 | 6.15 |
| DFlash2 tree, the model card's sampling | 1,195.9 | 5.33 |

The no-drafter row was measured the day before the other two; the command above runs the three in one session.

## How the numbers are counted

- **tok/s:** all the reply tokens of a set over all their decode time, from the engine's own `decode:` line (prefill
  excluded).
- **tokens per pass:** reply tokens over the engine's `speculative: N cycles`.
- **same:** replies whose token ids equal the first setup's on the same prompt. Greedy speculative decoding matches
  plain greedy decoding up to fp16 near-ties, so a few long replies differ.
- Measure with the setups interleaved in one session, on AC power, on an idle machine.

Speed differs a lot between sets: math and code are easy to draft, open chat is not. Quote the `all` row.

## Sources of the prompts

GSM8K (openai/grade-school-math), MT-Bench (lm-sys/FastChat), HumanEval (openai/human-eval), MATH-500
(HuggingFaceH4/MATH-500), MBPP (google-research-datasets/mbpp), built as SpecForge's benchmarks build them
(sgl-project/SpecForge).
