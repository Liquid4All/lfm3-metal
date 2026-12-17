# The engine contract

What every runtime's engine keeps, so that one set of tools can drive any of
them: `lfm.py` (checks), the benchmark in `bench/`, the chat, the server (`--serve`) and the
tests in `tests/`. A runtime may have more; it reports what it has with
`--capabilities`.

## Invocation

```
ENGINE MODEL [flags]        (one prompt, then exit)
ENGINE MODEL --serve ...    (requests on stdin until it closes)
ENGINE --capabilities       (what this engine can do, as JSON; no model needed)
```

`MODEL` is a model file of `lfm.py convert` (LFM1). The flags every engine takes:

| Flag | Meaning |
|---|---|
| `--tokens 1,2,3` | the prompt, as token ids (the chat template is the caller's) |
| `-n N` | at most N tokens, the first included |
| `--eos ID` | stop after this token |
| `--ctx N` | the context: prompt and reply together |
| `--bench P G` | a random P-token prompt, G tokens, nothing on stdout |
| `--warmup` | run the prefill once before the timed one |
| `--draft DRAFT.bin` | speculative decoding with a drafter (greedy: the output is plain greedy decoding's, up to FP16 near-ties) |
| `--dump-logits FILE` | the prefill's last logits, FP32 |
| `--verify-test M` | M rows of the verify against M decode steps |
| `--bench-verify 1,8,...` | the time of a forward over M rows |
| `--profile` | time per kernel and matmul |

Beyond these: `--tree` / `--nodes N` (a draft tree; a DFlash2 drafter needs `--tree`), the sampling flags and
`--ane-auto`. Each runtime's README lists its own.

## Output

**stdout:** the generated token ids, one a line, as they are produced; the
first is the token after the prompt.

**stderr:** the timing lines, in these formats (`lfm.py` and the server parse
them):

```
prefill: 512 tokens in 141.3 ms (3624 tok/s)
cache: 480 of 512 prompt tokens reused                       (a prefix cache)
decode:  127 tokens in 154.2 ms (823.6 tok/s)
tree: 2 of 15 cycles ended off the chain                    (a draft tree)
speculative: 28 cycles, 4.54 tokens per verify; per cycle ...
```

Anything else on stderr (warnings, profiles, `split prefill: ...`) is for
people and is not parsed.

## `--capabilities`

One line of JSON on stdout. Keys (absent means no):

| Key | Meaning |
|---|---|
| `runtime` | `<chip>/<architecture>` |
| `protocol` | the version of the `--serve` protocol below (1) |
| `serve`, `cancel` | `--serve`; a line on stdin cancels a request |
| `speculative`, `tree` | `--draft`; `--tree` |
| `sampling`, `penalty`, `grammar`, `prefix_cache` | a request's temperature / top-k / top-p / min-p; repetition penalty; JSON grammars; reuse of a prompt's prefix across requests |
| `top_k_max` | the largest top-k it samples from |
| `vmax` | the most rows a verify takes |
| `neural_engine_prefill`, `npu` | the extra units it can use |
| `vision` | pictures: `--vision FILE` (the vision tower), `--image FILE,W,H,HB,WB`, and `image` lines in `--serve` |

A caller takes an engine without the flag as having everything above.

## `--serve`, protocol 1

The engine loads the model, warms up, then reads requests from stdin, one a
line, and answers each before reading the next:

```
N EOS ID,ID,... [TEMP TOPK SEED [PENALTY LAST_N [GRAMMAR THINK_END TOP_P MIN_P]]]
```

- `N`, `EOS`: as `-n` and `--eos` (`-1`: none). `ID,...`: the whole prompt.
- `TEMP` (0: greedy), `TOPK`, `SEED`; `PENALTY` (1: none), `LAST_N`;
  `GRAMMAR` (1: the server constrains the tokens), `THINK_END` (the token after
  which the grammar starts; -1), `TOP_P` (1), `MIN_P` (0). Trailing fields may
  be left out; they take the values in brackets.

The reply, on stdout:

```
ID              one a line, as produced (none if the request failed)
...
end
<timing lines, as above>
done
```

- **A request the engine cannot do** (a feature `--capabilities` does not
  list, a prompt and reply longer than `--ctx`): `error: ...`, then `end`,
  `done`, and no tokens. The engine never ignores a field it cannot honour.
- **Cancel** (`cancel`): any line written while a request generates stops it
  at the engine's next step; the tokens until then still come, then `end`,
  the timing lines and `done`. The server writes `x`.
- **Pictures** (`vision`): `image FILE W H HB WB` lines before a request line are that request's pictures, in
  prompt order. FILE holds the decoded pixels, uint8 RGB, W x H; HB x WB is the processor's grid (multiples of 32
  pixels), and the picture takes the next (HB / 32) (WB / 32) `<|image|>` rows of the prompt. The caller decodes the
  picture, works out the grid and expands the template's `<|image|>`; the engine resizes, runs the tower and places the
  features. A count that does not match the prompt's `<|image|>` rows is an `error:`. A `vision: N features in X ms`
  timing line says what the tower did.
- **Requests are independent:** each starts from an empty state; only the
  prefix cache (`prefix_cache`) reuses an earlier request's work, and reports
  it in a `cache:` line.
- **Grammar** (`grammar`): not in these engines yet.

## What the engines here have

| | `apple-m5-max/lfm3-dense` | `apple-m5-max/lfm3-vl` |
|---|---|---|
| The flags and output above, `--capabilities`, `--serve`, cancel | ✓ | ✓ |
| Draft tree | ✓ (15 nodes by default) | ✓ |
| Sampling, repetition penalty | ✓ | ✓ |
| Prefix cache | ✓ (one slot) | ✓ (one slot) |
| Grammar | not yet | not yet |
| Pictures | – | ✓ |

`server/` (OpenAI-compatible HTTP) drives any engine with `--serve`, using what
`--capabilities` reports.

`tests/sampling_check.py ENGINE MODEL [--draft D [--tree]]` checks its sampling against the exact
distribution, and with drafts against without. `tests/serve_check.py ENGINE MODEL [--draft D [--tree]]` checks a runtime's
`--serve` against its one-shot runs: every reply the same, the errors, cancel.
