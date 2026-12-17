# lfm server

An OpenAI-compatible HTTP server on any runtime's engine: `server.py` runs one `ENGINE --serve`
process (ENGINE.md at the repository's root) and speaks `/v1/chat/completions` (SSE streaming or
not), `/v1/completions`, `/health`, `/props`, `/v1/models`. A client streaming through it sees the engine's own
speed.

## Run

From the repository's root, after building the runtime and putting its model files in its
`models/` (see the runtime's README), with the runtime's Python environment (`python` below:
`runtimes/<chip>/<architecture>/.venv/bin/python`):

```sh
python server/server.py                                    # this machine's runtime, QAD Q4_0 + the DFlash2 tree, 127.0.0.1:8082, 32k context
python server/server.py --runtime runtimes/apple-m5-max/lfm3-dense --port 8090 --ctx 8192
python server/server.py --model .../lfm3-1.7b-f16.bin --no-draft
```

`--runtime` (default: this machine's chip, `runtimes/<chip>/lfm3-dense`, from the CPU's brand string:
"Apple M5 Max" -> `apple-m5-max`; a chip without a runtime stops with the list) gives the engine (its `lfm`) and the
files in its `models/`: the target and the drafter its `defaults.json` names, and the tokenizer and chat template
(`LFM3-1.7B/`); `--engine`, `--model`, `--draft`, `--model-dir` override them. `--nodes N` sizes the tree (default: the
engine's, 15). A `"sampling"` object in the runtime's `defaults.json` (`temperature`, `top_k`, `top_p`, `min_p`,
`repeat_penalty`, `repeat_last_n`) is what a request gets for the fields it leaves out: `apple-m5-max/lfm3-vl` names
the model card's settings (T 0.1, top-k 50, repeat penalty 1.1). Without it a request that names nothing is decoded
greedily.

It is ready when `GET /health` says `ok` (a few seconds: the weights, the warm-up). Python needs
`tokenizers` and `jinja2` (and `xgrammar` for `response_format`).

```sh
curl localhost:8082/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hi!"}],"stream":true}'
```

## Pictures

On a runtime whose engine reports `vision` (apple-m5-max/lfm3-vl), a message's content may hold OpenAI `image_url`
parts with data URLs. The server decodes them (Pillow, in the runtime's `.venv`), works out the processor's grid from
the tokenizer folder's `processor_config.json`, expands the template's `<|image|>` and hands the engine the pixels
(ENGINE.md, "Pictures"). The timings then include `vision_n` and `vision_ms`; the chat app has a Picture button.

```sh
runtimes/apple-m5-max/lfm3-vl/.venv/bin/python server/server.py --runtime runtimes/apple-m5-max/lfm3-vl --port 8091
```

## The chat app

`http://127.0.0.1:8082/` (the server's own address) is a minimal chat app, `app/index.html` at
the repository's root: streaming replies, the thinking in a fold, tool calls, Stop, New chat, a
thinking switch, max tokens, and a **sampling** panel with what the engine can do: presets
(Greedy; LFM3 recommended, T 0.1, top-k 50, repeat penalty 1.1; Creative), temperature, top-k,
top-p, min-p, repeat penalty and its window, and the seed (random each request unless fixed; the
reply shows the one it used, so it can be replayed). It starts from the server's default sampling
(greedy without one) and then keeps what this browser last used. Under every reply,
two lines, by who measured:

- **engine** (the engine's own timing lines, passed on by the server): **prompt**, its tokens and
  how many the prefix cache supplied (an engine with one); **prefill**, the tokens prefilled and
  their tok/s; **decode**, the reply's tokens and tok/s from its first token to its last; **drafts**
  (with a drafter), tokens per verify and the acceptance, the accepted drafts of the drafter's
  block ((tokens per verify - 1) / block; the block from the drafter file's header).
- **browser** (this page's clock, from Send): **first token**, the wait for the first token
  (the request, the template, the prefill); **total**, until the last token.

The header shows the runtime, the model file, the drafter (tree or chain, block), the context and
what the engine can do (`/props`).

## What the engines can do

The server asks the engine (`ENGINE --capabilities`) and uses only what it has; `GET /props` shows it under
`capabilities`. Both engines here: chat, tools, thinking, `stop`, `max_tokens`, streaming, cancel, the draft tree,
sampling, `repeat_penalty`, a one-slot prefix cache (the next chat turn). `response_format` is answered with a 400:
these engines have no grammar support yet.

## What it does

- **Chat template**: the model's own `chat_template.jinja` (tools, thinking on by default;
  `"chat_template_kwargs": {"enable_thinking": false}` turns it off).
- **Reply**: thinking as `reasoning_content`, the answer as `content`, LFM3 tool calls as OpenAI
  `tool_calls` (`finish_reason: "tool_calls"`, arguments a JSON string). Tool results go back as
  `{"role": "tool", "tool_call_id": ..., "content": ...}`.
- **Sampling**: `temperature` (0 = greedy), `top_k` (<= 64, default 50 when sampling), `top_p`, `min_p`,
  `seed`, `repeat_penalty`, `repeat_last_n` (<= 256, default 64). As llama.cpp: the penalty, then top-k,
  then top-p and min-p on the probabilities at temperature 1, then the temperature. Speculative
  decoding keeps the sampled distribution exactly. `top_p` outside (0, 1] or `min_p` outside [0, 1]: a 400.
  A field left out takes the runtime's default (above; `GET /props` lists them under
  `default_generation_settings.sampling`), so on a runtime with defaults greedy decoding is
  `"temperature": 0, "repeat_penalty": 1`.
- **`usage`** (also on the last stream chunk with `stream_options.include_usage`), and `timings`
  (llama-server style: prompt / predicted tokens, ms, tok/s; `tokens_per_verify`).
- **`max_tokens`** optional (default: the rest of the context; `finish_reason: "length"` there),
  `stop` strings.
- **`response_format`** (`json_schema` or `json_object`): needs an engine with `grammar`; a 400 on the engines here.
- **Cancelling**: a client that closes its connection stops its generation (streaming: on the
  next write; non-streaming: checked every 8 tokens).
- **Prefix cache**: the engine keeps the last request's KV cache; a request that continues its prompt prefills only
  the rest. `usage.prompt_tokens_details.cached_tokens` and `timings.cache_n` say how many prompt tokens were reused.
- One request at a time; others wait their turn.

## Not yet

- No reasoning budget: thinking runs until the model ends it (or `max_tokens`).
- No audio, no embeddings. Pictures only on a runtime with `vision` (apple-m5-max/lfm3-vl: `image_url` data URLs).
