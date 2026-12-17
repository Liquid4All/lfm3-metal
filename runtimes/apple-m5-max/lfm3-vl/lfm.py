"""lfm.py: convert, run, check and benchmark the lfm Metal engine.

  python lfm.py convert models/LFM3-1.7B-QAD-GGUF/LFM3-1.7B-QAD-Q4_0.gguf models/lfm3-1.7b-qad-q4.bin   # QAD Q4_0 target
  python lfm.py convert models/LFM3-1.7B models/lfm3-1.7b-f16.bin [--q4]   # fp16 (or int4) target from Hugging Face
  python lfm.py convert models/LFM3-1.7B-DSpark-5L-b9-FullMix-Scratch-ep7 models/lfm3-1.7b-dspark-b9-5l-s7-q4g32-mix48k.bin --q4 --group 32 --sym --vocab 49152 models/token_freq_mix.npy
  python lfm.py convert-vision models/LFM3-VL-2B models/lfm3-vl-2b-vision-f16.bin   # the vision tower + projector (--vision)
  python lfm.py vl models/lfm3-vl-2b-qad-q4.bin PICTURE "question" [--no-think] [--draft D --tree]   # a question on a picture
  python lfm.py token-freq models/token_freq.npy CORPUS.parquet   # token counts for --vocab
  python lfm.py run models/lfm3-1.7b-qad-q4.bin --draft DRAFT.bin --tree "What is C. elegans?"   # engine flags pass through
  python lfm.py check models/LFM3-1.7B models/lfm3-1.7b-f16.bin   # against Hugging Face transformers
  python lfm.py check-draft MODEL.bin DRAFT.bin   # speculative vs plain greedy
  python lfm.py bench models/LFM3-1.7B models/lfm3-1.7b-f16.bin   # ours vs llama.cpp vs MLX
  python lfm.py ane-models models/lfm3-1.7b-qad-q4.bin models/ane   # FFN models for the prefill split (torch, coremltools)
  python lfm.py bench-prefill models/lfm3-1.7b-qad-q4.bin 'models/ane/L%d_lut4km_s%d.mlpackage'   # with and without it

The tokenizer and the chat templates live here (chat.py is the interactive
front end); the engine (./lfm) takes and prints token ids.
"""
import json
import os
import re
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.environ.get("LFM_ENGINE", os.path.join(HERE, "lfm"))  # (LFM_ENGINE: another build)
HEADER = 1 << 16  # bytes reserved for the text header
ALIGN = 256       # tensor alignment in the model file


# ---------------------------------------------------------------- convert

def read_safetensors(path):
    """name -> float32 array, from bf16 / f16 / f32 safetensors without torch."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    out = {}
    for name, t in header.items():
        if name == "__metadata__":
            continue
        a, b = t["data_offsets"]
        raw = data[a:b]
        if t["dtype"] == "BF16":
            x = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif t["dtype"] == "F16":
            x = raw.view(np.float16).astype(np.float32)
        elif t["dtype"] == "F32":
            x = raw.view(np.float32)
        else:
            raise SystemExit(f"unsupported dtype {t['dtype']} for {name}")
        out[name] = x.reshape(t["shape"])
    return out


QUANTIZED = ("embed", "in_proj", "out_proj", "qkvg", "o_proj", "w13", "w2", "fc", "qkv", "ctx_kv", "lm_head", "markov_w2",
             "aconv", "mconv", "sel_h")  # int4 with --q4


def pack_codes(q):
    """int4 codes [N, K] in 0..15 -> uint32 [N, K / 8], eight per word, low nibble first."""
    q = q.reshape(q.shape[0], -1, 8).astype(np.uint32)
    codes = np.zeros(q.shape[:2], np.uint32)
    for j in range(8):
        codes |= q[..., j] << (4 * j)
    return codes


def unpack_codes(codes):
    """uint32 [N, K / 8] -> int4 codes [N, K]."""
    return np.stack([(codes >> (4 * j)) & 15 for j in range(8)], -1).reshape(codes.shape[0], -1)


def quantize(w, group=64):
    """Affine int4 per group of 64 (or 32) along K (the MLX layout): w ~ s * q + b with q
    in 0..15, eight codes per uint32 (low nibble first), fp16 s and b per group."""
    N, K = w.shape
    g = w.reshape(N, K // group, group)
    lo, hi = g.min(-1), g.max(-1)
    s = np.maximum((hi - lo) / 15, 6.1e-5).astype(np.float16)  # smallest normal fp16: constant groups get q = 0
    b = lo.astype(np.float16)
    q = np.clip(np.rint((g - b[..., None].astype(np.float32)) / s[..., None].astype(np.float32)), 0, 15)
    return pack_codes(q.reshape(N, K)), s, b


def quantize_sym(w, group=32):
    """Symmetric int4 per group, as llama.cpp's Q4_0: w ~ d (q - 8), d = (the group's value of
    largest magnitude) / -8, q in 0..15; codes as quantize, fp16 d, no biases."""
    N, K = w.shape
    g = w.reshape(N, K // group, group)
    big = np.take_along_axis(g, np.abs(g).argmax(-1)[..., None], -1)[..., 0]
    d = (big / -8).astype(np.float16)
    df = d.astype(np.float32)[..., None]
    q = np.clip(np.rint(np.divide(g, df, out=np.zeros_like(g), where=df != 0)) + 8, 0, 15)
    return pack_codes(q.reshape(N, K)), d


def screen_head(embed, group, sym=True):
    """For an fp16 tied lm_head: an int4 copy for screening ("head") and a bound on each row's
    error ("head.err", fp16, rounded up): |w . x - w4 . x| <= head.err * ||x||_2. The bound is
    ||w - w4||_2 plus 1e-3 ||w4||_2 for the fp32 rounding of both dot products. sym: symmetric
    int4 (no biases: 11% fewer bytes per screen, a slightly looser bound)."""
    w = embed.astype(np.float16).astype(np.float32)  # the weights the engine rescores with
    codes, s, *b = quantize_sym(w, group) if sym else quantize(w, group)
    N, K = w.shape
    q = unpack_codes(codes).reshape(N, K // group, group).astype(np.float32)
    bias = b[0].astype(np.float32) if b else -8 * s.astype(np.float32)
    w4 = (q * s[..., None].astype(np.float32) + bias[..., None]).reshape(N, K)
    err = np.linalg.norm(w - w4, axis=1) + 1e-3 * np.linalg.norm(w4, axis=1)
    return {"head": (codes, s, *b), "head.err": err * (1 + 2.0 ** -9)}  # covers the fp16 rounding of err


def draft_vocab(freq, K, model_dir):
    """The drafter's vocabulary: every added (special) token, then the most frequent tokens by
    freq (ties by id), K in all, as sorted ids. The target still verifies over the full vocab."""
    added = [t["id"] for t in json.load(open(os.path.join(model_dir, "tokenizer.json")))["added_tokens"]]
    order = np.lexsort((np.arange(freq.size), -freq))
    rest = [t for t in order if t not in set(added)][:K - len(added)]
    return np.sort(np.array(added + rest, np.int64))


def load_tensors(src, weights=True):
    """Our tensors (names as in the model file) in float32, from a Hugging Face checkpoint."""
    cfg = json.load(open(os.path.join(src, "config.json")))
    vl = "text_config" in cfg  # a VL checkpoint (LFM3-VL): its language model, under model.language_model.
    if vl:
        cfg = {**cfg["text_config"], "tie_word_embeddings": cfg.get("tie_word_embeddings", True)}
    H = cfg["hidden_size"]
    types = "".join({"conv": "c", "full_attention": "f", "sliding_attention": "s"}[t] for t in cfg["layer_types"])
    if not weights:
        return cfg, types, None
    w = {}
    for f in sorted(f for f in os.listdir(src) if f.endswith(".safetensors")):
        w.update(read_safetensors(os.path.join(src, f)))
    if vl:
        w = {"model." + k[len("model.language_model."):]: v for k, v in w.items() if k.startswith("model.language_model.")}
    tensors = {"embed": w["model.embed_tokens.weight"], "final_norm": w["model.embedding_norm.weight"]}
    for i, t in enumerate(types):
        p, q = f"model.layers.{i}.", f"L{i}."
        for ours, theirs in (("op_norm", "operator_norm"), ("post_op_norm", "post_operator_norm"),
                             ("ffn_norm", "ffn_norm"), ("post_ffn_norm", "post_ffn_norm")):
            tensors[q + ours] = w[p + theirs + ".weight"]
        if t == "c":
            tensors[q + "in_proj"] = w[p + "conv.in_proj.weight"]
            tensors[q + "conv_w"] = w[p + "conv.conv.weight"].reshape(H, -1)
            tensors[q + "out_proj"] = w[p + "conv.out_proj.weight"]
        else:
            a = p + "self_attn."
            tensors[q + "qkvg"] = np.concatenate([w[a + n + ".weight"] for n in ("q_proj", "k_proj", "v_proj", "gate_proj")])
            tensors[q + "q_norm"], tensors[q + "k_norm"] = w[a + "q_norm.weight"], w[a + "k_norm.weight"]
            tensors[q + "o_proj"] = w[a + "o_proj.weight"]
        w1, w3 = w[p + "feed_forward.w1.weight"], w[p + "feed_forward.w3.weight"]
        tensors[q + "w13"] = np.stack([w1, w3], axis=1).reshape(-1, H)  # row 2i = w1 row i, 2i + 1 = w3 row i
        tensors[q + "w2"] = w[p + "feed_forward.w2.weight"]
    return cfg, types, tensors


def load_draft_tensors(src):
    """A DSpark drafter (Qwen3-shaped layers on the target's tapped hidden states)."""
    cfg = json.load(open(os.path.join(src, "config.json")))
    w = read_safetensors(os.path.join(src, "model.safetensors"))
    dc = cfg["dflash_config"]
    if cfg["rope_is_neox_style"] or cfg["head_dim"] != 128 or cfg["markov_head_type"] != "vanilla":
        raise SystemExit("this engine is written for DSpark drafters with interleaved RoPE, head dim 128 and a vanilla Markov head")
    lines = [f"hidden {cfg['hidden_size']}", f"layers {cfg['num_hidden_layers']}", f"heads {cfg['num_attention_heads']}",
             f"kv_heads {cfg['num_key_value_heads']}", f"head_dim {cfg['head_dim']}", f"intermediate {cfg['intermediate_size']}",
             f"vocab {cfg['vocab_size']}", "window 0", f"eps {cfg['rms_norm_eps']}", f"theta {cfg['rope_theta']}",
             f"layer_types {'f' * cfg['num_hidden_layers']}", f"block {cfg['block_size']}", f"mask {dc['mask_token_id']}",
             f"taps {','.join(map(str, dc['target_layer_ids']))}", f"markov_rank {cfg['markov_rank']}"]
    tensors = {"fc": w["fc.weight"], "hidden_norm": w["hidden_norm.weight"], "final_norm": w["norm.weight"],
               "markov_w1": w["markov_head.markov_w1.weight"], "markov_w2": w["markov_head.markov_w2.weight"]}
    if "confidence_head.proj.weight" in w:  # P(draft k survives | drafts before it accepted) = sigmoid(conf . [x_k; W1[prev]] + b)
        tensors["conf"] = np.concatenate([w["confidence_head.proj.weight"][0], w["confidence_head.proj.bias"]])
    for i in range(cfg["num_hidden_layers"]):
        p, q = f"layers.{i}.", f"L{i}."
        a = p + "self_attn."
        tensors[q + "in_norm"], tensors[q + "post_norm"] = w[p + "input_layernorm.weight"], w[p + "post_attention_layernorm.weight"]
        # one matrix for the block's q | k | v; context rows use only its k | v rows
        tensors[q + "qkv"] = np.concatenate([w[a + n + ".weight"] for n in ("q_proj", "k_proj", "v_proj")])
        tensors[q + "q_norm"], tensors[q + "k_norm"] = w[a + "q_norm.weight"], w[a + "k_norm.weight"]
        tensors[q + "o_proj"] = w[a + "o_proj.weight"]
        tensors[q + "w13"] = np.stack([w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"]], axis=1).reshape(-1, cfg["hidden_size"])
        tensors[q + "w2"] = w[p + "mlp.down_proj.weight"]
    # every layer's k | v rows as one matrix: the context rows' K / V of all layers in one matmul
    tensors["ctx_kv"] = np.concatenate([np.concatenate([w[f"layers.{i}.self_attn.{n}.weight"] for n in ("k_proj", "v_proj")])
                                        for i in range(cfg["num_hidden_layers"])])
    return lines, tensors


def load_dflash2_tensors(src):
    """A DFlash2 drafter (liquid_lfm native names): DFlash layers with a block-local dynamic conv around attention and
    MLP, and a top-K candidate selector (low-rank predecessor transitions) in place of DSpark's Markov head."""
    if src.endswith(".gguf"):
        cfg, w = read_dflash2_gguf(src)
    else:
        cfg = json.load(open(os.path.join(src, "config.json")))
        w = read_safetensors(os.path.join(src, "model.safetensors"))
    if cfg.get("rope_is_neox_style") or cfg["head_dim"] != 128 or cfg["conv_kernel_size"] != 2:
        raise SystemExit("this engine is written for DFlash2 drafters with interleaved RoPE, head dim 128 and 2 conv taps")
    H = cfg["hidden_size"]
    lines = [f"hidden {H}", f"layers {cfg['num_hidden_layers']}", f"heads {cfg['num_attention_heads']}",
             f"kv_heads {cfg['num_key_value_heads']}", f"head_dim {cfg['head_dim']}", f"intermediate {cfg['intermediate_size']}",
             f"vocab {cfg['vocab_size']}", "window 0", f"eps {cfg['norm_eps']}", f"theta {cfg['rope_theta']}",
             f"layer_types {'f' * cfg['num_hidden_layers']}", f"block {cfg['block_size']}", "mask 124893",  # <|pad|>, as DSpark
             f"taps {','.join(map(str, cfg['target_layer_ids']))}", "arch dflash2", f"conv_taps {cfg['conv_kernel_size']}",
             f"conv_group {cfg['conv_group_size']}", "conv_layout tile8", f"sel_rank {cfg['selector_rank']}", f"sel_top_k {cfg['selector_top_k']}"]
    cs = "candidate_selector."
    tensors = {"fc": w["fc.weight"], "hidden_norm": w["hidden_norm.weight"], "final_norm": w["norm.weight"],
               "sel_h": w[cs + "hidden_projection.weight"], "sel_pred": w[cs + "predecessor_codebook"],
               "sel_succ": w[cs + "successor_codebook"]}
    for i in range(cfg["num_hidden_layers"]):
        p, q = f"layers.{i}.", f"L{i}."
        a = p + "self_attn."
        tensors[q + "in_norm"], tensors[q + "post_norm"] = w[p + "input_layernorm.weight"], w[p + "post_attention_layernorm.weight"]
        tensors[q + "qkv"] = np.concatenate([w[a + n + ".weight"] for n in ("q_proj", "k_proj", "v_proj")])
        tensors[q + "q_norm"], tensors[q + "k_norm"] = w[a + "q_layernorm.weight"], w[a + "k_layernorm.weight"]
        tensors[q + "o_proj"] = w[a + "out_proj.weight"]
        tensors[q + "w13"] = np.stack([w[p + "mlp.w1.weight"], w[p + "mlp.w3.weight"]], axis=1).reshape(-1, H)  # gate, up
        tensors[q + "w2"] = w[p + "mlp.w2.weight"]
        # conv: projection rows [side][tap][group] (side 0: the sublayer input, 1: its output); base [side][tap][channel]
        # rows reordered so that each 32-row tile holds groups 8 t .. 8 t + 7: [side 0 tap 0, side 0 tap 1, side 1 tap 0,
        # side 1 tap 1] x 8 (the engine's conv-projection GEMM applies the input-side conv in its epilogue, per tile)
        NG = H // cfg["conv_group_size"]
        perm = [s_ * 2 * NG + tap * NG + 8 * t + gl for t in range(NG // 8) for s_ in range(2) for tap in range(2) for gl in range(8)]
        for c, n in (("aconv", "attention_conv"), ("mconv", "mlp_conv")):
            tensors[q + c] = w[p + n + ".kernel_projection.weight"][perm]
            tensors[q + c + "_base"] = w[p + n + ".base_kernel"]
    tensors["ctx_kv"] = np.concatenate([np.concatenate([w[f"layers.{i}.self_attn.{n}.weight"] for n in ("k_proj", "v_proj")])
                                        for i in range(cfg["num_hidden_layers"])])
    return lines, tensors


def gguf_architecture(path):
    from gguf import GGUFReader
    return GGUFReader(path).fields["general.architecture"].contents()


def read_dflash2_gguf(path):
    """A DFlash2 drafter as llama.cpp's convert_hf_to_gguf.py writes it (architecture dflash, the draft-dflash2 layout),
    back to the checkpoint's config keys, names and layout: (config, name -> float32 array). The BF16 / F16 / F32
    file has the checkpoint's values: the .bin made from it is the one made from the checkpoint. A quantized file
    gives its dequantized values: from the Q4_0 file, convert --q4 --group 32 --sym keeps the file's int4 matrices
    exactly (our matrices are its rows, reordered: the blocks of 32 are the same)."""
    from gguf import GGMLQuantizationType as T, GGUFReader
    r = GGUFReader(path)
    kv = lambda k: r.fields[k].contents()
    if kv("general.architecture") != "dflash" or "dflash.selector_rank" not in r.fields:
        raise SystemExit("not a DFlash2 drafter GGUF")
    if kv("tokenizer.ggml.mask_token_id") != 124893:
        raise SystemExit("this engine masks the block with <|pad|> (124893)")
    D = int(kv("dflash.attention.key_length"))
    cfg = {"hidden_size": int(kv("dflash.embedding_length")), "num_hidden_layers": int(kv("dflash.block_count")),
           "num_attention_heads": int(kv("dflash.attention.head_count")), "num_key_value_heads": int(kv("dflash.attention.head_count_kv")),
           "head_dim": D, "intermediate_size": int(kv("dflash.feed_forward_length")),
           "norm_eps": float(f"{kv('dflash.attention.layer_norm_rms_epsilon'):.6g}"),  # (a float32 in the file)
           "rope_theta": float(kv("dflash.rope.freq_base")), "block_size": int(kv("dflash.block_size")),
           "target_layer_ids": [int(i) - 1 for i in kv("dflash.target_layers")],  # (the file counts the layer after the tap)
           "conv_kernel_size": int(kv("dflash.conv_kernel_size")), "conv_group_size": int(kv("dflash.conv_group_size")),
           "selector_rank": int(kv("dflash.selector_rank")), "selector_top_k": int(kv("dflash.selector_top_k"))}
    by_name = {t.name: t for t in r.tensors}

    def get(name):
        t = by_name[name]
        raw = np.ascontiguousarray(t.data)
        if t.tensor_type == T.BF16:
            x = (raw.reshape(-1).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif t.tensor_type == T.F16:
            x = raw.reshape(-1).view(np.float16).astype(np.float32)
        elif t.tensor_type == T.F32:
            x = raw.reshape(-1).view(np.float32)
        else:  # a quantized file: its values. Q4_0 comes out of --q4 --group 32 --sym with the file's own codes and
            from gguf.quants import dequantize  # scales (a block's largest value is its code 0: the scale is found again)
            x = dequantize(raw, t.tensor_type).astype(np.float32)
        dims = [int(d) for d in t.shape]
        while len(dims) > 1 and dims[-1] == 1:  # (llama-quantize pads the shapes to four dimensions)
            dims.pop()
        return x.reshape(dims[::-1])

    def interleaved(x):  # the file has NeoX RoPE rows (per head: the even dims, then the odd); the checkpoint has pairs
        return x.reshape(-1, 2, D // 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)

    w = {"fc.weight": get("fc.weight"), "hidden_norm.weight": get("enc.output_norm.weight"), "norm.weight": get("output_norm.weight"),
         "candidate_selector.hidden_projection.weight": get("selector_hidden.weight"),
         "candidate_selector.predecessor_codebook": get("selector_predecessor.weight"),
         "candidate_selector.successor_codebook": get("selector_successor.weight")}
    cfg["vocab_size"] = w["candidate_selector.successor_codebook"].shape[0]
    for i in range(cfg["num_hidden_layers"]):
        p, g = f"layers.{i}.", f"blk.{i}."
        a = p + "self_attn."
        w[p + "input_layernorm.weight"], w[p + "post_attention_layernorm.weight"] = get(g + "attn_norm.weight"), get(g + "ffn_norm.weight")
        w[a + "q_proj.weight"], w[a + "k_proj.weight"] = interleaved(get(g + "attn_q.weight")), interleaved(get(g + "attn_k.weight"))
        w[a + "v_proj.weight"], w[a + "out_proj.weight"] = get(g + "attn_v.weight"), get(g + "attn_output.weight")
        w[a + "q_layernorm.weight"] = interleaved(get(g + "attn_q_norm.weight"))
        w[a + "k_layernorm.weight"] = interleaved(get(g + "attn_k_norm.weight"))
        w[p + "mlp.w1.weight"], w[p + "mlp.w3.weight"], w[p + "mlp.w2.weight"] = (get(g + n + ".weight") for n in ("ffn_gate", "ffn_up", "ffn_down"))
        for n, m in (("attention_conv", "attn_conv"), ("mlp_conv", "ffn_conv")):
            w[p + n + ".kernel_projection.weight"], w[p + n + ".base_kernel"] = get(g + m + "_proj.weight"), get(g + m + "_base")
    return cfg, w


def load_gguf_tensors(path, cfg, types):
    """Our tensors from a llama.cpp GGUF of the same model. Q4_0 matrices stay exact, as
    symmetric int4 with groups of 32 (w = d (q - 8)) given as (codes, d): no biases, the
    engine uses b = -8 d. Other types are dequantized to float32 (the token embedding is
    Q6_K in LFM3 QAD files)."""
    from gguf import GGMLQuantizationType, GGUFReader
    from gguf.quants import dequantize as gguf_dequantize
    r = GGUFReader(path)
    if r.fields["general.architecture"].contents() != "lfm3":
        raise SystemExit("not an LFM3 GGUF")
    by_name = {t.name: t for t in r.tensors}

    def get(name):
        t = by_name[name]
        K, N = (int(x) for x in t.shape[:2]) if len(t.shape) > 1 else (int(t.shape[0]), 1)
        if t.tensor_type == GGMLQuantizationType.Q4_0:
            blocks = np.asarray(t.data, dtype=np.uint8).reshape(-1, 18)  # fp16 d, 16 bytes: q[j] low nibble, q[j + 16] high
            d = blocks[:, :2].copy().view(np.float16).reshape(N, K // 32)
            q = np.concatenate([blocks[:, 2:] & 15, blocks[:, 2:] >> 4], axis=1).reshape(N, K)
            return pack_codes(q), d
        if t.tensor_type == GGMLQuantizationType.F32:
            w = np.asarray(t.data, dtype=np.float32)
        else:
            w = gguf_dequantize(np.asarray(t.data), t.tensor_type)
        return w.reshape(N, K) if N > 1 else w.reshape(K)

    def cat(parts, interleave=False):  # rows of int4 (codes, s[, b]) or float matrices
        if isinstance(parts[0], tuple):
            return tuple(cat([p[i] for p in parts], interleave) for i in range(len(parts[0])))
        return np.stack(parts, axis=1).reshape(-1, parts[0].shape[1]) if interleave else np.concatenate(parts)

    tensors = {"embed": get("token_embd.weight"), "final_norm": get("output_norm.weight")}
    for i, t in enumerate(types):
        b, q = f"blk.{i}.", f"L{i}."
        for ours, theirs in (("op_norm", "attn_norm"), ("post_op_norm", "post_attention_norm"),
                             ("ffn_norm", "ffn_norm"), ("post_ffn_norm", "post_ffw_norm")):
            tensors[q + ours] = get(b + theirs + ".weight")
        if t == "c":
            for n in ("in_proj", "out_proj"):
                tensors[q + n] = get(b + "shortconv." + n + ".weight")
            tensors[q + "conv_w"] = get(b + "shortconv.conv.weight")
        else:
            tensors[q + "qkvg"] = cat([get(b + f"attn_{n}.weight") for n in ("q", "k", "v", "gate")])
            tensors[q + "q_norm"], tensors[q + "k_norm"] = get(b + "attn_q_norm.weight"), get(b + "attn_k_norm.weight")
            tensors[q + "o_proj"] = get(b + "attn_output.weight")
        tensors[q + "w13"] = cat([get(b + "ffn_gate.weight"), get(b + "ffn_up.weight")], interleave=True)
        tensors[q + "w2"] = get(b + "ffn_down.weight")
    return tensors


def convert(src, dst, *flags):
    """convert HF_DIR DST [--q4] [--group 32]; convert MODEL.gguf DST [HF_DIR] [--affine-head] (Q4_0 kept exact;
    the fp16 head gets a symmetric int4 screen, --affine-head: an affine one, as older files);
    convert DRAFTER_DIR DST --q4 [--group 32] [--sym] [--vocab K [FREQ.npy]] (a DSpark or DFlash2 drafter; drafts from the K most
    frequent tokens; --sym: symmetric int4 as Q4_0); convert DFLASH2.gguf DST ... [HF_DIR] (the same from llama.cpp's
    draft-dflash2 file: from BF16 the same .bin, from Q4_0 that file's int4 matrices; HF_DIR is the target's checkpoint, for the head and the draft vocabulary).
    An fp16 lm_head also gets an int4 copy and error bounds for the exact screened argmax."""
    q4 = "--q4" in flags
    group = int(flags[flags.index("--group") + 1]) if "--group" in flags else 64 if q4 else 32  # fp16: the head screen's
    draft_gguf = src.endswith(".gguf") and gguf_architecture(src) == "dflash"
    if src.endswith(".gguf") and not draft_gguf:
        hf = next((f for f in flags if not f.startswith("--")), os.path.join(os.path.dirname(dst), "LFM3-1.7B"))
        cfg, types, _ = load_tensors(hf, weights=False)
        tensors = load_gguf_tensors(src, cfg, types)
        tensors.update(screen_head(tensors["embed"], 32, "--affine-head" not in flags))
        return write_model(dst, target_lines(cfg, types, "int4") + ["group 32", f"source {os.path.basename(src)}"], tensors, False)
    arch = "DFlash2" if draft_gguf else "".join(json.load(open(os.path.join(src, "config.json")))["architectures"])
    if "DSpark" in arch or "DFlash2" in arch:
        lines, tensors = load_draft_tensors(src) if "DSpark" in arch else load_dflash2_tensors(src)
        if q4:  # the drafter's own int4 copy of the target's tied embedding: drafts need not be exact
            hf = next((f for f in flags if not f.startswith("--") and not f.isdigit() and not f.endswith(".npy")),
                      os.path.join(os.path.dirname(src.rstrip("/")), "LFM3-1.7B"))
            tensors["lm_head"] = load_tensors(hf)[2]["embed"]
            if "--vocab" in flags:  # drafts only from the K most frequent tokens: lm_head and markov_w2 keep those rows
                K = int(flags[flags.index("--vocab") + 1])
                freq = next((f for f in flags if f.endswith(".npy")), os.path.join(HERE, "models", "token_freq.npy"))
                ids = draft_vocab(np.load(freq), K, hf)
                if len(ids) != K:  # (the table has the tokenizer's tokens: fewer than the model's padded vocabulary)
                    sys.exit(f"--vocab {K}: the frequency table has {len(ids)} tokens")
                for n in ("lm_head", "markov_w2", "sel_succ"):  # (a successor is a draft token: its rows by draft index)
                    if n in tensors:
                        tensors[n] = tensors[n][ids]
                tensors["dvocab"] = ids.astype(np.int32)
                lines.append(f"draft_vocab {K}")
        return write_model(dst, ["LFM1", "kind draft", *lines, f"format {'int4' if q4 else 'fp16'}"] + ([f"group {group}"] if q4 else []),
                           tensors, q4, group, sym="--sym" in flags)
    cfg, types, tensors = load_tensors(src)
    if not q4:  # an int4 embedding is its own lm_head; an fp16 one gets the int4 screen
        tensors.update(screen_head(tensors["embed"], group, "--affine-head" not in flags))
    write_model(dst, target_lines(cfg, types, "int4" if q4 else "fp16") + [f"group {group}"], tensors, q4, group)


def target_lines(cfg, types, fmt):
    H, D = cfg["hidden_size"], cfg["head_dim"]
    rope = cfg["rope_parameters"]
    rot = lambda kind: int(rope[kind].get("partial_rotary_factor", 1.0) * D) // 2
    lines = ["LFM1", f"hidden {H}", f"layers {len(types)}", f"heads {cfg['num_attention_heads']}",
             f"kv_heads {cfg['num_key_value_heads']}", f"head_dim {D}", f"intermediate {cfg['intermediate_size']}",
             f"vocab {cfg['vocab_size']}", f"conv_width {cfg['conv_L_cache']}", f"window {cfg['sliding_window']}",
             f"eps {cfg['norm_eps']}", f"theta_full {rope['full_attention']['rope_theta']}",
             f"theta_sliding {rope['sliding_attention']['rope_theta']}", f"rot_full {rot('full_attention')}",
             f"rot_sliding {rot('sliding_attention')}", f"layer_types {types}", f"format {fmt}"]
    if cfg["conv_L_cache"] != 7 or D != 128 or not cfg.get("use_sandwich_norm") or not cfg.get("tie_word_embeddings"):
        raise SystemExit("this engine is written for LFM3 (conv width 7, head dim 128, sandwich norms, tied embeddings)")
    return lines


def write_model(dst, lines, tensors, q4, group=64, sym=False):
    """tensors: float arrays (int4 with q4 if the name is in QUANTIZED, else fp16;
    sym: symmetric int4) or ready int4 (codes, s, b), or (codes, s) for
    symmetric int4 (b = -8 s, no biases tensor); int32 arrays as is."""
    big = max(float(np.abs(t).max()) for n, t in tensors.items()
              if not isinstance(t, tuple) and t.dtype not in (np.int32, np.uint8) and not n.endswith(".rs"))
    if big > 65504:
        raise SystemExit(f"a weight of magnitude {big} does not fit fp16")
    blobs = []  # (name, bytes); an int4 matrix NAME is NAME (codes), NAME.scales, NAME.biases
    for name, t in tensors.items():
        if isinstance(t, tuple) or (q4 and name.split(".")[-1] in QUANTIZED):
            codes, sc, *bi = t if isinstance(t, tuple) else quantize_sym(t, group) if sym else quantize(t, group)
            blobs += [(name, codes.tobytes()), (name + ".scales", sc.tobytes())] + [(name + ".biases", b.tobytes()) for b in bi]
        elif t.dtype in (np.int32, np.uint8):  # token ids
            blobs.append((name, np.ascontiguousarray(t).tobytes()))
        else:
            blobs.append((name, np.ascontiguousarray(t, dtype=np.float16).tobytes()))
    off = HEADER
    for name, b in blobs:
        lines.append(f"tensor {name} {off} {len(b)}")
        off += -(-len(b) // ALIGN) * ALIGN
    head = ("\n".join(lines) + "\nend\n").encode()
    assert len(head) < HEADER
    with open(dst, "wb") as f:
        f.write(head + b"\0" * (HEADER - len(head)))
        for _, b in blobs:
            f.write(b + b"\0" * (-len(b) % ALIGN))
        f.write(b"\0" * (-f.tell() % 16384))  # page multiple, so the engine can map it without a copy
    print(f"wrote {dst}: {off / 1e9:.2f} GB, {len(blobs)} tensors")


def token_freq(out, *corpus, model_dir=None):
    """token-freq OUT.npy CORPUS.parquet...: how often each token id occurs in the parquet
    files' "text" column (int64 [vocab]); convert --vocab ranks the drafter's vocabulary by it."""
    import pyarrow.parquet as pq
    tok = tokenizer(model_dir or os.path.join(HERE, "models", "LFM3-1.7B"))
    counts = np.zeros(tok.get_vocab_size(), np.int64)
    for path in corpus:
        f = pq.ParquetFile(path)
        for batch in f.iter_batches(batch_size=2048, columns=["text"]):
            for enc in tok.encode_batch(batch.column(0).to_pylist(), add_special_tokens=False):
                counts += np.bincount(enc.ids, minlength=counts.size)
            print(f"\r{path}: {counts.sum() / 1e6:.0f}M tokens", end="", flush=True)
    print()
    np.save(out, counts)


# ---------------------------------------------------------------- tokenizer, engine

def tokenizer(model_dir):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))


def chat_ids(tok, prompt):
    """One user turn, without the thinking marker (the benchmarks and checks use this)."""
    text = f"<|startoftext|><|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    return tok.encode(text, add_special_tokens=False).ids


def chat_template(history, thinking=True):
    """LFM3's chat template for (role, content) turns: earlier assistant turns without their
    reasoning, then the generation prompt, with <think> open when thinking is on."""
    text = "<|startoftext|>"
    for role, content in history:
        text += f"<|im_start|>{role}\n" + ("<think></think>" if role == "assistant" else "") + content + "<|im_end|>\n"
    return text + "<|im_start|>assistant\n" + ("<think>" if thinking else "<think></think>")


def engine(model_bin, args):
    return subprocess.Popen([ENGINE, model_bin, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def run(model_bin, prompt, model_dir=None, n=512, extra=()):
    """One prompt, streamed; extra: engine flags (e.g. --draft DRAFT.bin --tree)."""
    model_dir = model_dir or os.path.join(os.path.dirname(model_bin), "LFM3-1.7B")
    tok = tokenizer(model_dir)
    eos = tok.token_to_id("<|im_end|>")
    ids = chat_ids(tok, prompt)
    p = engine(model_bin, ["--tokens", ",".join(map(str, ids)), "-n", str(n), "--eos", str(eos), *extra])
    out = []
    for line in p.stdout:
        t = int(line)
        if t == eos:
            break
        out.append(t)
        text = tok.decode(out)
        print(text[len(tok.decode(out[:-1])):], end="", flush=True)
    print()
    sys.stderr.write(p.stderr.read())


# ---------------------------------------------------------------- check against transformers

def read_model(path):
    """Header (key -> value) and our tensors from a model file, flat float32 (int4 dequantized:
    a group never straddles rows, so this needs no shapes)."""
    data = np.memmap(path, dtype=np.uint8, mode="r")
    lines = bytes(data[:HEADER]).split(b"\0")[0].decode().splitlines()
    spans = {l.split()[1]: (int(l.split()[2]), int(l.split()[3])) for l in lines if l.startswith("tensor ")}
    cfg = dict(l.split(" ", 1) for l in lines[1:] if l != "end" and not l.startswith("tensor "))
    raw = lambda n, dt: data[spans[n][0]:sum(spans[n])].view(dt)  # noqa: E731
    out = {}
    for name in spans:
        if name.endswith((".scales", ".biases")):
            continue
        if name + ".scales" in spans:
            codes, sc = raw(name, np.uint32), raw(name + ".scales", np.float16)
            bi = raw(name + ".biases", np.float16) if name + ".biases" in spans else sc.astype(np.float32) * -8  # symmetric
            q = unpack_codes(codes).reshape(sc.size, -1).astype(np.float32)
            out[name] = (q * sc[:, None].astype(np.float32) + bi[:, None].astype(np.float32)).reshape(-1)
        else:
            out[name] = raw(name, np.float16).astype(np.float32)
    return cfg, out


def hf_weights(path):
    """The model file's weights under the Hugging Face LFM3 names (inverse of load_tensors), flat."""
    cfg, t = read_model(path)
    Hq, Hkv, D = int(cfg["heads"]), int(cfg["kv_heads"]), int(cfg["head_dim"])
    w = {"model.embed_tokens.weight": t["embed"], "model.embedding_norm.weight": t["final_norm"]}
    for i, kind in enumerate(cfg["layer_types"]):
        p, q = f"model.layers.{i}.", f"L{i}."
        for ours, theirs in (("op_norm", "operator_norm"), ("post_op_norm", "post_operator_norm"),
                             ("ffn_norm", "ffn_norm"), ("post_ffn_norm", "post_ffn_norm")):
            w[p + theirs + ".weight"] = t[q + ours]
        if kind == "c":
            for n in ("in_proj", "out_proj"):
                w[p + "conv." + n + ".weight"] = t[q + n]
            w[p + "conv.conv.weight"] = t[q + "conv_w"]
        else:
            a, H = p + "self_attn.", int(cfg["hidden"])
            sizes = np.cumsum([Hq * D, Hkv * D, Hkv * D]) * H
            for n, part in zip(("q_proj", "k_proj", "v_proj", "gate_proj"), np.split(t[q + "qkvg"], sizes)):
                w[a + n + ".weight"] = part
            w[a + "q_norm.weight"], w[a + "k_norm.weight"], w[a + "o_proj.weight"] = t[q + "q_norm"], t[q + "k_norm"], t[q + "o_proj"]
        w13 = t[q + "w13"].reshape(-1, 2, int(cfg["hidden"]))  # row 2i = w1 row i, 2i + 1 = w3 row i
        w[p + "feed_forward.w1.weight"], w[p + "feed_forward.w3.weight"] = w13[:, 0].reshape(-1), w13[:, 1].reshape(-1)
        w[p + "feed_forward.w2.weight"] = t[q + "w2"]
    return w


def check(model_dir, model_bin, n=32):
    import torch
    from transformers import AutoModelForCausalLM
    tok = tokenizer(model_dir)
    # The last prompt is longer than the 256-token sliding window.
    prompts = ["What is C. elegans?", "Write a haiku about the GPU memory hierarchy. " * 12,
               " ".join(f"Item {i}: the {i}th prime is not {i * 7}." for i in range(60)) + " Which item mentions 42?"]
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, trust_remote_code=True).eval()
    # The reference runs on exactly the weights in the model file (int4 dequantized), in fp32.
    ours = hf_weights(model_bin)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(torch.from_numpy(ours[name]).reshape(p.shape))
    print("reference uses the model file's weights, in fp32")
    ok = True
    for prompt in prompts:
        ids = chat_ids(tok, prompt)
        with torch.no_grad():
            ref = model.generate(torch.tensor([ids]), max_new_tokens=n, do_sample=False, output_logits=True,
                                 return_dict_in_generate=True)
        ref_tokens = ref.sequences[0, len(ids):].tolist()
        ref_logits = ref.logits[0][0].numpy()
        path = os.path.join(HERE, "models", "_check_logits.bin")
        if os.path.exists(path):
            os.remove(path)
        p = subprocess.run([ENGINE, model_bin, "--tokens", ",".join(map(str, ids)), "-n", str(n), "--dump-logits", path],
                           capture_output=True, text=True)
        if p.returncode:
            raise SystemExit(f"engine failed: {p.stderr}")
        ours = [int(x) for x in p.stdout.split()]
        logits = np.fromfile(path, dtype=np.float32)
        err = np.abs(logits - ref_logits).max() / np.abs(ref_logits).max()
        same = next((i for i, (a, b) in enumerate(zip(ours, ref_tokens)) if a != b), min(len(ours), len(ref_tokens)))
        # Same best token and the same five candidates; the order inside the top 5 may differ
        # where two logits are closer than the fp16 error.
        top, ref_top = np.argsort(-logits)[:5], np.argsort(-ref_logits)[:5]
        top_ok = top[0] == ref_top[0] and set(top.tolist()) == set(ref_top.tolist())
        print(f"prompt {len(ids)} tokens: first-token logits max error {err:.2e} (relative to max |logit|), "
              f"top-1 and top-5 set {'match' if top_ok else 'DIFFER'}, greedy tokens identical for {same} of {n}")
        print("  ours:", repr(tok.decode(ours[:same + 8])))
        print("  ref: ", repr(tok.decode(ref_tokens[:same + 8])))
        ok &= err < 2e-2 and top_ok and same >= 8
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


# ---------------------------------------------------------------- the prefill split with the Neural Engine

def lut4_kmeans(w, rounds=20):
    """w [N, K] (torch, float32) -> w as Core ML's LUT4 per 16 output rows holds it: each weight one of 16 FP16
    values shared by its 16 rows, the values fitted by k-means (Lloyd, from 16 evenly spaced ones)."""
    import torch
    h = lambda t: t.half().float()  # noqa: E731
    g = h(w).reshape(-1, 16 * w.shape[1])
    lo, hi = g.amin(1, keepdim=True), g.amax(1, keepdim=True)
    lut = h(torch.arange(16, device=w.device) * h(h(hi - lo) / 15) + lo)  # [groups, 16]
    for _ in range(rounds):
        idx = (g[:, :, None] - lut[:, None, :]).abs().argmin(2)
        sums = torch.zeros_like(lut).scatter_add_(1, idx, g)
        counts = torch.zeros_like(lut).scatter_add_(1, idx, torch.ones_like(g))
        lut = h(torch.where(counts > 0, sums / counts.clamp(min=1), lut))
    idx = (g[:, :, None] - lut[:, None, :]).abs().argmin(2)
    return torch.gather(lut, 1, idx).reshape(w.shape)


def ane_models(model_bin, out, rows="256,512"):
    """ane-models MODEL.bin OUT_DIR [ROWS]: each layer's FFN as a Core ML model for the Neural Engine, one per
    chunk size in ROWS (lfm --ane-auto 'OUT_DIR/L%d_lut4km_s%d.mlpackage' takes 256 and 512): x [rows, H] in
    FP16 -> w2(silu(w1 x) * w3 x), with the model file's weights (int4 dequantized) in LUT4 by k-means.
    Kept as they are by coremltools' "unique" palettization. Needs torch and coremltools."""
    import time
    import torch
    import coremltools as ct
    import coremltools.optimize.coreml as cto
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    cfg, t = read_model(model_bin)
    H, I = int(cfg["hidden"]), int(cfg["intermediate"])
    os.makedirs(out, exist_ok=True)
    for l in range(int(cfg["layers"])):
        t0 = time.time()
        w13 = torch.from_numpy(t[f"L{l}.w13"]).reshape(I, 2, H).to(dev)  # row 2i = w1 row i, 2i + 1 = w3 row i
        ws = [lut4_kmeans(w13[:, 0].contiguous()), lut4_kmeans(w13[:, 1].contiguous()),
              lut4_kmeans(torch.from_numpy(t[f"L{l}.w2"]).reshape(H, I).to(dev))]
        w1, w3, w2 = (w.cpu().numpy().astype(np.float16).T.copy() for w in ws)  # [K, N]
        for r in map(int, str(rows).split(",")):
            path = os.path.join(out, f"L{l}_lut4km_s{r}.mlpackage")
            if os.path.exists(path):
                continue

            @mb.program(input_specs=[mb.TensorSpec(shape=(r, H), dtype=types.fp16)], opset_version=ct.target.macOS15)
            def ffn(x):
                return mb.matmul(x=mb.mul(x=mb.silu(x=mb.matmul(x=x, y=w1)), y=mb.matmul(x=x, y=w3)), y=w2)

            m = ct.convert(ffn, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                           compute_precision=ct.precision.FLOAT16)
            op = cto.OpPalettizerConfig(mode="unique", granularity="per_grouped_channel", group_size=16)
            cto.palettize_weights(m, cto.OptimizationConfig(global_config=op)).save(path)
        print(f"layer {l}: {time.time() - t0:.0f} s", flush=True)


def bench_prefill(model_bin, pattern, lengths="160,256,512,1024,2048,4096,8192,16384", runs=3):
    """bench-prefill MODEL.bin PATTERN [LENGTHS] [RUNS]: prefill of random prompts plain and with --ane-auto
    PATTERN, runs alternating, the best of each."""
    def ms(args):
        err = engine(model_bin, args).communicate()[1]
        m = re.search(r"^prefill: \d+ tokens in ([\d.]+) ms", err, re.M)
        if not m:
            raise SystemExit(f"engine failed: {err}")
        return float(m.group(1))
    print(f"{'tokens':>8} {'plain ms':>10} {'split ms':>10} {'plain tok/s':>12} {'split tok/s':>12} {'speedup':>8}")
    for P in map(int, str(lengths).split(",")):
        plain, split = [], []
        for _ in range(int(runs)):
            plain.append(ms(["--bench", str(P), "1"]))
            split.append(ms(["--bench", str(P), "1", "--ane-auto", pattern]))
        a, b = min(plain), min(split)
        print(f"{P:>8} {a:>10.1f} {b:>10.1f} {P / a * 1e3:>12.0f} {P / b * 1e3:>12.0f} {a / b:>8.2f}", flush=True)


# ---------------------------------------------------------------- benchmarks

def bench_ours(model_bin, prompt, gen):
    p = subprocess.run([ENGINE, model_bin, "--bench", str(prompt), str(gen)], capture_output=True, text=True)
    pp = float(re.search(r"prefill: .*\(([\d.]+) tok/s\)", p.stderr).group(1))
    tg = float(re.search(r"decode: .*\(([\d.]+) tok/s\)", p.stderr).group(1))
    return pp, tg


def bench_llama(model_dir, prompt, gen, llama_dir, quant=None):
    """quant: None (f16), "q4_0" (llama-quantize's default recipe) or "q4_0-pure" (every matrix q4_0)."""
    base = os.path.join(HERE, "models", os.path.basename(model_dir.rstrip("/")).lower())
    gguf = base + "-f16.gguf"
    if not os.path.exists(gguf):
        env = dict(os.environ, PYTHONPATH=os.path.join(llama_dir, "gguf-py"))
        subprocess.run([sys.executable, os.path.join(llama_dir, "convert_hf_to_gguf.py"), model_dir, "--outtype", "f16",
                        "--outfile", gguf], check=True, env=env)
    if quant:
        q = f"{base}-{quant}.gguf"
        if not os.path.exists(q):
            subprocess.run([os.path.join(llama_dir, "build", "bin", "llama-quantize"), *(["--pure"] if "pure" in quant else []),
                            gguf, q, "Q4_0"], check=True, capture_output=True)
        gguf = q
    out = subprocess.run([os.path.join(llama_dir, "build", "bin", "llama-bench"), "-m", gguf, "-p", str(prompt), "-n", str(gen),
                          "-fa", "1", "-o", "json"], capture_output=True, text=True, check=True).stdout
    res = json.loads(out)
    pp = next(r["avg_ts"] for r in res if r["n_prompt"] == prompt and r["n_gen"] == 0)
    tg = next(r["avg_ts"] for r in res if r["n_gen"] == gen and r["n_prompt"] == 0)
    return pp, tg


def bench_mlx(model_dir, prompt, gen, q4=False):
    """LFM3 written directly on MLX ops (mlx-lm has no LFM3 model): fp16 or 4-bit
    (mx.quantize, group 64, the embedding too, as mlx-lm quantizes), KV cache,
    async evaluation as mlx-lm's generate does."""
    import time
    import mlx.core as mx

    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    w = {k: mx.array(v).astype(mx.float16) for k, v in read_safetensors(os.path.join(model_dir, "model.safetensors")).items()}
    H, D, Hq, Hkv, eps, win = cfg["hidden_size"], cfg["head_dim"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["norm_eps"], cfg["sliding_window"]
    types, rope = cfg["layer_types"], cfg["rope_parameters"]
    inv = {}
    for kind in ("full_attention", "sliding_attention"):
        r = int(rope[kind].get("partial_rotary_factor", 1.0) * D) // 2
        f = 1.0 / rope[kind]["rope_theta"] ** (np.arange(0, 2 * r, 2) / D)
        inv[kind] = mx.array(np.concatenate([f, np.zeros(D // 2 - r)]).astype(np.float32))
    L = lambda i, n: w[f"model.layers.{i}.{n}.weight"]
    norm = lambda x, wt: mx.fast.rms_norm(x, wt, eps)
    wq = {}
    if q4:
        for k in list(w):
            if w[k].ndim == 2 and "norm" not in k:
                wq[k] = mx.quantize(w.pop(k), group_size=64, bits=4)

    def mm(x, i, n):  # x @ W^T for layer weight n, or the embedding when i is None
        k = "model.embed_tokens.weight" if i is None else f"model.layers.{i}.{n}.weight"
        return mx.quantized_matmul(x, *wq[k], transpose=True, group_size=64, bits=4) if k in wq else x @ w[k].T

    def embed(tokens):
        if "model.embed_tokens.weight" in wq:
            c, sc, bi = wq["model.embed_tokens.weight"]
            return mx.dequantize(c[tokens], sc[tokens], bi[tokens], group_size=64, bits=4)
        return w["model.embed_tokens.weight"][tokens]

    def rot(x, pos, kind):  # x [Hx, T, D], rotate-half RoPE in float32
        ang = (mx.arange(pos, pos + x.shape[1], dtype=mx.float32)[:, None] * inv[kind][None, :])
        c, s = mx.cos(ang), mx.sin(ang)
        x1, x2 = x[..., : D // 2].astype(mx.float32), x[..., D // 2:].astype(mx.float32)
        return mx.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1).astype(mx.float16)

    cap = prompt + gen + 8
    cache = {i: [mx.zeros((1, Hkv, cap, D), mx.float16), mx.zeros((1, Hkv, cap, D), mx.float16)]
             for i, t in enumerate(types) if t != "conv"}
    state = {i: mx.zeros((6, H), mx.float16) for i, t in enumerate(types) if t == "conv"}

    def forward(tokens, pos):
        T = tokens.shape[0]
        h = embed(tokens)
        for i, t in enumerate(types):
            x = norm(h, L(i, "operator_norm"))
            if t == "conv":
                bcx = mm(x, i, "conv.in_proj")
                b, c, xx = mx.split(bcx, 3, axis=-1)
                g = mx.concatenate([state[i], b * xx], axis=0)  # [6 + T, H]
                state[i] = g[-6:]
                cw = L(i, "conv.conv").reshape(H, 7)
                y = sum(g[j:j + T] * cw[:, j] for j in range(7))
                o = mm(c * y, i, "conv.out_proj")
            else:
                q = norm(mm(x, i, "self_attn.q_proj").reshape(T, Hq, D), L(i, "self_attn.q_norm")).transpose(1, 0, 2)
                k = norm(mm(x, i, "self_attn.k_proj").reshape(T, Hkv, D), L(i, "self_attn.k_norm")).transpose(1, 0, 2)
                v = mm(x, i, "self_attn.v_proj").reshape(T, Hkv, D).transpose(1, 0, 2)
                q, k = rot(q, pos, t), rot(k, pos, t)
                kc, vc = cache[i]
                kc[:, :, pos:pos + T] = k[None]
                vc[:, :, pos:pos + T] = v[None]
                lo = max(0, pos + T - win) if (t == "sliding_attention" and T == 1) else 0
                K, V = kc[:, :, lo:pos + T], vc[:, :, lo:pos + T]
                if T == 1:
                    mask = None
                else:
                    qi, ki = mx.arange(pos, pos + T)[:, None], mx.arange(lo, pos + T)[None, :]
                    keep = ki <= qi
                    if t == "sliding_attention":
                        keep = keep & (ki > qi - win)
                    mask = keep
                a = mx.fast.scaled_dot_product_attention(q[None], K, V, scale=D ** -0.5, mask=mask)[0]  # [Hq, T, D]
                gate = mx.sigmoid(mm(x, i, "self_attn.gate_proj"))  # [T, Hq]
                a = (a.transpose(1, 0, 2) * gate[:, :, None]).reshape(T, Hq * D)
                o = mm(a, i, "self_attn.o_proj")
            h = h + norm(o, L(i, "post_operator_norm"))
            f = norm(h, L(i, "ffn_norm"))
            a = mm(f, i, "feed_forward.w1")
            f = mm(a * mx.sigmoid(a) * mm(f, i, "feed_forward.w3"), i, "feed_forward.w2")
            h = h + norm(f, L(i, "post_ffn_norm"))
        x = norm(h[-1:], w["model.embedding_norm.weight"])
        return mx.argmax(mm(x, None, None), axis=-1)

    rng = np.random.default_rng(0)
    toks = mx.array(rng.integers(0, cfg["vocab_size"], prompt).astype(np.int32))
    mx.eval(forward(toks, 0))  # warm-up
    for v in state:
        state[v] = mx.zeros((6, H), mx.float16)
    t0 = time.perf_counter()
    y = forward(toks, 0)
    mx.eval(y)
    t1 = time.perf_counter()
    nxt = forward(y, prompt)
    mx.async_eval(nxt)
    t2 = time.perf_counter()
    for s in range(1, gen):
        cur = nxt
        nxt = forward(cur, prompt + s)
        mx.async_eval(nxt)
        mx.eval(cur)
    mx.eval(nxt)
    t3 = time.perf_counter()
    return prompt / (t1 - t0), gen / (t3 - t2)


def check_draft(model_bin, draft_bin, n=256, model_dir=None):
    """Speculative decoding with a drafter's tree against plain greedy decoding, same engine."""
    model_dir = model_dir or os.path.join(os.path.dirname(model_bin), "LFM3-1.7B")
    tok = tokenizer(model_dir)
    eos = str(tok.token_to_id("<|im_end|>"))
    prompts = ["Solve 3x + 7 = 22 step by step.",
               "Write a Python function that returns the first n Fibonacci numbers, then explain it.",
               "What is C. elegans?",
               "Write a haiku about the GPU memory hierarchy.",
               # longer than the 256-token sliding window
               " ".join(f"Item {i}: the {i}th prime is not {i * 7}." for i in range(60)) + " Which item mentions 42?"]
    ok = True
    for prompt in prompts:
        args = ["--tokens", ",".join(map(str, chat_ids(tok, prompt))), "-n", str(n), "--eos", eos]
        plain = engine(model_bin, args).communicate()[0].split()
        out, err = engine(model_bin, args + ["--draft", draft_bin, "--tree"]).communicate()
        spec = out.split()
        tau = re.search(r"([\d.]+) tokens per verify", err)
        same = next((i for i, (a, b) in enumerate(zip(plain, spec)) if a != b), None)
        if same is None and len(plain) == len(spec):
            verdict = "identical"
        else:
            ok = False
            i = same if same is not None else min(len(plain), len(spec))
            verdict = f"DIFFERENT from token {i} (plain {len(plain)}, speculative {len(spec)} tokens)"
        print(f"{prompt[:48]!r:52} {len(plain):4} tokens, {tau.group(1) if tau else '?':>5} per verify: {verdict}")
    print("PASS" if ok else "FAIL")


BENCH_SETS = ("math500", "gsm8k", "humaneval", "mbpp", "mtbench")


def bench_prompts(n, cache=os.path.join(HERE, "models", "bench_prompts.json")):
    """The first n user prompts of each dataset (as llama.cpp's bench_dspark_datasets.py), cached
    as JSON so later runs need neither the network nor the datasets package. The A/B tools' prompts
    (experiments/tools); the speed compared across chips is ../../../bench (SpecForge's prompts)."""
    data = json.load(open(cache)) if os.path.exists(cache) else {}
    if all(len(data.get(k, [])) >= n for k in BENCH_SETS):
        return {k: data[k][:n] for k in BENCH_SETS}
    from datasets import load_dataset
    rows = lambda *a, split="test": load_dataset(*a)[split].select(range(n))  # noqa: E731
    data = {"math500": [r["problem"] for r in rows("HuggingFaceH4/MATH-500")],
            "gsm8k": [r["question"] for r in rows("openai/gsm8k", "main")],
            "humaneval": ["Complete this Python function:\n\n" + r["prompt"] for r in rows("openai/openai_humaneval")],
            "mbpp": [f"{r['prompt']}\nYour code should pass these tests:\n" + "\n".join(r["test_list"])
                     for r in rows("google-research-datasets/mbpp", "sanitized")],
            "mtbench": [r["prompt"][0] for r in rows("HuggingFaceH4/mt_bench_prompts", split="train")]}  # first turn
    json.dump(data, open(cache, "w"), indent=1)
    return data


def bench_prompt_ids(tok, prompt, template="think"):
    """A benchmark prompt as the model sees it: LFM3's chat template with thinking on (as chat.py,
    the default), "no-think", or "raw" (one user turn without the thinking marker, as before)."""
    if template == "raw":
        return chat_ids(tok, prompt)
    return tok.encode(chat_template([("user", prompt)], thinking=template == "think"), add_special_tokens=False).ids


def bench(model_dir, model_bin, prompt=512, gen=128, llama_dir=None):
    llama_dir = llama_dir or os.environ.get("LLAMA_CPP")
    q4 = b"format int4" in open(model_bin, "rb").read(HEADER)
    rows = [("lfm (ours)", bench_ours(model_bin, prompt, gen))]
    if llama_dir:
        for quant in (["q4_0", "q4_0-pure"] if q4 else [None]):
            rows.append((f"llama.cpp {quant or 'f16'}", bench_llama(model_dir, prompt, gen, llama_dir, quant)))
    rows.append(("MLX 4-bit" if q4 else "MLX fp16", bench_mlx(model_dir, prompt, gen, q4)))
    print(f"{'engine':<18} {'prefill ' + str(prompt):>12} {'decode ' + str(gen):>12}   (tokens/s, {'int4' if q4 else 'fp16'})")
    for name, (pp, tg) in rows:
        print(f"{name:<18} {pp:>12.0f} {tg:>12.1f}")


# ---------------------------------------------------------------- the vision tower (vision.h)

def convert_vision(src, dst):
    """LFM3-VL's vision tower and projector (model.vision_tower.*, model.multi_modal_projector.*) -> vision.h's file:
    "D1M5" | u32 1 | u64 json length | json {config, tensors: {name: [offset, shape...]}} | fp16 data from 16 KB, each
    tensor 256-byte aligned. The layouts of apple-m5-max/d1's converter: fused qkv and w13, the 3 x 3 convs as [C][9]."""
    cfg = json.load(open(os.path.join(src, "config.json")))
    vc = cfg["vision_config"]
    path = os.path.join(src, "model.safetensors")
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)

    def st(name):  # one tensor, float32
        t = header[name]
        a, b = t["data_offsets"]
        raw = data[a:b]
        x = {"BF16": lambda: (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32),
             "F16": lambda: raw.view(np.float16).astype(np.float32), "F32": lambda: raw.view(np.float32)}[t["dtype"]]()
        return x.reshape(t["shape"])

    V, P = "model.vision_tower.", "model.multi_modal_projector."
    VH = vc["hidden_size"]
    assert vc["patch_size"] == 16 and vc["temporal_patch_size"] == 2 and vc["spatial_merge_size"] == 2
    assert cfg["downsample_factor"] == 2 and cfg["projector_hidden_act"] == "gelu"
    out = {"v.patch": st(V + "patchifier.weight"), "v.emb_norm": st(V + "embedding_norm.weight")}
    for l, kind in enumerate(vc["layer_types"]):
        p, q = f"{V}layers.{l}.", f"v{l}."
        out[q + "op_norm"] = st(p + "operator_norm.weight")
        out[q + "ffn_norm"] = st(p + "ffn_norm.weight")
        if kind == "conv":
            out[q + "in_proj"] = st(p + "conv.in_proj.weight")
            out[q + "conv_w"] = st(p + "conv.spatial_conv.weight").reshape(VH, 9)
            out[q + "out_proj"] = st(p + "conv.out_proj.weight")
        else:
            a = p + "self_attn."
            out[q + "qkv"] = np.concatenate([st(a + "q_proj.weight"), st(a + "k_proj.weight"), st(a + "v_proj.weight")])
            out[q + "q_norm"] = st(a + "q_layernorm.weight")
            out[q + "k_norm"] = st(a + "k_layernorm.weight")
            out[q + "o_proj"] = st(a + "out_proj.weight")
        out[q + "w13"] = np.concatenate([st(p + "feed_forward.w1.weight"), st(p + "feed_forward.w3.weight")])
        out[q + "w2"] = st(p + "feed_forward.w2.weight")
    for k, nm in (("p.ln_w", "layer_norm.weight"), ("p.ln_b", "layer_norm.bias"), ("p.l1_w", "linear_1.weight"),
                  ("p.l1_b", "linear_1.bias"), ("p.l2_w", "linear_2.weight"), ("p.l2_b", "linear_2.bias")):
        out[k] = st(P + nm)
    config = {"hidden": cfg["text_config"]["hidden_size"], "v_hidden": VH, "v_layers": vc["num_hidden_layers"],
              "v_intermediate": vc["intermediate_size"], "v_heads": vc["num_attention_heads"],
              "v_kv_heads": vc["num_key_value_heads"], "v_theta": vc["rope_parameters"]["rope_theta"], "v_eps": vc["norm_eps"],
              "v_types": "".join({"conv": "c", "full_attention": "f"}[t] for t in vc["layer_types"]),
              "image_token": cfg["image_token_id"], "video_token": cfg["video_token_id"]}
    index, off = {}, 0
    for k, a in out.items():
        index[k] = [off, *a.shape]
        off += (a.size * 2 + 255) // 256 * 256
    head = json.dumps({"config": config, "tensors": index}).encode()
    data0 = (16 + len(head) + 16383) // 16384 * 16384
    with open(dst, "wb") as f:
        f.write(b"D1M5" + struct.pack("<I", 1) + struct.pack("<Q", len(head)) + head)
        f.write(b"\0" * (data0 - f.tell()))
        for k, a in out.items():
            f.seek(data0 + index[k][0])
            f.write(np.clip(a, -65504, 65504).astype(np.float16).tobytes())
        f.truncate(data0 + off)
    print(f"wrote {dst}: {len(out)} tensors, {off / 1e9:.2f} GB fp16")


# ---------------------------------------------------------------- pictures (the engine's --image, --serve's image lines)
VL_DIR = os.path.join(HERE, "models", "LFM3-VL-2B")
VISION = os.path.join(HERE, "models", "lfm3-vl-2b-vision-f16.bin")
IMAGE_MARK = "<|vision_start|><|image|><|vision_end|>"


def picture_grid(w, h, model_dir=VL_DIR):
    """The processor's grid for a w x h picture (Lfm3VlImageProcessor's smart resize: multiples of 32 pixels, the area
    within the processor's shortest_edge .. longest_edge pixels): (hb, wb) pixels; (hb / 32) (wb / 32) features."""
    import math
    size = json.load(open(os.path.join(model_dir, "processor_config.json")))["image_processor"]["size"]
    lo_px, hi_px, f = size["shortest_edge"], size["longest_edge"], 32
    hb, wb = round(h / f) * f, round(w / f) * f
    if hb * wb > hi_px:
        beta = math.sqrt(h * w / hi_px)
        hb, wb = max(f, math.floor(h / beta / f) * f), max(f, math.floor(w / beta / f) * f)
    elif hb * wb < lo_px:
        beta = math.sqrt(lo_px / (h * w))
        hb, wb = math.ceil(h * beta / f) * f, math.ceil(w * beta / f) * f
    return hb, wb


def picture(src, out, model_dir=VL_DIR):
    """A picture (path, bytes or PIL image) decoded to RGB and written raw to `out` (uint8 [H][W][3]): the engine's
    "FILE W H HB WB" for it."""
    import io
    from PIL import Image
    im = src if isinstance(src, Image.Image) else Image.open(io.BytesIO(src) if isinstance(src, bytes) else src)
    im = im.convert("RGB")
    w, h = im.size
    hb, wb = picture_grid(w, h, model_dir)
    np.asarray(im, np.uint8).tofile(out)
    return f"{out} {w} {h} {hb} {wb}"


def vl_template(model_dir=VL_DIR):
    """The checkpoint's chat_template.jinja (jinja2, as server/server.py renders it)."""
    from jinja2.ext import Extension, loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(Extension):  # HF's {% generation %}: a pass-through
        tags = {"generation"}

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(("name:endgeneration",), drop_needle=True)

    def raise_exception(msg):
        raise ValueError(msg)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, loopcontrols])
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, separators=None, sort_keys=False: json.dumps(
        x, indent=indent, ensure_ascii=ensure_ascii, separators=separators, sort_keys=sort_keys)
    env.globals["raise_exception"] = raise_exception
    return env.from_string(open(os.path.join(model_dir, "chat_template.jinja"), encoding="utf-8").read())


def vl_ids(tok, template, messages, specs, thinking=True):
    """The prompt's ids: the template over messages (content items {"type": "image"} / {"type": "text"}), each picture's
    <|image|> repeated (hb / 32) (wb / 32) times (specs: the pictures' "FILE W H HB WB", in order)."""
    text = template.render(messages=messages, add_generation_prompt=True, bos_token="<|startoftext|>", enable_thinking=thinking)
    parts = text.split(IMAGE_MARK)
    if len(parts) != len(specs) + 1:
        raise ValueError(f"{len(parts) - 1} pictures in the messages for {len(specs)} given")
    out = parts[0]
    for spec, rest in zip(specs, parts[1:]):
        hb, wb = map(int, spec.split()[3:5])
        out += "<|vision_start|>" + "<|image|>" * ((hb // 32) * (wb // 32)) + "<|vision_end|>" + rest
    return tok.encode(out, add_special_tokens=False).ids


def vl(model_bin, image, question, *flags):
    """One question about one picture (--no-think: thinking off; other flags go to the engine, e.g. --draft D --tree)."""
    import tempfile
    tok, template = tokenizer(VL_DIR), vl_template()
    with tempfile.TemporaryDirectory() as d:
        spec = picture(image, os.path.join(d, "p.rgb"))
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        ids = vl_ids(tok, template, msgs, [spec], thinking="--no-think" not in flags)
        extra = [f for f in flags if f != "--no-think"]
        r = subprocess.run([ENGINE, model_bin, "--vision", VISION, "--image", spec.replace(" ", ","), "--tokens",
                            ",".join(map(str, ids)), "-n", "1024", "--eos", str(tok.token_to_id("<|im_end|>")), "--warmup", *extra],
                           capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr)
    out = [int(x) for x in r.stdout.split()]
    print(tok.decode(out, skip_special_tokens=False))
    print(r.stderr, file=sys.stderr, end="")
    return ids, out


if __name__ == "__main__":
    cmd, *a = sys.argv[1:] or ["help"]
    if cmd == "convert":
        convert(*a)
    elif cmd == "convert-vision":
        convert_vision(*a)
    elif cmd == "vl":
        vl(*a)
    elif cmd == "run":  # engine flags (and --draft's file) pass through; the rest is the prompt
        extra = a[a.index("--draft"):a.index("--draft") + 2] if "--draft" in a else []
        rest = [x for x in a[1:] if x not in extra]
        run(a[0], " ".join(x for x in rest if not x.startswith("--")), extra=extra + [x for x in rest if x.startswith("--")])
    elif cmd == "token-freq":
        token_freq(*a)
    elif cmd == "check":
        check(*a)
    elif cmd == "check-draft":
        check_draft(*a)
    elif cmd == "bench":
        bench(*a)
    elif cmd == "ane-models":
        ane_models(*a)
    elif cmd == "bench-prefill":
        bench_prefill(*a)
    else:
        print(__doc__)
