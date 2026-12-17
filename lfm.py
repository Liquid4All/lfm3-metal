"""lfm.py: the published GGUF files as this engine's files, and prompts as token ids.

  prepare("text") / prepare("vision")   download the GGUFs (Hugging Face) and write the engine's files in models/, once

The engine's files hold the GGUFs' weights in the engine's layout: the target's 4-bit values exactly, plus a 4-bit
copy of its output head with error bounds (the exact head is then looked up only where it can matter); the drafter
with its output head on the most frequent tokens; the vision tower in fp16.
"""
import json
import os
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
ENGINE = os.path.join(HERE, "lfm")
HEADER = 1 << 16  # bytes reserved for the text header
ALIGN = 256       # tensor alignment in the model file
QUANTIZED = ("fc", "qkv", "ctx_kv", "o_proj", "w13", "w2", "lm_head", "aconv", "mconv", "sel_h")  # the drafter's int4 matrices
IMAGE_MARK = "<|vision_start|><|image|><|vision_end|>"
SAMPLING = ["--temp", "0.1", "--top-k", "50", "--repeat-penalty", "1.1"]  # the model cards' settings
KINDS = {  # repo of the tokenizer and configuration; GGUF repos and files; the drafter's vocabulary
    "text": dict(hf="LiquidAI/LFM3-1.7B", target=("LiquidAI/LFM3-1.7B-GGUF", "LFM3-1.7B-QAD-Q4_0.gguf"),
                 draft=("LiquidAI/LFM3-1.7B-DFlash2-GGUF", "LFM3-1.7B-DFlash2-Q4_0.gguf"), vocab=49152),
    "vision": dict(hf="LiquidAI/LFM3-VL-2B", target=("LiquidAI/LFM3-VL-2B-GGUF", "LFM3-VL-2B-QAD-Q4_0.gguf"),
                   draft=("LiquidAI/LFM3-VL-2B-DFlash2-GGUF", "LFM3-VL-2B-DFlash2-Q4_0.gguf"), vocab=98304,
                   tower=("LiquidAI/LFM3-VL-2B-GGUF", "mmproj-LFM3-VL-2B-F16.gguf")),
}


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
    codes, s, *b = quantize_sym(w, group)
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


def load_dflash2_tensors(src):
    """A DFlash2 drafter (liquid_lfm native names): DFlash layers with a block-local dynamic conv around attention and
    MLP, and a top-K candidate selector (low-rank predecessor transitions) in place of DSpark's Markov head."""
    cfg, w = read_dflash2_gguf(src)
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
            codes, sc, *bi = t if isinstance(t, tuple) else quantize_sym(t, group)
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


def convert_vision(src, dst, cfg):
    """The vision tower and projector of the mmproj GGUF, in fp16 (vision.h's file)."""
    from gguf import GGUFReader
    g = {t.name: np.asarray(t.data).astype(np.float32).reshape([int(x) for x in reversed(t.shape)]) for t in GGUFReader(src).tensors}
    vc = cfg["vision_config"]
    VH = vc["hidden_size"]
    out = {"v.patch": np.stack([g["v.patch_embd.weight"], g["v.patch_embd.weight.1"]], axis=2).reshape(VH, -1),
           "v.emb_norm": g["v.embedding_norm.weight"]}
    for l, kind in enumerate(vc["layer_types"]):
        b, q = f"v.blk.{l}.", f"v{l}."
        out[q + "op_norm"], out[q + "ffn_norm"] = g[b + "ln1.weight"], g[b + "ln2.weight"]
        if kind == "conv":
            out[q + "in_proj"] = g[b + "conv2d_in_proj.weight"]
            out[q + "conv_w"] = g[b + "conv2d_spatial.weight"].reshape(VH, 9)
            out[q + "out_proj"] = g[b + "conv2d_out_proj.weight"]
        else:
            out[q + "qkv"] = np.concatenate([g[b + f"attn_{n}.weight"] for n in "qkv"])
            out[q + "q_norm"], out[q + "k_norm"] = g[b + "attn_q_norm.weight"], g[b + "attn_k_norm.weight"]
            out[q + "o_proj"] = g[b + "attn_out.weight"]
        out[q + "w13"] = np.concatenate([g[b + "ffn_gate.weight"], g[b + "ffn_up.weight"]])
        out[q + "w2"] = g[b + "ffn_down.weight"]
    for k, n in (("p.ln_w", "input_norm.weight"), ("p.ln_b", "input_norm.bias"), ("p.l1_w", "0.weight"), ("p.l1_b", "0.bias"),
                 ("p.l2_w", "2.weight"), ("p.l2_b", "2.bias")):
        out[k] = g["mm." + n]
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
        for k, a in out.items():
            f.seek(data0 + index[k][0])
            f.write(a.astype(np.float16).tobytes())
        f.truncate(data0 + off)
    print(f"wrote {dst}: {len(out)} tensors, {off / 1e9:.2f} GB fp16")


def prepare(kind):
    """The engine's files for "text" or "vision", downloaded and written on first use:
    {"dir": tokenizer and configuration, "model", "draft"[, "vision"]: the engine's files}."""
    from huggingface_hub import hf_hub_download
    k = KINDS[kind]
    d = os.path.join(MODELS, k["hf"].split("/")[1])
    for f in ("config.json", "tokenizer.json") + (("chat_template.jinja", "processor_config.json") if kind == "vision" else ()):
        hf_hub_download(k["hf"], f, local_dir=d)
    get = lambda part: hf_hub_download(*k[part], local_dir=MODELS)
    out = {"dir": d, **{part: os.path.join(MODELS, k[part][1].replace(".gguf", ".bin")) for part in ("target", "draft", "tower") if part in k}}
    full = json.load(open(os.path.join(d, "config.json")))
    cfg = {**full["text_config"], "tie_word_embeddings": full.get("tie_word_embeddings", True)} if "text_config" in full else full
    types = "".join({"conv": "c", "full_attention": "f", "sliding_attention": "s"}[t] for t in cfg["layer_types"])
    if not os.path.exists(out["target"]) or not os.path.exists(out["draft"]):
        src = get("target")
        tensors = load_gguf_tensors(src, cfg, types)
        embed = tensors["embed"]
        tensors.update(screen_head(embed, 32))
        write_model(out["target"], target_lines(cfg, types, "int4") + ["group 32", f"source {k['target'][1]}"], tensors, False)
        lines, tensors = load_dflash2_tensors(get("draft"))
        ids = draft_vocab(np.load(os.path.join(HERE, "token_freq_mix.npy")), k["vocab"], d)
        tensors["lm_head"], tensors["sel_succ"] = embed[ids], tensors["sel_succ"][ids]  # drafts only from these tokens
        tensors["dvocab"] = ids.astype(np.int32)
        write_model(out["draft"], ["LFM1", "kind draft", *lines, f"draft_vocab {k['vocab']}", "format int4", "group 32"], tensors, True, 32)
    if "tower" in k and not os.path.exists(out["tower"]):
        convert_vision(get("tower"), out["tower"], full)
    return out


def tokenizer(model_dir):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))


def chat_template(history, thinking=True):
    """LFM3's chat template for (role, text) turns: earlier assistant turns without their
    reasoning, then the generation prompt, with <think> open when thinking is on."""
    text = "<|startoftext|>"
    for role, content in history:
        text += f"<|im_start|>{role}\n" + ("<think></think>" if role == "assistant" else "") + content + "<|im_end|>\n"
    return text + "<|im_start|>assistant\n" + ("<think>" if thinking else "<think></think>")


def picture_grid(w, h, model_dir):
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


def picture(src, out, model_dir):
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


def vl_template(model_dir):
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
