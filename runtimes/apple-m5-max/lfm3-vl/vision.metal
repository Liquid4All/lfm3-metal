// vision.metal: LFM3-VL's vision tower and projector, and the processor's resize (vision.h). A copy of apple-m5-max/d1's d1.metal
// (that runtime's exactness checks hold for it); the text-model kernels in it go unused here.
// Layouts: activations token-major [rows][features] (rows padded to 128, padding rows zero); weights
// nn.Linear [N][K] fp16 row-major; residual streams fp32. GEMMs and attention run on the tensor units
// (MetalPerformancePrimitives matmul2d); everything else is small memory-bound kernels.
// Attention (EXPERIMENTS.md, attention 2 and 3): the score scale is folded into Q by qk_rope (flag 4; the host
// always sets it), exp2 runs in half (P is half anyway); attn6's lazy row maxima move when a score passes them by 2^LAZY.
#define LAZY 8
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Prm {           // d1.mm sets it per dispatch
  uint M, N, K;        // GEMM rows, cols, inner
  uint ldx, ldy;       // row strides (elements) of X / Y
  uint H;              // hidden of a norm
  uint T;              // tokens (attention rows / keys)
  uint Hq, Hkv;        // attention heads
  uint s;              // keys [0, s) every query sees (d1's set attention: the state)
  uint rot;            // RoPE: rotated frequency pairs (text)
  float theta, eps;
  uint flag;           // kernel-specific
  uint ks, zstride;    // GEMM: K slices (grid z), elements between the slices' fp32 partial outputs
};

constant constexpr float LOG2E = 1.4426950408889634f;
inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
// erf (Abramowitz & Stegun 7.1.26, |error| < 1.5e-7) for the projector's exact GELU
inline float erf_(float x) {
  const float t = 1.0f / (1.0f + 0.3275911f * fabs(x));
  const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-x * x);
  return copysign(y, x);
}
inline float gelu(float x) { return 0.5f * x * (1.0f + erf_(x * 0.7071067811865476f)); }

// Sum over the threadgroup (nsg simdgroups); every thread gets the result.
inline float tg_sum(float v, threadgroup float* red, uint sg, uint lane, uint nsg) {
  v = simd_sum(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) red[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0;
  for (uint i = 0; i < nsg; ++i) s += red[i];
  return s;
}

// ---------------------------------------------------------------- GEMM on the tensor units
// Y[M][N] = X[M][K] W[N][K]^T. A threadgroup of GM x GN simdgroups owns (GM SM) x (GN SN) of Y; each
// simdgroup accumulates its SM x SN tile over K in a cooperative tensor (operands straight from device
// memory, KC at a time) and writes it through the epilogue:
//   EPI 0: half   1: float   2: SwiGLU, W = [w1; w3] (2N rows): silu(X w1) * (X w3)   3: + bias, GELU
//   4: + bias   7: + bias, SiLU   5: float, added to Y (residual)   6: the conv gate: (X w_B) * (X w_x), w_x at row p.s
template <uint SM, uint SN, uint GM, uint GN, uint KC, int EPI>
kernel void gemm(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device void* Y [[buffer(2)]],
                 constant Prm& p [[buffer(3)]], device const half* bias [[buffer(4)]],
                 uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint m0 = tg.y * (SM * GM) + (sg / GN) * SM, n0 = tg.x * (SN * GN) + (sg % GN) * SN;
  // K slices (grid z): slice z takes [kb, ke) and, as fp32 (EPI 1), writes Y + z zstride
  constexpr uint KCC = KC ? KC : 64;
  const uint kper = (p.K / max(p.ks, 1u) + KCC - 1) / KCC * KCC, kb = tg.z * kper, ke = min(p.K, kb + kper);
  if (EPI == 1) Y = (device float*)Y + size_t(tg.z) * p.zstride;
  if (m0 >= p.M || n0 >= p.N) return;
  constexpr bool WK = KC == 0;  // one run over the whole K: the op pipelines its own loop (+1-4%)
  constexpr int KD = WK ? dynamic_length_v<int> : int(KC);
  constexpr auto desc = matmul2d_descriptor(SM, SN, KD, false, true, false,
                                            WK ? matmul2d_descriptor::mode::multiply : matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  using XT = conditional_t<WK, tensor<device half, dextents<int32_t, 2>, tensor_inline>, tensor<device half, extents<int32_t, KC, SM>, tensor_inline>>;
  using WT = conditional_t<WK, tensor<device half, dextents<int32_t, 2>, tensor_inline>, tensor<device half, extents<int32_t, KC, SN>, tensor_inline>>;
  auto c = op.template get_destination_cooperative_tensor<XT, WT, float>();
  for (uint16_t i = 0; i < c.get_capacity(); ++i)
    if (c.is_valid_element(i)) c[i] = 0;
  const uint K = p.K;
#ifdef GEMM_SAME  // probe: every simdgroup reads the same operands (cache-resident), timing only
  device const half* xr = X + (GEMM_SAME == 2 ? size_t(m0) * p.ldx : 0);
  device const half* wr = W + (GEMM_SAME == 3 ? size_t(n0) * K : 0);
#else
  device const half* xr = X + size_t(m0) * p.ldx;
  device const half* wr = W + size_t(n0) * K;
#endif
  (void)ke;
  if constexpr (EPI == 2 || EPI == 6) {  // two weight blocks: SwiGLU (w3 at row N), or the conv gate (x at row p.s)
    auto c3 = op.template get_destination_cooperative_tensor<XT, WT, float>();
    for (uint16_t i = 0; i < c3.get_capacity(); ++i)
      if (c3.is_valid_element(i)) c3[i] = 0;
    device const half* wr3 = W + size_t((EPI == 6 ? p.s : p.N) + n0) * K;
    if constexpr (WK) {
      XT tX((device half*)xr, dextents<int32_t, 2>(K, SM), array<int32_t, 2>{1, int32_t(p.ldx)});
      WT tW((device half*)wr, dextents<int32_t, 2>(K, SN), array<int32_t, 2>{1, int32_t(K)});
      WT tW3((device half*)wr3, dextents<int32_t, 2>(K, SN), array<int32_t, 2>{1, int32_t(K)});
      op.run(tX, tW, c);
      op.run(tX, tW3, c3);
    } else
    for (uint k0 = 0; k0 < K; k0 += KC) {
      XT tX((device half*)xr + k0, extents<int32_t, KC, SM>(), array<int32_t, 2>{1, int32_t(p.ldx)});
      WT tW((device half*)wr + k0, extents<int32_t, KC, SN>(), array<int32_t, 2>{1, int32_t(K)});
      WT tW3((device half*)wr3 + k0, extents<int32_t, KC, SN>(), array<int32_t, 2>{1, int32_t(K)});
      op.run(tX, tW, c);
      op.run(tX, tW3, c3);
    }
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
      if (!c.is_valid_element(i)) continue;
      const auto ix = c.get_multidimensional_index(i);
      const uint n = n0 + ix[0], m = m0 + ix[1];
      if (m >= p.M || n >= p.N) continue;
      const float v = c[i];
      ((device half*)Y)[size_t(m) * p.ldy + n] = half((EPI == 2 ? v * sigmoid(v) : v) * c3[i]);
    }
    return;
  } else {
    if constexpr (WK) {
      XT tX((device half*)xr + kb, dextents<int32_t, 2>(ke - kb, SM), array<int32_t, 2>{1, int32_t(p.ldx)});
      WT tW((device half*)wr + kb, dextents<int32_t, 2>(ke - kb, SN), array<int32_t, 2>{1, int32_t(K)});
      op.run(tX, tW, c);
    } else
    for (uint k0 = kb; k0 < ke; k0 += KC) {
      XT tX((device half*)xr + k0, extents<int32_t, KC, SM>(), array<int32_t, 2>{1, int32_t(p.ldx)});
      WT tW((device half*)wr + k0, extents<int32_t, KC, SN>(), array<int32_t, 2>{1, int32_t(K)});
      op.run(tX, tW, c);
    }
    for (uint16_t i = 0; i < c.get_capacity(); ++i) {
      if (!c.is_valid_element(i)) continue;
      const auto ix = c.get_multidimensional_index(i);  // (column, row)
      const uint n = n0 + ix[0], m = m0 + ix[1];
      if (m >= p.M || n >= p.N) continue;
      const size_t o = size_t(m) * p.ldy + n;
      float v = c[i];
      if (EPI == 1) ((device float*)Y)[o] = v;
      else if (EPI == 5) ((device float*)Y)[o] += v;
      else {
        if (EPI == 3) v = gelu(v + float(bias[n]));
        if (EPI == 4) v += float(bias[n]);
        if (EPI == 7) v += float(bias[n]), v = v * sigmoid(v);
        ((device half*)Y)[o] = half(v);
      }
    }
  }
}
#define GEMM1(sm, sn, gm, gn, kc, epi, sfx) \
  template [[host_name("gemm_" #sm "_" #sn "_" #gm "_" #gn "_" #kc sfx)]] kernel void gemm<sm, sn, gm, gn, kc, epi>( \
      device const half*, device const half*, device void*, constant Prm&, device const half*, uint3, uint);
#define GEMM(sm, sn, gm, gn, kc) GEMM1(sm, sn, gm, gn, kc, 0, "") GEMM1(sm, sn, gm, gn, kc, 1, "_f32") \
  GEMM1(sm, sn, gm, gn, kc, 2, "_swiglu") GEMM1(sm, sn, gm, gn, kc, 3, "_gelu") GEMM1(sm, sn, gm, gn, kc, 4, "_bias") \
  GEMM1(sm, sn, gm, gn, kc, 5, "_acc") GEMM1(sm, sn, gm, gn, kc, 6, "_gate") GEMM1(sm, sn, gm, gn, kc, 7, "_bsilu")
// the engine's (d1.mm Engine::gc*) and a few others for --bench-gemm (EXPERIMENTS.md: 64 x 64 a simdgroup spills)
GEMM(32, 64, 2, 2, 64) GEMM(32, 32, 2, 2, 64) GEMM(32, 64, 1, 4, 64) GEMM(32, 32, 1, 4, 64) GEMM(16, 64, 2, 2, 32)
GEMM(32, 32, 2, 2, 32) GEMM(64, 32, 2, 2, 64) GEMM(64, 64, 2, 2, 64) GEMM(16, 32, 1, 4, 32) GEMM(32, 64, 2, 2, 128)
GEMM(32, 64, 2, 2, 0) GEMM(32, 32, 2, 2, 0)  // KC 0: whole K in one run (EXPERIMENTS.md: a tie end to end)

// ---------------------------------------------------------------- pictures: the processor's resize and patches
// The processor's uint8 antialiased bicubic resize (torch's integer path, d1read.resize_uint8): a pass along one axis,
// each output the sum of NT fixed-point taps (from the host: lo, q) times the inputs, rounded as (sum + half) >> shift
// and clamped; integer sums, so bit-exact. Grid (W_out, H_out, 3). axis 1: along the width, else the height.
struct Rsz { uint W_in, H_in, W_out, H_out, nt, shift, axis; };
kernel void rsz_pass(device const uchar* src [[buffer(0)]], device uchar* dst [[buffer(1)]], device const int* lo [[buffer(2)]],
                     device const int* q [[buffer(3)]], constant Rsz& r [[buffer(4)]], uint3 g [[thread_position_in_grid]]) {
  const uint x = g.x, y = g.y, c = g.z;
  if (x >= r.W_out || y >= r.H_out) return;
  const uint o = r.axis ? x : y;
  const int l = lo[o];
  int s = 0;
  for (uint k = 0; k < r.nt; ++k) {
    const uint j = uint(l) + k;
    const int w = q[o * r.nt + k];
    if (r.axis) { if (j < r.W_in) s += w * int(src[(size_t(y) * r.W_in + j) * 3 + c]); }
    else if (j < r.H_in) s += w * int(src[(size_t(j) * r.W_in + x) * 3 + c]);
  }
  dst[(size_t(y) * r.W_out + x) * 3 + c] = uchar(clamp((s + (1 << (r.shift - 1))) >> r.shift, 0, 255));
}
// The resized picture (uint8 [H_out][W_out][3]) to fp16 patches [H_out/16 x W_out/16][1536] in merge-block order, as
// d1.py's patchify: (u / 255 - 0.5) / 0.5 in float32 (an IEEE division, as numpy's), the picture as a temporal pair.
// Grid (1536, patches).
kernel void rsz_patches(device const uchar* img [[buffer(0)]], device half* out [[buffer(1)]], constant Rsz& r [[buffer(2)]],
                        uint2 g [[thread_position_in_grid]]) {
  const uint f = g.x, row = g.y, gw = r.W_out / 16, gh = r.H_out / 16;
  if (f >= 1536 || row >= gh * gw) return;
  const uint c = f / 512, yy = (f / 16) % 16, xx = f % 16;
  const uint e = row % 2, b = (row / 2) % 2, ad = row / 4, d = ad % (gw / 2), a = ad / (gw / 2);
  const uint py = (a * 2 + b) * 16 + yy, px = (d * 2 + e) * 16 + xx;
  const float v = precise::divide(float(img[(size_t(py) * r.W_out + px) * 3 + c]), 255.0f);
  out[size_t(row) * 1536 + f] = half(precise::divide(v - 0.5f, 0.5f));
}

// ---------------------------------------------------------------- norms
// One threadgroup of 256 threads per row; H = 256 NV.
// Text embedding: h = E[ids[t]] (or image / video feature src[t] >= 0), x = rmsnorm(h) w.
template <uint NV>
kernel void embed_norm(device const int* ids [[buffer(0)]], device const int* src [[buffer(1)]], device const half* E [[buffer(2)]],
                       device const half* feats [[buffer(3)]], device float* h [[buffer(4)]], device half* x [[buffer(5)]],
                       device const half* w [[buffer(6)]], constant Prm& p [[buffer(7)]], uint m [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8];
  const uint H = 256 * NV;
  device const half* e = src[m] >= 0 ? feats + size_t(src[m]) * H : E + size_t(ids[m]) * H;
  float v[NV], ss = 0;
  for (uint j = 0; j < NV; ++j) v[j] = e[t + 256 * j], ss += v[j] * v[j], h[size_t(m) * H + t + 256 * j] = v[j];
  const float inv = rsqrt(tg_sum(ss, red, sg, lane, 8) / H + p.eps);
  for (uint j = 0; j < NV; ++j) x[size_t(m) * H + t + 256 * j] = half(v[j] * inv * float(w[t + 256 * j]));
}
template [[host_name("embed_norm")]] kernel void embed_norm<8>(device const int*, device const int*, device const half*, device const half*,
    device float*, device half*, device const half*, constant Prm&, uint, uint, uint, uint);

// h += post ? rmsnorm(o) w_post : o (flag 1: h = ..., the vision embedding); x = rmsnorm(h) w_next
// (flag 2: x = layernorm(h) w_next + b, the projector's, eps 1e-6).
template <uint NV, bool POST, typename OT = half>
kernel void residual_norm(device const OT* o [[buffer(0)]], device float* h [[buffer(1)]], device const half* w_post [[buffer(2)]],
                          device const half* w_next [[buffer(3)]], device half* x [[buffer(4)]], constant Prm& p [[buffer(5)]],
                          device const half* b_next [[buffer(6)]], uint m [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8];
  constexpr uint H = 256 * NV;
  o += size_t(m) * H, h += size_t(m) * H, x += size_t(m) * H;
  float ov[NV], hv[NV], ss = 0;
  for (uint j = 0; j < NV; ++j) {
    ov[j] = (p.flag & 4) ? 0.0f : float(o[t + 256 * j]);  // flag 4: the GEMM already added o into h
    if (is_same_v<OT, float>)  // the GEMM's K slices
      for (uint z = 1; z < p.ks; ++z) ov[j] += o[size_t(z) * p.zstride + t + 256 * j];
    ss += ov[j] * ov[j];
  }
  const float inv_o = POST ? rsqrt(tg_sum(ss, red, sg, lane, 8) / H + p.eps) : 1.0f;
  float sh = 0, sm = 0;
  for (uint j = 0; j < NV; ++j) {
    const uint i = t + 256 * j;
    hv[j] = ((p.flag & 3) == 1 ? 0.0f : h[i]) + ov[j] * inv_o * (POST ? float(w_post[i]) : 1.0f);
    if (!(p.flag & 4)) h[i] = hv[j];
    sh += hv[j] * hv[j], sm += hv[j];
  }
  if ((p.flag & 3) == 2) {  // layernorm
    const float mean = tg_sum(sm, red, sg, lane, 8) / H;
    float sv = 0;
    for (uint j = 0; j < NV; ++j) sv += (hv[j] - mean) * (hv[j] - mean);
    const float inv = rsqrt(tg_sum(sv, red, sg, lane, 8) / H + 1e-6f);
    for (uint j = 0; j < NV; ++j) x[t + 256 * j] = half((hv[j] - mean) * inv * float(w_next[t + 256 * j]) + float(b_next[t + 256 * j]));
    return;
  }
  const float inv_h = rsqrt(tg_sum(sh, red, sg, lane, 8) / H + p.eps);
  if ((p.flag & 3) == 3) {  // the audio encoder's end: rmsnorm (w_next), then the projector's layernorm (w_post, b_next; eps p.theta)
    float y[NV], sy = 0;
    for (uint j = 0; j < NV; ++j) y[j] = hv[j] * inv_h * float(w_next[t + 256 * j]), sy += y[j];
    const float mean = tg_sum(sy, red, sg, lane, 8) / H;
    float sv = 0;
    for (uint j = 0; j < NV; ++j) sv += (y[j] - mean) * (y[j] - mean);
    const float inv = rsqrt(tg_sum(sv, red, sg, lane, 8) / H + p.theta);
    for (uint j = 0; j < NV; ++j) x[t + 256 * j] = half((y[j] - mean) * inv * float(w_post[t + 256 * j]) + float(b_next[t + 256 * j]));
    return;
  }
  for (uint j = 0; j < NV; ++j) x[t + 256 * j] = half(hv[j] * inv_h * float(w_next[t + 256 * j]));
}
#define RESNORM(nv, post, ot, name) template [[host_name(name)]] kernel void residual_norm<nv, post, ot>(device const ot*, device float*, \
    device const half*, device const half*, device half*, constant Prm&, device const half*, uint, uint, uint, uint);
RESNORM(8, true, half, "residual_norm") RESNORM(4, false, half, "vresidual_norm") RESNORM(4, true, half, "vembed_norm")
RESNORM(8, true, float, "residual_norm_f") RESNORM(4, false, float, "vresidual_norm_f") RESNORM(3, false, half, "aresidual_norm")

// Gather rows: dst[i] = src[rows[i]] (H halves a row)
kernel void gather(device const half* src [[buffer(0)]], device const int* rows [[buffer(1)]], device half* dst [[buffer(2)]],
                   constant Prm& p [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  if (g.x < p.H) dst[size_t(g.y) * p.H + g.x] = src[size_t(rows[g.y]) * p.H + g.x];
}

kernel void gather_f(device const float* src [[buffer(0)]], device const int* rows [[buffer(1)]], device float* dst [[buffer(2)]],
                     constant Prm& p [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  if (g.x < p.H) dst[size_t(g.y) * p.H + g.x] = src[size_t(rows[g.y]) * p.H + g.x];
}

// ---------------------------------------------------------------- short convolutions
// Gated inputs (the in_proj GEMM's "_gate" epilogue): g = B x and C, each [rows][H]. Text: y = C * causal_conv7(g).
kernel void short_conv_g(device const half* g [[buffer(0)]], device const half* w [[buffer(1)]], device half* y [[buffer(2)]],
                         constant Prm& p [[buffer(3)]], device const half* C [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint H = p.H, c = gid.x, t0 = gid.y * 16;
  if (c >= H || t0 >= p.T) return;
  float win[7], wc[7];
  for (uint j = 0; j < 7; ++j) wc[j] = w[c * 7 + j];
  for (uint j = 0; j < 6; ++j) {
    const int t = int(t0) - 6 + int(j);
    win[j] = t >= 0 ? float(g[size_t(t) * H + c]) : 0.0f;
  }
  for (uint t = t0; t < min(t0 + 16, p.T); ++t) {
    win[6] = g[size_t(t) * H + c];
    float acc = 0;
    for (uint j = 0; j < 7; ++j) acc = fma(wc[j], win[j], acc);
    y[size_t(t) * H + c] = half(float(C[size_t(t) * H + c]) * acc);
    for (uint j = 0; j < 6; ++j) win[j] = win[j + 1];
  }
}
// the pruned tail's (compact rows, orig[i]: each one's token)
kernel void short_conv_cg(device const half* g [[buffer(0)]], device const half* w [[buffer(1)]], device half* y [[buffer(2)]],
                          constant Prm& p [[buffer(3)]], device const int* orig [[buffer(4)]], device const half* C [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
  const uint H = p.H, c = gid.x, i = gid.y;
  if (c >= H || i >= p.T) return;
  float acc = 0;
  for (uint j = 0; j < 7; ++j) {
    if (j > i || orig[i - j] != orig[i] - int(j)) break;
    acc = fma(float(w[c * 7 + 6 - j]), float(g[size_t(i - j) * H + c]), acc);
  }
  y[size_t(i) * H + c] = half(float(C[size_t(i) * H + c]) * acc);
}
// Vision: y = C * conv3x3(g) over each frame's patch grid (as vconv)
kernel void vconv_g(device const half* g [[buffer(0)]], device const half* w [[buffer(1)]], device half* y [[buffer(2)]],
                    constant Prm& p [[buffer(3)]], device const int4* fi [[buffer(4)]], device const half* C [[buffer(5)]],
                    uint2 gid [[thread_position_in_grid]]) {
  const uint H = p.H, c = gid.x, t = gid.y;
  if (c >= H || t >= p.T) return;
  const int4 f = fi[t];
  const int j = int(t) - f.x, Wb = f.z / 2;
  const int blk = j >> 2, hh = (blk / Wb) * 2 + ((j >> 1) & 1), ww = (blk % Wb) * 2 + (j & 1);
  float acc = 0;
  for (int dh = -1; dh <= 1; ++dh)
    for (int dw = -1; dw <= 1; ++dw) {
      const int a = hh + dh, b = ww + dw;
      if (a < 0 || b < 0 || a >= f.y || b >= f.z) continue;
      const size_t r = size_t(f.x + ((((a >> 1) * Wb + (b >> 1)) << 2) | ((a & 1) << 1) | (b & 1)));
      acc = fma(float(w[c * 9 + (dh + 1) * 3 + (dw + 1)]), float(g[r * H + c]), acc);
    }
  y[size_t(t) * H + c] = half(float(C[size_t(t) * H + c]) * acc);
}
// The pruned tail's conv over p.T compact rows (orig[i]: each one's token, increasing): a row's window is the
// compact rows before it that are its own tokens' predecessors (the answer slots' windows are complete).
kernel void short_conv_c(device const half* u [[buffer(0)]], device const half* w [[buffer(1)]], device half* y [[buffer(2)]],
                         constant Prm& p [[buffer(3)]], device const int* orig [[buffer(4)]], device const int* seg [[buffer(5)]],
                         uint2 g [[thread_position_in_grid]]) {
  const uint H = p.H, c = g.x, i = g.y;
  if (c >= H || i >= p.T) return;
  float acc = 0;
  for (uint j = 0; j < 7; ++j) {  // tap 6 - j reads token orig[i] - j
    if (j > i || orig[i - j] != orig[i] - int(j) || orig[i] - int(j) < seg[orig[i]]) break;  // not before its sequence
    device const half* row = u + size_t(i - j) * 3 * H;
    acc = fma(float(w[c * 7 + 6 - j]), float(row[c]) * float(row[2 * H + c]), acc);
  }
  y[size_t(i) * H + c] = half(float(u[size_t(i) * 3 * H + H + c]) * acc);
}
// Text: u = in_proj [T][B | C | x] (3H); y = C * causal_conv7(B * x), zero before token 0.
// One thread per (channel, block of 16 tokens).
constant constexpr uint KW = 7, CB = 16;
kernel void short_conv(device const half* u [[buffer(0)]], device const half* w [[buffer(1)]], device half* y [[buffer(2)]],
                       constant Prm& p [[buffer(3)]], device const int* seg [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  const uint H = p.H, c = g.x, t0 = g.y * CB;
  if (c >= H || t0 >= p.T) return;
  float win[KW], wc[KW];
  for (uint j = 0; j < KW; ++j) wc[j] = w[c * KW + j];
  for (uint j = 0; j < KW - 1; ++j) {
    const int t = int(t0) - int(KW - 1) + int(j);
    win[j] = t >= seg[t0] ? float(u[size_t(t) * 3 * H + c]) * float(u[size_t(t) * 3 * H + 2 * H + c]) : 0.0f;
  }
  for (uint t = t0; t < min(t0 + CB, p.T); ++t) {
    device const half* row = u + size_t(t) * 3 * H;
    if (t > t0 && seg[t] == int(t))  // a packed sequence starts: its window holds none of the one before
      for (uint j = 0; j < KW - 1; ++j) win[j] = 0.0f;
    win[KW - 1] = float(row[c]) * float(row[2 * H + c]);
    float acc = 0;
    for (uint j = 0; j < KW; ++j) acc = fma(wc[j], win[j], acc);
    y[size_t(t) * H + c] = half(float(row[H + c]) * acc);
    for (uint j = 0; j < KW - 1; ++j) win[j] = win[j + 1];
  }
}

// Vision: u = in_proj [N][B | C | x] (3H); y = C * conv3x3(B * x) over each frame's patch grid (zero padding).
// Patches are in merge-block order (2 x 2 blocks, raster over blocks, raster inside); fi[t] = (frame's first
// patch, grid height, grid width).
kernel void vconv(device const half* u [[buffer(0)]], device const half* w [[buffer(1)]], device half* y [[buffer(2)]],
                  constant Prm& p [[buffer(3)]], device const int4* fi [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  const uint H = p.H, c = g.x, t = g.y;
  if (c >= H || t >= p.T) return;
  const int4 f = fi[t];
  const int j = int(t) - f.x, Wb = f.z / 2;
  const int blk = j >> 2, hh = (blk / Wb) * 2 + ((j >> 1) & 1), ww = (blk % Wb) * 2 + (j & 1);
  float acc = 0;
  for (int dh = -1; dh <= 1; ++dh)
    for (int dw = -1; dw <= 1; ++dw) {
      const int a = hh + dh, b = ww + dw;
      if (a < 0 || b < 0 || a >= f.y || b >= f.z) continue;
      const size_t r = size_t(f.x + ((((a >> 1) * Wb + (b >> 1)) << 2) | ((a & 1) << 1) | (b & 1))) * 3 * H;
      acc = fma(float(w[c * 9 + (dh + 1) * 3 + (dw + 1)]), float(u[r + c]) * float(u[r + 2 * H + c]), acc);
    }
  y[size_t(t) * H + c] = half(float(u[size_t(t) * 3 * H + H + c]) * acc);
}

// ---------------------------------------------------------------- audio (d1-Omni)
// Downsampler, one clip a dispatch: Conv2d over (mel, time), kernel 3 x 3 (kh over mel, kw over time), stride 2,
// zero padding 1 (the clip's ends included). Activations are [time][mel][channel].
// conv_in: one input channel, x = log-mel [T][NM] -> y [T1][NM / 2][C], SiLU.
kernel void aconv_in(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]], device const half* b [[buffer(2)]],
                     device half* y [[buffer(3)]], constant Prm& p [[buffer(4)]], uint3 g [[thread_position_in_grid]]) {
  const uint C = p.H, NM = p.K, c = g.x, f = g.y, t = g.z, F1 = NM / 2;  // p.T: input frames, p.M: output frames
  if (c >= C || f >= F1 || t >= p.M) return;
  float acc = float(b[c]);
  for (int kh = 0; kh < 3; ++kh)
    for (int kw = 0; kw < 3; ++kw) {
      const int fi = int(2 * f) - 1 + kh, ti = int(2 * t) - 1 + kw;
      if (fi < 0 || fi >= int(NM) || ti < 0 || ti >= int(p.T)) continue;
      acc = fma(float(w[c * 9 + kh * 3 + kw]), float(x[size_t(ti) * NM + fi]), acc);
    }
  y[(size_t(t) * F1 + f) * C + c] = half(acc * sigmoid(acc));
}
// depthwise 3 x 3, stride 2, + bias (no activation: the 1 x 1 GEMM after it applies its own): [Tin][Fin][C] -> [Tout][Fin / 2][C]
kernel void adwconv(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]], device const half* b [[buffer(2)]],
                    device half* y [[buffer(3)]], constant Prm& p [[buffer(4)]], uint3 g [[thread_position_in_grid]]) {
  const uint C = p.H, Fin = p.K, c = g.x, f = g.y, t = g.z, Fo = Fin / 2;
  if (c >= C || f >= Fo || t >= p.M) return;
  float acc = float(b[c]);
  for (int kh = 0; kh < 3; ++kh)
    for (int kw = 0; kw < 3; ++kw) {
      const int fi = int(2 * f) - 1 + kh, ti = int(2 * t) - 1 + kw;
      if (fi < 0 || fi >= int(Fin) || ti < 0 || ti >= int(p.T)) continue;
      acc = fma(float(w[c * 9 + kh * 3 + kw]), float(x[(size_t(ti) * Fin + fi) * C + c]), acc);
    }
  y[(size_t(t) * Fo + f) * C + c] = half(acc);
}
// The encoder's LFM2 short conv, width 3, within each clip: u = in_proj [A][B | C | x], y = C * causal_conv3(B * x);
// seg[t]: the first row of t's clip (rows before it are zeros to the conv).
kernel void aconv3(device const half* u [[buffer(0)]], device const half* w [[buffer(1)]], device half* y [[buffer(2)]],
                   constant Prm& p [[buffer(3)]], device const int* seg [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  const uint H = p.H, c = g.x, t = g.y;
  if (c >= H || t >= p.T) return;
  const int s0 = seg[t];
  float acc = 0;
  for (int j = 0; j < 3; ++j) {
    const int r = int(t) - 2 + j;
    if (r < s0) continue;
    device const half* row = u + size_t(r) * 3 * H;
    acc = fma(float(w[c * 3 + j]), float(row[c]) * float(row[2 * H + c]), acc);
  }
  y[size_t(t) * H + c] = half(float(u[size_t(t) * 3 * H + H + c]) * acc);
}

// ---------------------------------------------------------------- attention
// q / k RMSNorm over the head and RoPE, in place on the fused projection rows qkv [T][ldx]
// (q heads | k heads | v heads | ...). Grid (Hq + Hkv heads, T), D threads.
// flag 0 (text): position t, the first rot frequency pairs of theta^(-2i/D) rotate (rotate-half).
// flag 1 (vision, axial): pos[t] = (row, column); pair i < D/4 rotates by row * theta^(-4i/D), the next D/4 by column.
template <uint D>
kernel void qk_rope(device half* qkv [[buffer(0)]], device const half* qn [[buffer(1)]], device const half* kn [[buffer(2)]],
                    constant Prm& p [[buffer(3)]], device const int2* pos [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                    uint d [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8], buf[D];
  const uint head = g.x, t = g.y;
  device half* r = qkv + size_t(t) * p.ldx + head * D;
  const float v = r[d];
  const float inv = rsqrt(tg_sum(v * v, red, sg, lane, D / 32) / D + p.eps);
  const float xv = v * inv * float(head < p.Hq ? qn[d] : kn[d]);
  buf[d] = xv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint i = d % (D / 2);
  float ang = -1;
  if ((p.flag & 1) == 0) {  // flag 8: the position is pos[t].x (audio clips restart at 0), else t
    if (i < p.rot) ang = ((p.flag & 8) ? float(pos[t].x) : float(t)) * pow(p.theta, -2.0f * float(i) / float(D));
  } else {
    const int2 hw = pos[t];
    const uint q = D / 4;
    ang = (i < q ? float(hw.x) : float(hw.y)) * pow(p.theta, -2.0f * float(i % q) / float(D / 2));
  }
  float out = xv;
  if (ang >= 0) {
    const float c = cos(ang), s = sin(ang);
    out = d < D / 2 ? xv * c - buf[d + D / 2] * s : xv * c + buf[d - D / 2] * s;
  }
  r[d] = half((p.flag & 4) && head < p.Hq ? out * LOG2E * rsqrt(float(D)) : out);
}
template [[host_name("qk_rope")]] kernel void qk_rope<128>(device half*, device const half*, device const half*, constant Prm&,
    device const int2*, uint2, uint, uint, uint);
template [[host_name("vqk_rope")]] kernel void qk_rope<64>(device half*, device const half*, device const half*, constant Prm&,
    device const int2*, uint2, uint, uint, uint);
template [[host_name("aqk_rope")]] kernel void qk_rope<96>(device half*, device const half*, device const half*, constant Prm&,
    device const int2*, uint2, uint, uint, uint);

// Flash attention on the tensor units. Query t sees key k iff k < s or lo[t] <= k < hi[t]:
//   d1's set attention (full layers): the state rows see [0, T), a question's rows the state (s) and their own
//   question; a sliding layer: [t - window + 1, t + 1), s = 0; vision: the frame's patches, s = 0.
// GATE: the output is multiplied by sigmoid(qkv[t][(Hq + 2 Hkv) D + head]) (text).
// Register-resident: S = Q K^T stays in the QK op's cooperative tensor,
// the mask, the lazy row maximum and the row sums run in registers, and P becomes the PV op's left operand in
// place. Destination layout (probed, bench/probe): a lane holds rows ra and ra + 8; the lanes sharing a row
// differ in lane bits 0 and 3, so row reductions are two shuffle-xors. One simdgroup per 16 rows of one head;
// threadgroup: G heads (one kv head) x RB row blocks.
template <uint D, uint G, uint RB, bool GATE, uint FK, bool QREG = true>
kernel void attn(device const half* qkv [[buffer(0)]], device half* O [[buffer(1)]], device const int* lo [[buffer(2)]],
                  device const int* hi [[buffer(3)]], constant Prm& p [[buffer(4)]], device const half* qsrc [[buffer(5)]],
                  uint2 tg [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint FQ = 16;
  const uint hk = tg.y, head = hk * G + sg % G, q0 = (tg.x * RB + sg / G) * FQ;
  // flag 2: p.M query rows of their own (qsrc, same row layout: the pruned tail's), keys all T rows of qkv
  const bool own_q = p.flag & 2;
  const uint NQ = own_q ? p.M : p.T;
  device const half* qs = own_q ? qsrc : qkv;
  if (q0 >= NQ) return;
  const uint ld = p.ldx, T = p.T, s = p.s;
  const float qscale = LOG2E * rsqrt(float(D));
  using QT = tensor<device half, extents<int32_t, D, FQ>, tensor_inline>;
  using KT = tensor<device half, extents<int32_t, D, FK>, tensor_inline>;
  using VT = tensor<device half, extents<int32_t, D, FK>, tensor_inline>;
  constexpr auto dqk = matmul2d_descriptor(FQ, FK, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto dpv = matmul2d_descriptor(FQ, D, FK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dqk, execution_simdgroup> qk;
  matmul2d<dpv, execution_simdgroup> pv;
  QT tQ((device half*)qs + size_t(q0) * ld + head * D, extents<int32_t, D, FQ>(), array<int32_t, 2>{1, int32_t(ld)});
  auto cQ = qk.template get_left_input_cooperative_tensor<half, half, float>();
  if (QREG) cQ.load(tQ);
  device const half* kb = qkv + (p.Hq + hk) * D;
  device const half* vb = qkv + (p.Hq + p.Hkv + hk) * D;
  auto cS = qk.template get_destination_cooperative_tensor<decltype(cQ), KT, float>();
  auto cPh = qk.template get_destination_cooperative_tensor<decltype(cQ), KT, half>();  // P, same layout as S
  auto cO = pv.template get_destination_cooperative_tensor<decltype(pv.template get_left_input_cooperative_tensor<half, half, float>()), VT, float>();
  uint ra = 1000, rb = 0;
  for (uint16_t i = 0; i < cS.get_capacity(); ++i)
    if (cS.is_valid_element(i)) { const uint r = uint(cS.get_multidimensional_index(i)[1]); ra = min(ra, r), rb = max(rb, r); }
  for (uint16_t i = 0; i < cO.get_capacity(); ++i)
    if (cO.is_valid_element(i)) cO[i] = 0;
  const uint qa = q0 + ra, qb = q0 + rb;
  const int loa = qa < NQ ? lo[qa] : int(T), hia = qa < NQ ? hi[qa] : 0, lob = qb < NQ ? lo[qb] : int(T), hib = qb < NQ ? hi[qb] : 0;
  const uint kmin = uint(simd_min(min(loa, lob))), kmax = uint(simd_max(max(hia, hib)));
  const uint e1 = (s + FK - 1) / FK * FK, b2 = max(e1, kmin / FK * FK), e2 = kmax;
  const uint n1 = s ? e1 / FK : 0, n2 = e2 > b2 ? (e2 - b2 + FK - 1) / FK : 0;
  float ma = -INFINITY, mb = -INFINITY, la = 0, lb = 0;
  for (uint it = 0; it < n1 + n2; ++it) {
    const uint k0 = it < n1 ? it * FK : b2 + (it - n1) * FK;
    KT tK((device half*)kb + size_t(k0) * ld, extents<int32_t, D, FK>(), array<int32_t, 2>{1, int32_t(ld)});
    if constexpr (QREG) qk.run(cQ, tK, cS);
    else qk.run(tQ, tK, cS);
    // a whole block inside every row's allowed keys needs no mask
    const bool all = k0 + FK <= T && (k0 + FK <= s || (int(k0) >= max(loa, lob) && int(k0 + FK) <= min(hia, hib)));
    const bool full_blk = simd_all(all);
    float xa = -INFINITY, xb = -INFINITY;
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
      if (!cS.is_valid_element(i)) continue;
      const auto ix = cS.get_multidimensional_index(i);
      const bool isa = uint(ix[1]) == ra;
      float v = cS[i];  // the scale is in Q (qk_rope flag 4)
      if (!full_blk) {
        const uint kp = k0 + ix[0];
        const int l_ = isa ? loa : lob, h_ = isa ? hia : hib;
        if (!(kp < T && (kp < s || (int(kp) >= l_ && int(kp) < h_)))) v = -INFINITY;
      }
      cS[i] = v;
      if (isa) xa = max(xa, v); else xb = max(xb, v);
    }
    xa = max(xa, simd_shuffle_xor(xa, 1)), xa = max(xa, simd_shuffle_xor(xa, 8));
    xb = max(xb, simd_shuffle_xor(xb, 1)), xb = max(xb, simd_shuffle_xor(xb, 8));
    const bool mva = xa > ma + 8.0f, mvb = xb > mb + 8.0f;
    const float na = mva ? xa : ma, nb = mvb ? xb : mb;
    const float ba = na == -INFINITY ? 0.0f : na, bb = nb == -INFINITY ? 0.0f : nb;
    const float aa = mva ? exp2(ma - ba) : 1.0f, ab = mvb ? exp2(mb - bb) : 1.0f;
    float sa = 0, sb = 0;
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
      if (!cS.is_valid_element(i)) continue;
      const bool isa = uint(cS.get_multidimensional_index(i)[1]) == ra;
      const half eh = exp2(half(cS[i] - (isa ? ba : bb)));  // P is half anyway
      const float e = eh;
      cPh[i] = eh;
      if (isa) sa += e; else sb += e;
    }
    sa += simd_shuffle_xor(sa, 1), sa += simd_shuffle_xor(sa, 8);
    sb += simd_shuffle_xor(sb, 1), sb += simd_shuffle_xor(sb, 8);
    la = la * aa + sa, lb = lb * ab + sb, ma = na, mb = nb;
    if (simd_any(mva || mvb))
      for (uint16_t i = 0; i < cO.get_capacity(); ++i)
        if (cO.is_valid_element(i)) cO[i] *= uint(cO.get_multidimensional_index(i)[1]) == ra ? aa : ab;
    auto cP = pv.template get_left_input_cooperative_tensor<half, half, float>(cPh);
    VT tV((device half*)vb + size_t(k0) * ld, extents<int32_t, D, FK>(), array<int32_t, 2>{1, int32_t(ld)});
    pv.run(cP, tV, cO);
  }
  const uint QS = p.Hq * D, gcol = (p.Hq + 2 * p.Hkv) * D + head;
  const float ga = GATE && qa < NQ ? sigmoid(float(qs[size_t(qa) * ld + gcol])) : 1.0f;
  const float gb = GATE && qb < NQ ? sigmoid(float(qs[size_t(qb) * ld + gcol])) : 1.0f;
  for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
    if (!cO.is_valid_element(i)) continue;
    const auto ix = cO.get_multidimensional_index(i);  // (dim, row)
    const bool isa = uint(ix[1]) == ra;
    const uint qq = q0 + ix[1];
    if (qq >= NQ) continue;
    O[size_t(qq) * QS + head * D + ix[0]] = half(cO[i] / (isa ? la : lb) * (isa ? ga : gb));
  }
}
#define ATTN(name, d, g, rb, gate, fk, qreg) template [[host_name(name)]] kernel void attn<d, g, rb, gate, fk, qreg>(device const half*, \
    device half*, device const int*, device const int*, constant Prm&, device const half*, uint2, uint, uint);
ATTN("attn_text", 128, 4, 1, true, 32, false) ATTN("attn_vision", 64, 2, 4, false, 64, true)
ATTN("attn_audio", 96, 2, 4, false, 32, true)

// 32 query rows of one head, 64 keys a step, 2 simdgroups. Simdgroup s computes S for all 32 rows over keys
// 32 s .. 32 s + 31 as a single-simdgroup op (32-row ops reach ~31 T MAC/s; one split over 2 simdgroups only 21 T);
// the two exchange their block row maxima (one barrier) so both use one base, write P (32 x 64) to threadgroup
// memory (a second barrier), and a 2-simdgroup op adds P V (O 32 x D split by columns). Both layouts give a lane the
// same rows (r, r + 8, r + 16, r + 24; bench/probe, probe2), so each lane already holds its O rows' rescales. Row sums
// stay per simdgroup until the end. Same contract as attn.
inline uint rs4(int row) { return uint(row) >> 3; }  // a lane's row slot: rows r + 8 j
template <uint D, bool GATE, uint PR = 1>
kernel void attn6(device const half* qkv [[buffer(0)]], device half* O [[buffer(1)]], device const int* lo [[buffer(2)]],
                  device const int* hi [[buffer(3)]], constant Prm& p [[buffer(4)]], device const half* qsrc [[buffer(5)]],
                  device half* pdev [[buffer(6)]], device const int* slo [[buffer(7)]], device const int* shi [[buffer(8)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint FQ = 32, FK = 32, FK2 = 64;
  const uint pr = sg >> 1, sp = sg & 1;  // PR heads (pairs of simdgroups) of one kv head a threadgroup
  device half (*sP)[FQ * FK2] = (device half (*)[FQ * FK2])(pdev + (size_t(tg.y * ntg.x + tg.x) * PR + pr) * FQ * FK2);
  using PT = tensor<device half, extents<int32_t, FK2, FQ>, tensor_inline>;
  threadgroup float sX_[PR][1][2][FQ];
  threadgroup float (*sX)[2][FQ] = sX_[pr];
  threadgroup int rng_[PR][2][4];
  threadgroup int (*rng)[4] = rng_[pr];
  threadgroup float sL_[PR][2][FQ];
  threadgroup float (*sL)[FQ] = sL_[pr];
  const bool own_q = p.flag & 2;
  const uint NQ = own_q ? p.M : p.T;
  device const half* qs = own_q ? qsrc : qkv;
  const uint head = tg.y * PR + pr, hk = head / (p.Hq / p.Hkv), q0 = tg.x * FQ;
  const uint ld = p.ldx, T = p.T, s = p.s;
  const float qscale = LOG2E * rsqrt(float(D));
  using QT = tensor<device half, extents<int32_t, D, FQ>, tensor_inline>;
  using KT = tensor<device half, extents<int32_t, D, FK>, tensor_inline>;
  using VT = tensor<device half, extents<int32_t, D / 2, FK2>, tensor_inline>;
  constexpr auto dqk = matmul2d_descriptor(FQ, FK, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto dpv = matmul2d_descriptor(FQ, D / 2, FK2, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dpv, execution_simdgroup> pv;
  matmul2d<dqk, execution_simdgroup> qk;
  QT tQ((device half*)qs + size_t(q0) * ld + head * D, extents<int32_t, D, FQ>(), array<int32_t, 2>{1, int32_t(ld)});
  device const half* kb = qkv + (p.Hq + hk) * D;
  device const half* vb = qkv + (p.Hq + p.Hkv + hk) * D;
  auto cS = qk.template get_destination_cooperative_tensor<decltype(tQ), KT, float>();
  auto cO = pv.template get_destination_cooperative_tensor<PT, VT, float>();
  for (uint16_t i = 0; i < cO.get_capacity(); ++i)
    if (cO.is_valid_element(i)) cO[i] = 0;
  uint r0 = 1000;
  for (uint16_t i = 0; i < cS.get_capacity(); ++i)
    if (cS.is_valid_element(i)) r0 = min(r0, uint(cS.get_multidimensional_index(i)[1]));
  // flag 16 (packed sequences): each row's state keys [slo, shi) in place of [0, s)
  const bool per_row = p.flag & 16;
  int rlo[4], rhi[4], rsl[4], rsh[4];
  int kmn = int(T), kmx = 0, lomax = 0, himin = int(T), smn = int(T), smx = 0, slomax = 0, shimin = int(T);
  for (uint j = 0; j < 4; ++j) {
    const uint q = q0 + r0 + 8 * j;
    rlo[j] = q < NQ ? lo[q] : int(T), rhi[j] = q < NQ ? hi[q] : 0;
    rsl[j] = per_row && q < NQ ? slo[q] : 0, rsh[j] = per_row ? (q < NQ ? shi[q] : 0) : int(s);
    kmn = min(kmn, rlo[j]), kmx = max(kmx, rhi[j]), lomax = max(lomax, rlo[j]), himin = min(himin, rhi[j]);
    if (rsh[j] > rsl[j]) smn = min(smn, rsl[j]), smx = max(smx, rsh[j]);
    slomax = max(slomax, rsl[j]), shimin = min(shimin, rsh[j]);
  }
  kmn = simd_min(kmn), kmx = simd_max(kmx), smn = simd_min(smn), smx = simd_max(smx);
  if (lane == 0) rng[sp][0] = kmn, rng[sp][1] = kmx, rng[sp][2] = smn, rng[sp][3] = smx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint kmin = uint(min(rng[0][0], rng[1][0])), kmax = uint(max(rng[0][1], rng[1][1]));
  const int sa = min(rng[0][2], rng[1][2]), se = max(rng[0][3], rng[1][3]);
  // the state's keys [a1, e1) first, then the rest from b2 (a row range below the state's: the first interval from it)
  const uint e1 = se > sa ? (uint(se) + FK2 - 1) / FK2 * FK2 : 0;
  const uint a1 = se > sa ? min(uint(sa), kmin) / FK2 * FK2 : 0, b2 = max(e1, kmin / FK2 * FK2), e2 = kmax;
  const uint n1 = (e1 - a1) / FK2, n2 = e2 > b2 ? (e2 - b2 + FK2 - 1) / FK2 : 0;
  float m_[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, l_[4] = {0, 0, 0, 0};
  const bool writer = (lane & 9) == 0;
  for (uint it = 0; it < n1 + n2; ++it) {
    const uint kk = (it < n1 ? a1 + it * FK2 : b2 + (it - n1) * FK2), k0 = kk + sp * FK, par = 0;
    KT tK((device half*)kb + size_t(k0) * ld, extents<int32_t, D, FK>(), array<int32_t, 2>{1, int32_t(ld)});
    qk.run(tQ, tK, cS);
    const bool all = k0 + FK <= T && ((int(k0) >= slomax && int(k0 + FK) <= shimin) || (int(k0) >= lomax && int(k0 + FK) <= himin));
    const bool full_blk = simd_all(all);
    float x0 = -INFINITY, x1 = -INFINITY, x2 = -INFINITY, x3 = -INFINITY;  // (named, not indexed: an indexed
#define MLO(J) rlo[J]
#define MHI(J) rhi[J]
#define MAXRUN(R, J) { \
      const uint i = 4 * R; \
      float4 v = float4(cS[i], cS[i + 1], cS[i + 2], cS[i + 3]); \
      if (!full_blk) { \
        const int4 kp = int4(k0 + cS.get_multidimensional_index(i)[0]) + int4(0, 1, 2, 3); \
        const bool4 ok = kp < int(T) && ((kp >= rsl[J] && kp < rsh[J]) || (kp >= MLO(J) && kp < MHI(J))); \
        v = select(float4(-INFINITY), v, ok); \
      } \
      cS[i] = v.x, cS[i + 1] = v.y, cS[i + 2] = v.z, cS[i + 3] = v.w; \
      x##J = max(x##J, max(max(v.x, v.y), max(v.z, v.w))); }
    MAXRUN(0, 0) MAXRUN(1, 1) MAXRUN(2, 0) MAXRUN(3, 1) MAXRUN(4, 2) MAXRUN(5, 3) MAXRUN(6, 2) MAXRUN(7, 3)
#undef MAXRUN
#undef MLO
#undef MHI
    float x_[4] = {x0, x1, x2, x3};
    for (uint j = 0; j < 4; ++j) {
      x_[j] = max(x_[j], simd_shuffle_xor(x_[j], 1)), x_[j] = max(x_[j], simd_shuffle_xor(x_[j], 8));
      if (writer) sX[par][sp][r0 + 8 * j] = x_[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float b_[4], a_[4];
    bool mv = false;
    for (uint j = 0; j < 4; ++j) {
      const float x = max(x_[j], sX[par][sp ^ 1][r0 + 8 * j]);
      const bool m = x > m_[j] + float(LAZY);
      const float n = m ? x : m_[j];
      b_[j] = n == -INFINITY ? 0.0f : n;
      a_[j] = m ? exp2(m_[j] - b_[j]) : 1.0f;
      m_[j] = n, mv |= m;
    }
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const float b0 = b_[0], b1 = b_[1], b2_ = b_[2], b3 = b_[3];
#define EXPRUN(R, J, BJ) { \
      const uint i = 4 * R; \
      const auto ix = cS.get_multidimensional_index(i); \
      const half4 xh = half4(float4(cS[i], cS[i + 1], cS[i + 2], cS[i + 3]) - BJ); \
      const half4 e = exp2(xh); \
      *(device half4*)&sP[par][ix[1] * FK2 + sp * FK + ix[0]] = e; \
      s##J += float(e.x) + float(e.y) + float(e.z) + float(e.w); }
    EXPRUN(0, 0, b0) EXPRUN(1, 1, b1) EXPRUN(2, 0, b0) EXPRUN(3, 1, b1) EXPRUN(4, 2, b2_) EXPRUN(5, 3, b3) EXPRUN(6, 2, b2_) EXPRUN(7, 3, b3)
#undef EXPRUN
    float sm[4] = {s0, s1, s2, s3};
    for (uint j = 0; j < 4; ++j) l_[j] = l_[j] * a_[j] + sm[j];
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (simd_any(mv))  // both simdgroups decide alike (the same maxima)
      for (uint16_t i = 0; i < cO.get_capacity(); ++i)
        if (cO.is_valid_element(i)) {
          const uint j = rs4(cO.get_multidimensional_index(i)[1]);
          cO[i] *= (j == 0 ? a_[0] : j == 1 ? a_[1] : j == 2 ? a_[2] : a_[3]);
        }
    PT tP(sP[par], extents<int32_t, FK2, FQ>());
    VT tV((device half*)vb + size_t(kk) * ld + sp * (D / 2), extents<int32_t, D / 2, FK2>(), array<int32_t, 2>{1, int32_t(ld)});
    pv.run(tP, tV, cO);
  }
  for (uint j = 0; j < 4; ++j) {
    l_[j] += simd_shuffle_xor(l_[j], 1), l_[j] += simd_shuffle_xor(l_[j], 8);
    if (writer) sL[sp][r0 + 8 * j] = l_[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint QS = p.Hq * D, gcol = (p.Hq + 2 * p.Hkv) * D + head;
  float inv[4];
  for (uint j = 0; j < 4; ++j) {
    const uint r = r0 + 8 * j, q = q0 + r;
    inv[j] = (GATE && q < NQ ? sigmoid(float(qs[size_t(q) * ld + gcol])) : 1.0f) / (sL[0][r] + sL[1][r]);
  }
  for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
    if (!cO.is_valid_element(i)) continue;
    const auto ix = cO.get_multidimensional_index(i);  // (dim, row)
    const uint qq = q0 + ix[1];
    if (qq >= NQ) continue;
    const uint j = rs4(ix[1]);
    O[size_t(qq) * QS + head * D + (sp * (D / 2)) + ix[0]] = half(cO[i] * (j == 0 ? inv[0] : j == 1 ? inv[1] : j == 2 ? inv[2] : inv[3]));
  }
}
template [[host_name("attn6_text2")]] kernel void attn6<128, true, 2>(device const half*, device half*, device const int*, device const int*,
    constant Prm&, device const half*, device half*, device const int*, device const int*, uint2, uint2, uint, uint);
