// vision.metal: LFM3-VL's vision tower and projector, and the processor's resize (vision.h).
// Layouts: activations token-major [rows][features] (rows padded to 128, padding rows zero); weights
// nn.Linear [N][K] fp16 row-major; residual streams fp32. GEMMs and attention run on the tensor units
// (MetalPerformancePrimitives matmul2d); everything else is small memory-bound kernels.
// Attention: the score scale is folded into Q by qk_rope (flag 4; the host always sets it), exp2 runs in half
// (P is half anyway).
#define LAZY 8
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Prm {           // vision.h sets it per dispatch
  uint M, N, K;        // GEMM rows, cols, inner
  uint ldx, ldy;       // row strides (elements) of X / Y
  uint H;              // hidden of a norm
  uint T;              // tokens (attention rows / keys)
  uint Hq, Hkv;        // attention heads
  uint s;              // keys [0, s) every query sees (set attention: the state)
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
  device const half* xr = X + size_t(m0) * p.ldx;
  device const half* wr = W + size_t(n0) * K;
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
#define GEMM(sm, sn, gm, gn, kc) GEMM1(sm, sn, gm, gn, kc, 0, "") GEMM1(sm, sn, gm, gn, kc, 2, "_swiglu") \
  GEMM1(sm, sn, gm, gn, kc, 3, "_gelu") GEMM1(sm, sn, gm, gn, kc, 4, "_bias") GEMM1(sm, sn, gm, gn, kc, 6, "_gate")
GEMM(32, 64, 2, 2, 64) GEMM(32, 32, 2, 2, 64) GEMM(32, 64, 1, 4, 64) GEMM(32, 32, 1, 4, 64) GEMM(16, 64, 2, 2, 32)

// ---------------------------------------------------------------- pictures: the processor's resize and patches
// The processor's uint8 antialiased bicubic resize (torch's integer path): a pass along one axis,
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
// The patches: (u / 255 - 0.5) / 0.5 in float32 (an IEEE division, as numpy's), the picture as a temporal pair.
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
RESNORM(4, false, half, "vresidual_norm") RESNORM(4, true, half, "vembed_norm")

// ---------------------------------------------------------------- short convolutions
// The in_proj GEMM's "_gate" epilogue gives g = B x and C, each [rows][H].
// y = C * conv3x3(g) over each frame's patch grid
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
template [[host_name("vqk_rope")]] kernel void qk_rope<64>(device half*, device const half*, device const half*, constant Prm&,
    device const int2*, uint2, uint, uint, uint);

// Flash attention on the tensor units. Query t sees key k iff k < s or lo[t] <= k < hi[t]:
//   set attention (full layers): the state rows see [0, T), a question's rows the state (s) and their own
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
ATTN("attn_vision", 64, 2, 4, false, 64, true)
