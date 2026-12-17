// lfm-m5 kernels: batch-size-1 LFM3 inference on the Apple M5 (Metal 4).
// Layouts: activations token-major [M][features]; weights nn.Linear [N][K]
// row-major; symmetric int4 (llama.cpp Q4_0, w = d (q - 8)) as codes [N][K/8]
// (uint32, 8 codes, low nibble first) plus fp16 scales [N][K/32]; KV cache
// [Hkv][Lmax][D] fp16 per attention layer; residual h in fp32.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Dims {        // lfm.mm sets it per dispatch
  uint H, N, K, M;   // hidden; matmul rows, cols; tokens
  uint pos0, Lmax;   // position of token 0, KV capacity
  uint Hq, Hkv, D;   // heads
  uint window, rot;  // sliding window (0 = full), rotated frequency pairs
  float theta, eps;
  uint nsplit;       // attention key splits
  uint verify;       // the rows of a speculative verify (or the drafter's block)
  uint dyn;          // queued cycle: position from the cycle state (1: anchor, 2: previous anchor)
  uint tree;         // verify rows form a draft tree (tr: parent, depth, ancestors)
  uint tapN, tapK;   // residual_norm: also write the new residual into tap [M][tapN] at column tapK
  uint draft;        // drafter attention: the block attends to all of itself, no output gate
  uint pfN, pfT;     // prefetch: pfT extra threadgroups read pfN uint4s of the next weights (buffer 29) into the system cache
  uint xn;           // residual_norm: also write ||x|| per row (buffer 7); head_lo: read it (buffer 5)
};

// Extra threadgroups of a latency-bound kernel (index idx of pfT) read their share of the next matmul's
// weights, so that matmul finds them in the system cache. Nothing is kept (a never-true store).
#define PF_PARAM device const uint4* pf [[buffer(29)]]
inline void prefetch(device const uint4* pf, constant Dims& p, uint idx, uint t, uint nt, device void* sink) {
  const uint per = (p.pfN + p.pfT - 1) / p.pfT, b = idx * per, e = min(b + per, p.pfN);
  uint4 acc = 0;
  for (uint i = b + t; i < e; i += nt) acc ^= pf[i];
  if (acc.x == 0x9E3779B9u && acc.y == 0x7F4A7C15u) ((device uint*)sink)[0] = acc.z;
}

// The cycle state of queued speculative cycles (lfm.mm has the same names); see spec_accept.
enum : int {
  ST_ANCHOR = 0, ST_PREV = 1, ST_KEPT = 2, ST_MOVED = 4, ST_DONE = 6, ST_STOP = 7, ST_CYCLES = 8, ST_ACCEPTED = 9,
  ST_OFFCHAIN = 10, ST_LIMIT = 11, ST_EOS = 12, ST_PATH = 16, ST_HIST = 40,
  ST_TEMP = 56, ST_TOPK = 57, ST_SEED = 58,  // sampling: temperature (float bits; 0: greedy), top-k (<= SMP_K), seed
  ST_TOPP = 59, ST_MINP = 60,                // top-p, min-p (float bits)
  ST_PEN = 61, ST_PEN_N = 62,                // repetition penalty (float bits; 0: none) over the last ST_PEN_N tokens (<= 256)
};
constant constexpr uint VMAX = 32;  // largest verify; tree rows tr: parent [0, VMAX), depth [VMAX, 2 VMAX), ancestor mask [2 VMAX, 3 VMAX)
enum : uint { TR_DEPTH = VMAX, TR_ANC = 2 * VMAX };
#define ST_PARAM device const int* st [[buffer(30)]]
#define ST_PARAM_T device const int*
inline uint pos0_of(constant Dims& p, device const int* st) {
  return p.dyn == 1 ? uint(st[ST_ANCHOR]) + p.pos0 : p.dyn == 2 ? uint(st[ST_PREV]) + p.pos0 : p.pos0;  // (dyn: pos0 is an offset)
}

constant constexpr uint KW = 7;    // short-conv width
constant constexpr uint QGS = 4 * VMAX;  // verify Q rows per kv head (4 heads x up to VMAX tokens), see attn_verify_sg
constant constexpr uint G = 32;    // int4 group (Q4_0)
constant constexpr uint AD = 128;  // head dim
constant constexpr float LOG2E = 1.4426950408889634f;

inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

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

// ---------------------------------------------------------------- embedding, norms

// h[H] = E[tokens[pos0]] (fp16 embedding row, to the fp32 residual)
kernel void embed(device const int* tokens [[buffer(0)]], device const half* E [[buffer(1)]], device float* h [[buffer(2)]],
                  constant Dims& p [[buffer(3)]], ST_PARAM, uint2 g [[thread_position_in_grid]]) {
  if (g.x < p.H) h[g.y * p.H + g.x] = E[size_t(tokens[pos0_of(p, st) + g.y]) * p.H + g.x];
}

// h[rows[i]] = feat[i]: given embeddings (a VL model's image / video features) over the token embeddings of a prefill
// rows: prompt positions (absolute); a forward over [pos0, pos0 + M) takes those in it (a chunk, after a cached prefix)
kernel void embed_rows(device const int* rows [[buffer(0)]], device const half* feat [[buffer(1)]], device float* h [[buffer(2)]],
                       constant Dims& p [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  const int r = rows[g.y] - int(p.pos0);
  if (g.x < p.H && r >= 0 && r < int(p.M)) h[size_t(r) * p.H + g.x] = float(feat[size_t(g.y) * p.H + g.x]);
}

// x = rmsnorm(h) * w. One threadgroup, 256 threads x 8 values.
template <typename T>
kernel void rmsnorm(device const T* h [[buffer(0)]], device const half* w [[buffer(1)]], device half* x [[buffer(2)]],
                    constant Dims& p [[buffer(3)]], uint m [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[32];
  h += m * p.H, x += m * p.H;
  float v[8], ss = 0;
  for (uint j = 0; j < 8; ++j) v[j] = h[t + 256 * j], ss += v[j] * v[j];
  const float inv = rsqrt(tg_sum(ss, red, sg, lane, 8) / p.H + p.eps);
  for (uint j = 0; j < 8; ++j) x[t + 256 * j] = half(v[j] * inv * float(w[t + 256 * j]));
}
template [[host_name("rmsnorm")]] kernel void rmsnorm<float>(device const float*, device const half*, device half*, constant Dims&, uint, uint, uint, uint);
template [[host_name("rmsnorm_h")]] kernel void rmsnorm<half>(device const half*, device const half*, device half*, constant Dims&, uint, uint, uint, uint);

// Sandwich residual: h += rmsnorm(o) * w_post; x = rmsnorm(h) * w_next.
// One threadgroup per row, RN threads x (H / RN) values. POST = false (add_norm, the drafter's
// pre-norm layers): h += o. Dims.tapN: the new residual also goes to tap [M][tapN] at column tapK.
template <uint RN, bool POST = true>
kernel void residual_norm(device const half* o [[buffer(0)]], device float* h [[buffer(1)]], device const half* w_post [[buffer(2)]],
                          device const half* w_next [[buffer(3)]], device half* x [[buffer(4)]], constant Dims& p [[buffer(5)]],
                          device half* tap [[buffer(6)]], device float* xnorm [[buffer(7)]], PF_PARAM,
                          uint m [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint NV = 2048 / RN;
  if (m >= p.M) { prefetch(pf, p, m - p.M, t, RN, x); return; }
  threadgroup float red[32];
  o += m * p.H, h += m * p.H, x += m * p.H;
  float ov[NV], hv[NV], ss = 0;
  for (uint j = 0; j < NV; ++j) ov[j] = o[t + RN * j], ss += ov[j] * ov[j];
  const float inv_o = POST ? rsqrt(tg_sum(ss, red, sg, lane, RN / 32) / p.H + p.eps) : 1.0f;
  float sh = 0;
  for (uint j = 0; j < NV; ++j) {
    const uint i = t + RN * j;
    hv[j] = h[i] + ov[j] * inv_o * (POST ? float(w_post[i]) : 1.0f);
    h[i] = hv[j];
    sh += hv[j] * hv[j];
    if (p.tapN) tap[size_t(m) * p.tapN + p.tapK + i] = half(hv[j]);
  }
  const float inv_h = rsqrt(tg_sum(sh, red, sg, lane, RN / 32) / p.H + p.eps);
  float sx = 0;
  for (uint j = 0; j < NV; ++j) {
    const half xv = half(hv[j] * inv_h * float(w_next[t + RN * j]));
    x[t + RN * j] = xv;
    sx += float(xv) * float(xv);
  }
  if (p.xn) {  // ||x||, for the head's bounds
    sx = tg_sum(sx, red, sg, lane, RN / 32);
    if (t == 0) xnorm[m] = sqrt(sx);
  }
}
#define RESNORM(rn) template [[host_name("residual_norm_" #rn)]] kernel void residual_norm<rn>(device const half*, device float*, \
    device const half*, device const half*, device half*, constant Dims&, device half*, device float*, device const uint4*, uint, uint, \
    uint, uint);
RESNORM(256) RESNORM(1024)
template [[host_name("add_norm")]] kernel void residual_norm<256, false>(device const half*, device float*, device const half*,
    device const half*, device half*, constant Dims&, device half*, device float*, device const uint4*, uint, uint, uint, uint);

// ---------------------------------------------------------------- int4 weights, repacked
// At load, every int4 matrix is repacked (repack_q4) into the engine's own buffer: per row and
// group of 32, four words; word w holds the codes of k = 4w .. 4w + 3 (low nibbles first), then
// 4w + 16 .. 4w + 19 - the 8 weights a lane holds of a matmul2d right-input cooperative tensor
// (see qgemm_r). The scales stay as they are in the model file.
kernel void repack_q4(device const uint4* src [[buffer(0)]], device uint4* dst [[buffer(1)]], constant uint& n [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  const uint4 v = src[i];  // codes k = 8w .. 8w + 7 in word w, low nibble first
  uint4 r;
  for (uint w = 0; w < 4; ++w) {
    const uint lo = (v[w / 2] >> (16 * (w % 2))) & 0xFFFFu, hi = (v[2 + w / 2] >> (16 * (w % 2))) & 0xFFFFu;
    r[w] = lo | hi << 16;
  }
  dst[i] = r;
}

// Tile-major copy for the tensor-unit GEMMs (qgemm_vk): per tile of 32 rows and group of 32
// K, the 32 lanes' operand words in lane order (512 bytes: lane l's uint4 holds word kw(l) of rows
// noff(l) + 8 j, j = 0 .. 3, as the right-input cooperative tensor wants them) and the 32 rows' scales
// (64 bytes). One 16-byte load per lane per group, scales by simd_shuffle. src: the repacked codes
// (repack_q4), rows past N read as 0. Grid: tiles x groups threadgroups of 32.
kernel void repack_tile(device const uint* src [[buffer(0)]], device const half* S [[buffer(1)]], device uint4* dst [[buffer(2)]],
                        device half* dS [[buffer(3)]], constant uint2& nk [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint l [[thread_index_in_simdgroup]]) {
  constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto bT = op.template get_right_input_cooperative_tensor<half, half, float>();
  const auto i0 = bT.get_multidimensional_index(uint16_t(0));
  const uint kw = uint(i0[0]) / 4, noff = uint(i0[1]), N = nk.x, ng = nk.y, tile = tg.x, g = tg.y;
  uint4 w;
  for (uint j = 0; j < 4; ++j) {
    const uint row = tile * 32 + noff + 8 * j;
    w[j] = row < N ? src[(size_t(row) * ng + g) * 4 + kw] : 0u;
  }
  dst[(size_t(tile) * ng + g) * 32 + l] = w;
  const uint row = tile * 32 + l;
  dS[(size_t(tile) * ng + g) * 32 + l] = row < N ? S[size_t(row) * ng + g] : half(0);
}

// ---------------------------------------------------------------- matrix-vector (decode)
// y[n] = W[n] . x. A simdgroup owns R rows; lane l takes the groups l, l + 32, ...
// of every row: one 16-byte load is a whole group (32 codes), plus its scale.
// Decoding: OR-ing a nibble pair into fp16 1024.0 gives 1024 + q (or 1024 + 16 q
// for the odd codes, whose x is pre-scaled by 1/16), so a group's dot is
//   d * (sum h x' - c),  c = 1024 sum x' + 8 sum x   (x' = x, or x / 16 for odd codes),
// where c depends only on x: computed once per group and shared by the R rows.
// EPI 0: half out; 1: SwiGLU (rows 2i = w1, 2i + 1 = w3; out[i] = silu(y[2i]) y[2i + 1]); 2: float out.
inline float2 nib(uint v, uint mask) { return float2(as_type<half2>((v & mask) | 0x64006400u)); }

template <int EPI, uint QV_R, uint QV_S>  // rows per simdgroup, simdgroups per threadgroup
kernel void qgemv(device const uint4* W [[buffer(0)]], device const half* S [[buffer(1)]], device const half* x [[buffer(2)]],
                  device void* y [[buffer(3)]], constant Dims& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = (tg * QV_S + sg) * QV_R;
  if (r0 >= p.N) return;
  const uint ng = p.K / G;  // groups per row
  float acc[QV_R] = {};
  for (uint g = lane; g < ng; g += 32) {
    // x of this group, in the decode order of a word: (k, k + 16) for k = 4w, 4w + 1, 4w + 2, 4w + 3
    device const half4* xp = (device const half4*)(x + g * G);
    float2 xe[4][2], xo[4][2];  // [word][pair]: nibbles (0, 4), (2, 6); nibbles (1, 5), (3, 7) / 16
    float sx = 0, sxp = 0;
    for (uint w = 0; w < 4; ++w) {  // word w (repack_q4): codes 4w .. 4w + 3, then 4w + 16 .. 4w + 19
      const float4 a = float4(xp[w]), b = float4(xp[w + 4]);
      xe[w][0] = float2(a.x, b.x), xe[w][1] = float2(a.z, b.z);
      xo[w][0] = float2(a.y, b.y) * (1.0f / 16), xo[w][1] = float2(a.w, b.w) * (1.0f / 16);
      sx += a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
      sxp += a.x + a.z + b.x + b.z + (a.y + a.w + b.y + b.w) * (1.0f / 16);
    }
    const float c = 1024.0f * sxp + 8.0f * sx;
    for (uint r = 0; r < QV_R; ++r) {
      const size_t row = r0 + r;
      const uint4 v = W[row * ng + g];
      const float d = S[row * ng + g];
      float s = 0;
      for (uint w = 0; w < 4; ++w) {
        const uint u = v[w], u8 = u >> 8;
        s += dot(nib(u, 0x000F000Fu), xe[w][0]) + dot(nib(u, 0x00F000F0u), xo[w][0]) +
             dot(nib(u8, 0x000F000Fu), xe[w][1]) + dot(nib(u8, 0x00F000F0u), xo[w][1]);
      }
      acc[r] = fma(d, s - c, acc[r]);
    }
  }
  for (uint r = 0; r < QV_R; ++r) acc[r] = simd_sum(acc[r]);
  if (lane != 0) return;
  if (EPI == 0)
    for (uint r = 0; r < QV_R; ++r) ((device half*)y)[r0 + r] = half(acc[r]);
  else if (EPI == 1)
    for (uint r = 0; r < QV_R; r += 2) ((device half*)y)[(r0 + r) / 2] = half(acc[r] * sigmoid(acc[r]) * acc[r + 1]);
  else
    for (uint r = 0; r < QV_R; ++r) ((device float*)y)[r0 + r] = acc[r];
}
#define QGEMV1(name, epi, r, s) template [[host_name(name)]] kernel void qgemv<epi, r, s>(device const uint4*, device const half*, \
    device const half*, device void*, constant Dims&, uint, uint, uint);
#define QGEMV(r, s) QGEMV1("qgemv_" #r "_" #s, 0, r, s) QGEMV1("qgemv_swiglu_" #r "_" #s, 1, r, s) QGEMV1("qgemv_f32_" #r "_" #s, 2, r, s)
QGEMV(2, 4)

// Split-K version for few rows with long K (w2: 2048 x 7680): the S simdgroups of a threadgroup
// share its R rows and take every S-th group of 32 lanes; partial sums meet in threadgroup memory.
template <int EPI, uint R, uint S>
kernel void qgemv_k(device const uint4* W [[buffer(0)]], device const half* S_ [[buffer(1)]], device const half* x [[buffer(2)]],
                    device void* y [[buffer(3)]], constant Dims& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[S][R];
  const uint r0 = tg * R, ng = p.K / G;
  float acc[R] = {};
  for (uint g = sg * 32 + lane; g < ng; g += 32 * S) {
    device const half4* xp = (device const half4*)(x + g * G);
    float2 xe[4][2], xo[4][2];
    float sx = 0, sxp = 0;
    for (uint w = 0; w < 4; ++w) {  // word w (repack_q4): codes 4w .. 4w + 3, then 4w + 16 .. 4w + 19
      const float4 a = float4(xp[w]), b = float4(xp[w + 4]);
      xe[w][0] = float2(a.x, b.x), xe[w][1] = float2(a.z, b.z);
      xo[w][0] = float2(a.y, b.y) * (1.0f / 16), xo[w][1] = float2(a.w, b.w) * (1.0f / 16);
      sx += a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
      sxp += a.x + a.z + b.x + b.z + (a.y + a.w + b.y + b.w) * (1.0f / 16);
    }
    const float c = 1024.0f * sxp + 8.0f * sx;
    for (uint r = 0; r < R; ++r) {
      const size_t row = r0 + r;
      const uint4 v = W[row * ng + g];
      const float d = S_[row * ng + g];
      float s = 0;
      for (uint w = 0; w < 4; ++w) {
        const uint u = v[w], u8 = u >> 8;
        s += dot(nib(u, 0x000F000Fu), xe[w][0]) + dot(nib(u, 0x00F000F0u), xo[w][0]) +
             dot(nib(u8, 0x000F000Fu), xe[w][1]) + dot(nib(u8, 0x00F000F0u), xo[w][1]);
      }
      acc[r] = fma(d, s - c, acc[r]);
    }
  }
  for (uint r = 0; r < R; ++r) {
    acc[r] = simd_sum(acc[r]);
    if (lane == 0) part[sg][r] = acc[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0 || lane >= R) return;
  float v = 0;
  for (uint j = 0; j < S; ++j) v += part[j][lane];
  if (EPI == 0) ((device half*)y)[r0 + lane] = half(v);
  else if (EPI == 2) ((device float*)y)[r0 + lane] = v;
  else {  // SwiGLU: lane pairs (2i, 2i + 1)
    const float u = simd_shuffle_down(v, 1);
    if (lane % 2 == 0) ((device half*)y)[(r0 + lane) / 2] = half(v * sigmoid(v) * u);
  }
}
#define QGEMVK1(name, epi, r, s) template [[host_name(name)]] kernel void qgemv_k<epi, r, s>(device const uint4*, device const half*, \
    device const half*, device void*, constant Dims&, uint, uint, uint);
#define QGEMVK(r, s) QGEMVK1("qgemv_k_" #r "_" #s, 0, r, s) QGEMVK1("qgemv_k_swiglu_" #r "_" #s, 1, r, s)
QGEMVK(2, 8)

// fp16 weights, float out (the full lm_head): 4 rows per simdgroup, 8 weights per lane per 256 columns.
kernel void gemv_f32(device const half* W [[buffer(0)]], device const half* x [[buffer(1)]], device float* y [[buffer(2)]],
                     constant Dims& p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = (tg * 2 + sg) * 4;
  if (r0 >= p.N) return;
  float acc[4] = {};
  for (uint k = lane * 8; k < p.K; k += 256) {
    const float4 x0 = float4(*(device const half4*)(x + k)), x1 = float4(*(device const half4*)(x + k + 4));
    for (uint r = 0; r < 4; ++r) {
      device const half4* w = (device const half4*)(W + size_t(r0 + r) * p.K + k);
      acc[r] += dot(float4(w[0]), x0) + dot(float4(w[1]), x1);
    }
  }
  for (uint r = 0; r < 4; ++r) acc[r] = simd_sum(acc[r]);
  if (lane == 0)
    for (uint r = 0; r < 4; ++r) y[r0 + r] = acc[r];
}

// ---------------------------------------------------------------- short convolution (decode)
// bcx = in_proj output [3H] = [B | C | x]; the state holds the last 6 gated inputs [6][H].
// y[c] = C[c] * sum_j w[c][j] * win[j], win = (state, B x); the state shifts by one.
kernel void short_conv(device const half* bcx [[buffer(0)]], device const half* w [[buffer(1)]], device half* state [[buffer(2)]],
                       device half* y [[buffer(3)]], constant Dims& p [[buffer(4)]], uint c [[thread_position_in_grid]]) {
  const uint H = p.H;
  if (c >= H) return;
  float win[KW];
  for (uint j = 0; j < KW - 1; ++j) win[j] = state[j * H + c];
  win[KW - 1] = float(bcx[c]) * float(bcx[2 * H + c]);
  float acc = 0;
  for (uint j = 0; j < KW; ++j) acc = fma(float(w[c * KW + j]), win[j], acc);
  y[c] = half(float(bcx[H + c]) * acc);
  for (uint j = 0; j < KW - 1; ++j) state[j * H + c] = half(win[j + 1]);
}

// Verify (M <= VMAX rows): the gated inputs go to gated [VMAX][H] and the state is left for
// conv_commit, which keeps only the accepted rows. Tree: row t's window runs along its ancestors.
kernel void short_conv_verify(device const half* bcx [[buffer(0)]], device const half* w [[buffer(1)]], device const half* state [[buffer(2)]],
                              device half* y [[buffer(3)]], constant Dims& p [[buffer(4)]], device half* gated [[buffer(5)]],
                              device const int* tr [[buffer(6)]], PF_PARAM, uint2 g [[thread_position_in_grid]],
                              uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]], uint lt [[thread_index_in_threadgroup]],
                              uint2 tpg [[threads_per_threadgroup]]) {
  if (tg.y >= p.M) { prefetch(pf, p, (tg.y - p.M) * ntg.x + tg.x, lt, tpg.x, y); return; }
  // one thread per (channel c, row t): the window is row t, its parent, ... up to row 0 (depth 0),
  // then the state's newest inputs; the gated inputs are recomputed from bcx (B x).
  const uint H = p.H, c = g.x, t = g.y;
  if (c >= H || t >= p.M) return;
  auto gin = [&](uint r) { return float(bcx[size_t(r) * 3 * H + c]) * float(bcx[size_t(r) * 3 * H + 2 * H + c]); };
  gated[t * H + c] = half(gin(t));
  const uint dt = p.tree ? uint(tr[TR_DEPTH + t]) : t;
  float win[KW];  // oldest first, summed in that order as short_conv does (the same rounding as a decode step)
  int node = int(t);
  for (uint i = 0; i < KW; ++i) {  // i steps back from row t
    if (node >= 0) {
      win[KW - 1 - i] = gin(uint(node));
      node = p.tree ? tr[node] : node - 1;
    } else
      win[KW - 1 - i] = state[(KW - 2 - (i - dt - 1)) * H + c];
  }
  float acc = 0;
  for (uint j = 0; j < KW; ++j) acc = fma(float(w[c * KW + j]), win[j], acc);
  y[size_t(t) * H + c] = half(float(bcx[size_t(t) * 3 * H + H + c]) * acc);
}

// After a verify: state = the last 6 of (state, gated inputs kept), for every conv layer (grid y).
// n = Dims.M, or st[ST_KEPT] when queued; a tree path's rows come from st[ST_PATH + i].
kernel void conv_commit(device half* state [[buffer(0)]], device const half* gated [[buffer(1)]], constant Dims& p [[buffer(2)]],
                        ST_PARAM, uint2 g [[thread_position_in_grid]]) {
  const uint H = p.H, c = g.x, n = p.dyn ? uint(st[ST_KEPT]) : p.M;
  if (c >= H || n == 0) return;
  device half* sv = state + size_t(g.y) * (KW - 1) * H;
  device const half* gt = gated + size_t(g.y) * VMAX * H;
  half v[KW - 1];
  for (uint j = 0; j < KW - 1; ++j) {
    const uint i = j + n;  // index into (state[0 .. 6), gated[0 .. n))
    v[j] = i < KW - 1 ? sv[i * H + c] : gt[(p.tree ? uint(st[ST_PATH + i - (KW - 1)]) : i - (KW - 1)) * H + c];
  }
  for (uint j = 0; j < KW - 1; ++j) sv[j * H + c] = v[j];
}

// Prefill: one thread per (channel, block of 16 tokens); the window before the block is rebuilt
// from bcx (or the state, before token 0). The state is left for conv_state.
constant constexpr uint CB = 16;
kernel void short_conv_prefill(device const half* bcx [[buffer(0)]], device const half* w [[buffer(1)]], device const half* state [[buffer(2)]],
                               device half* y [[buffer(3)]], constant Dims& p [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  const uint H = p.H, c = g.x, t0 = g.y * CB;
  if (c >= H || t0 >= p.M) return;
  float win[KW], wc[KW];
  for (uint j = 0; j < KW; ++j) wc[j] = w[c * KW + j];
  for (uint j = 0; j < KW - 1; ++j) {
    const int t = int(t0) - int(KW - 1) + int(j);
    win[j] = t >= 0 ? float(bcx[size_t(t) * 3 * H + c]) * float(bcx[size_t(t) * 3 * H + 2 * H + c]) : float(state[(KW - 1 + t) * H + c]);
  }
  for (uint t = t0; t < min(t0 + CB, p.M); ++t) {
    device const half* row = bcx + size_t(t) * 3 * H;
    win[KW - 1] = float(row[c]) * float(row[2 * H + c]);
    float acc = 0;
    for (uint j = 0; j < KW; ++j) acc = fma(wc[j], win[j], acc);
    y[size_t(t) * H + c] = half(float(row[H + c]) * acc);
    for (uint j = 0; j < KW - 1; ++j) win[j] = win[j + 1];
  }
}

// After a prefill of M tokens: state[j] = gated input of token M - 6 + j (from the old state if M < 6).
kernel void conv_state(device const half* bcx [[buffer(0)]], device half* state [[buffer(1)]], constant Dims& p [[buffer(2)]],
                       uint c [[thread_position_in_grid]]) {
  if (c >= p.H) return;
  float sv[KW - 1];
  for (uint j = 0; j < KW - 1; ++j) {
    const int t = int(p.M) - int(KW - 1) + int(j);
    sv[j] = t >= 0 ? float(bcx[size_t(t) * 3 * p.H + c]) * float(bcx[size_t(t) * 3 * p.H + 2 * p.H + c]) : float(state[(j + p.M) * p.H + c]);
  }
  for (uint j = 0; j < KW - 1; ++j) state[j * p.H + c] = half(sv[j]);
}

// ---------------------------------------------------------------- attention (decode)
// qkvg [Hq D | Hkv D | Hkv D | Hq] (q | k | v | gate). One threadgroup of D threads per
// head (Hq + 2 Hkv): q and k get RMSNorm over D and RoPE (rotate-half; the first rot
// frequency pairs rotate); q goes to Q, k and v into the cache at pos0.
kernel void qk_rope(device const half* qkvg [[buffer(0)]], device const half* qn [[buffer(1)]], device const half* kn [[buffer(2)]],
                    device half* Q [[buffer(3)]], device half* Kc [[buffer(4)]], device half* Vc [[buffer(5)]],
                    constant Dims& p [[buffer(6)]], device const int* tr [[buffer(7)]], ST_PARAM, PF_PARAM,
                    uint2 g [[threadgroup_position_in_grid]], uint2 ng [[threadgroups_per_grid]], uint d [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (g.y >= p.M) { prefetch(pf, p, (g.y - p.M) * ng.x + g.x, d, AD, Q); return; }
  threadgroup float red[32], buf[AD];
  // a tree verify's row m sits at position pos0 + depth (RoPE) but its K / V go to slot pos0 + m
  const uint D = AD, head = g.x, m = g.y, pos0 = pos0_of(p, st), slot = pos0 + m, pos = p.tree ? pos0 + uint(tr[TR_DEPTH + m]) : slot;
  qkvg += m * (p.Hq * D + 2 * p.Hkv * D + p.Hq);
  if (head >= p.Hq + p.Hkv) {  // v
    const uint hv = head - p.Hq - p.Hkv;
    Vc[(size_t(hv) * p.Lmax + slot) * D + d] = qkvg[(p.Hq + p.Hkv + hv) * D + d];
    return;
  }
  const bool is_q = head < p.Hq;
  const float v = qkvg[head * D + d];  // k heads follow the q heads
  const float inv = rsqrt(tg_sum(v * v, red, sg, lane, D / 32) / D + p.eps);
  const float xv = v * inv * float(is_q ? qn[d] : kn[d]);
  buf[d] = xv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint i = d % (D / 2);
  float out = xv;
  if (i < p.rot) {
    const float ang = float(pos) * pow(p.theta, -2.0f * float(i) / float(D));
    const float c = cos(ang), s = sin(ang);
    out = d < D / 2 ? xv * c - buf[d + D / 2] * s : xv * c + buf[d - D / 2] * s;
  }
  // Q: [M][Hq][D], or for a verify grouped by kv head: [Hkv][QGS rows: 4 t + j][D] (attn_verify_sg's rows)
  const uint G4 = p.Hq / p.Hkv;
  if (is_q) Q[(p.verify ? size_t(head / G4) * QGS + m * G4 + head % G4 : size_t(m) * p.Hq + head) * D + d] = half(out);
  else Kc[(size_t(head - p.Hq) * p.Lmax + slot) * D + d] = half(out);
}

// One query token. Threadgroup = (split, kv head): 8 simdgroups walk the split's keys;
// lanes hold 4 dims of each of the 4 query heads of the kv head (one coalesced
// 256-byte row read per key), online softmax per head in log2 units. The simdgroups
// merge in threadgroup memory; then the split's (m, l, O) go to the partials, or with
// one split the gated output goes straight to O.
constant constexpr uint AT_S = 8, AT_G = 4, AT_KB = 8;

kernel void attn_dec(device const half* Q [[buffer(0)]], device const half* Kc [[buffer(1)]], device const half* Vc [[buffer(2)]],
                     device float* Op [[buffer(3)]], device float2* ML [[buffer(4)]], device const half* qkvg [[buffer(5)]],
                     device half* O [[buffer(6)]], constant Dims& p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint tid [[thread_index_in_threadgroup]]) {
  const uint split = tg.x, hk = tg.y, row = tg.z, Lk = p.pos0 + row + 1;  // rows > 0 (prefill): one split
  Q += row * p.Hq * AD, O += row * p.Hq * AD, qkvg += row * (p.Hq * AD + 2 * p.Hkv * AD + p.Hq);
  const float qscale = LOG2E * rsqrt(float(AD));
  float4 q[AT_G], o[AT_G];
  float m[AT_G], l[AT_G];
  for (uint j = 0; j < AT_G; ++j) {
    q[j] = float4(*(device const half4*)(Q + (hk * AT_G + j) * AD + lane * 4)) * qscale;
    o[j] = 0, m[j] = -INFINITY, l[j] = 0;
  }
  const uint k_min = p.window && Lk > p.window ? Lk - p.window : 0;
  const uint per = (Lk - k_min + p.nsplit - 1) / p.nsplit;
  const uint kb0 = min(k_min + split * per, Lk), kb1 = min(kb0 + per, Lk);
  const uint per_sg = (kb1 - kb0 + AT_S - 1) / AT_S;
  const uint s0 = min(kb0 + sg * per_sg, kb1), s1 = min(s0 + per_sg, kb1);
  device const half* kp = Kc + size_t(hk) * p.Lmax * AD + lane * 4;
  device const half* vp = Vc + size_t(hk) * p.Lmax * AD + lane * 4;
  for (uint kb = s0; kb < s1; kb += AT_KB) {
    float s[AT_KB][AT_G];
    for (uint i = 0; i < AT_KB; ++i) {
      const float4 kv = float4(*(device const half4*)(kp + size_t(kb + i) * AD));  // past s1: cache padding, masked
      for (uint j = 0; j < AT_G; ++j) s[i][j] = dot(q[j], kv);
    }
    for (uint i = 0; i < AT_KB; ++i)
      for (uint j = 0; j < AT_G; ++j) s[i][j] = kb + i < s1 ? simd_sum(s[i][j]) : -INFINITY;
    for (uint j = 0; j < AT_G; ++j) {
      float mx = m[j];
      for (uint i = 0; i < AT_KB; ++i) mx = max(mx, s[i][j]);
      const float alpha = exp2(m[j] - mx);
      m[j] = mx, l[j] *= alpha, o[j] *= alpha;
      for (uint i = 0; i < AT_KB; ++i) s[i][j] = exp2(s[i][j] - mx), l[j] += s[i][j];
    }
    for (uint i = 0; i < AT_KB; ++i) {
      const float4 vv = float4(*(device const half4*)(vp + size_t(kb + i) * AD));
      for (uint j = 0; j < AT_G; ++j) o[j] += s[i][j] * vv;
    }
  }
  threadgroup float tm[AT_S][AT_G], tl[AT_S][AT_G];
  threadgroup float4 to[AT_S][AT_G][AD / 4];
  if (lane == 0)
    for (uint j = 0; j < AT_G; ++j) tm[sg][j] = m[j], tl[sg][j] = l[j];
  for (uint j = 0; j < AT_G; ++j) to[sg][j][lane] = o[j];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < AT_G * AD; idx += AT_S * 32) {
    const uint j = idx / AD, d = idx % AD;
    float mm = -INFINITY;
    for (uint g = 0; g < AT_S; ++g) mm = max(mm, tm[g][j]);
    const float base = mm == -INFINITY ? 0.0f : mm;
    float den = 0, num = 0;
    for (uint g = 0; g < AT_S; ++g) {
      const float wg = exp2(tm[g][j] - base);
      den += wg * tl[g][j];
      num += wg * to[g][j][d / 4][d % 4];
    }
    const uint head = hk * AT_G + j;
    if (p.nsplit == 1) {
      O[head * AD + d] = half(num / den * sigmoid(float(qkvg[(p.Hq + 2 * p.Hkv) * AD + head])));
    } else {
      Op[(size_t(split) * p.Hq + head) * AD + d] = num;
      if (d == 0) ML[split * p.Hq + head] = float2(mm, den);
    }
  }
}

// O[head][d] = gate * sum_s 2^(m_s - m) Op_s / sum_s 2^(m_s - m) l_s. Threadgroup per head, D threads.
kernel void attn_merge(device const float* Op [[buffer(0)]], device const float2* ML [[buffer(1)]], device const half* qkvg [[buffer(2)]],
                       device half* O [[buffer(3)]], constant Dims& p [[buffer(4)]], uint head [[threadgroup_position_in_grid]],
                       uint d [[thread_index_in_threadgroup]]) {
  float mx = -INFINITY;
  for (uint s = 0; s < p.nsplit; ++s) mx = max(mx, ML[s * p.Hq + head].x);
  float den = 0, num = 0;
  for (uint s = 0; s < p.nsplit; ++s) {
    const float2 ml = ML[s * p.Hq + head];
    const float w = ml.x == -INFINITY ? 0.0f : exp2(ml.x - mx);
    den += w * ml.y;
    num += w * Op[(size_t(s) * p.Hq + head) * AD + d];
  }
  O[head * AD + d] = half(num / den * sigmoid(float(qkvg[(p.Hq + 2 * p.Hkv) * AD + head])));
}

// ---------------------------------------------------------------- greedy argmax
inline void best_of(thread float& best, thread int& idx, float ob, int oi) {
  if (ob > best || (ob == best && oi < idx)) best = ob, idx = oi;
}
inline void tg_argmax(thread float& best, thread int& idx, threadgroup float* bv, threadgroup int* bi, uint sg, uint lane, uint nsg) {
  for (uint o = 16; o > 0; o /= 2) best_of(best, idx, simd_shuffle_down(best, o), simd_shuffle_down(idx, o));
  if (lane == 0) bv[sg] = best, bi[sg] = idx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  best = bv[0], idx = bi[0];
  for (uint i = 1; i < nsg; ++i) best_of(best, idx, bv[i], bi[i]);
}

// Each 1024-logit chunk's best (value, index).
kernel void argmax_part(device const float* logits [[buffer(0)]], device float2* part [[buffer(1)]], constant Dims& p [[buffer(2)]],
                        uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bv[32];
  threadgroup int bi[32];
  const uint i = g * 1024 + t;
  float best = i < p.N ? logits[i] : -INFINITY;
  int idx = int(i);
  tg_argmax(best, idx, bv, bi, sg, lane, 32);
  if (t == 0) part[g] = float2(best, as_type<float>(idx));
}

// The best of p.K chunks of row r: -> tokens[pos0 + 1] (one row), or vout[r] (Dims.verify).
kernel void argmax_final(device const float2* part [[buffer(0)]], device int* out [[buffer(1)]], constant Dims& p [[buffer(2)]],
                         uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bv[32];
  threadgroup int bi[32];
  float best = -INFINITY;
  int idx = 0;
  part += r * p.K;
  for (uint i = t; i < p.K; i += 1024) best_of(best, idx, part[i].x, as_type<int>(part[i].y));
  tg_argmax(best, idx, bv, bi, sg, lane, 32);
  if (t == 0) out[p.verify ? r : p.pos0 + 1] = idx;
}

// ---------------------------------------------------------------- exact greedy head from an int4 screen
// The fp16 tied head (128k x 2048) is 524 MB; its int4 copy "head" is 147 MB. Row r's exact
// logit is within E[r] ||x|| of its int4 logit lq[r] (E = head.err, from lfm.py). So:
//   head_lo     per 256 rows: the best lower bound lq - E ||x|| and the best int4 row (a verify: the head
//               GEMM's epilogue, per 32 rows)
//   head_bound  L = max(best lower bound, fp16 logit of the best int4 row): an attained
//               logit, so the exact argmax is at least L
//   head_rescore every row with lq + E ||x|| >= L, in fp16; each chunk's best to part
// then argmax_final. The result is the argmax of the fp16 logits.
constant constexpr uint HC = 256;  // rows per head chunk

inline float x_norm(device const half* x, uint K, threadgroup float* red, uint t, uint sg, uint lane, uint nt) {
  float s = 0;
  for (uint k = t; k < K; k += nt) s += float(x[k]) * float(x[k]);
  return sqrt(tg_sum(s, red, sg, lane, nt / 32));
}

// lo[chunk] = (best lower bound, best int4 logit, its row, ||x||)
// lo32 (sampling's seed, head_seed_k): the same for every 32 rows.
kernel void head_lo(device const float* lq [[buffer(0)]], device const half* E [[buffer(1)]], device const half* x [[buffer(2)]],
                    device float4* lo [[buffer(3)]], constant Dims& p [[buffer(4)]], device const float* xnorm [[buffer(5)]],
                    device float4* lo32 [[buffer(6)]],
                    uint2 gr [[threadgroup_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[32], lb[32], bv[32];
  threadgroup int bi[32];
  const uint g = gr.x, nch = (p.N + HC - 1) / HC;  // row gr.y
  lq += gr.y * p.N, x += gr.y * p.K, lo += gr.y * nch;
  const float r = p.xn ? xnorm[gr.y] : x_norm(x, p.K, red, t, sg, lane, HC);
  const uint i = g * HC + t;
  const float l = i < p.N ? lq[i] : -INFINITY;
  const float b = simd_max(i < p.N ? l - float(E[i]) * r : -INFINITY);
  if (lane == 0) lb[sg] = b;
  float best = l;
  int idx = int(i);
  {
    float sb = l;
    int si = int(i);
    for (uint o = 16; o > 0; o /= 2) best_of(sb, si, simd_shuffle_down(sb, o), simd_shuffle_down(si, o));
    const uint n32 = (p.N + 31) / 32, c32 = g * (HC / 32) + sg;
    if (lane == 0 && c32 < n32) lo32[gr.y * n32 + c32] = float4(b, sb, as_type<float>(si), r);
  }
  tg_argmax(best, idx, bv, bi, sg, lane, HC / 32);  // its barrier publishes lb
  if (t == 0) {
    float bl = lb[0];
    for (uint s = 1; s < HC / 32; ++s) bl = max(bl, lb[s]);
    lo[g] = float4(bl, best, as_type<float>(idx), r);
  }
}

// hb = (L, ||x||). One threadgroup of 1024.
kernel void head_bound(device const float4* lo [[buffer(0)]], device const half* x [[buffer(1)]], device const half* W [[buffer(2)]],
                       device float2* hb [[buffer(3)]], constant Dims& p [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[32], bv[32];
  threadgroup int bi[32];
  const uint C = p.nsplit ? p.nsplit : HC, nch = (p.N + C - 1) / C;  // chunks of C rows (nsplit: the head GEMM's 32-row tiles)
  lo += r * nch, x += r * p.K, hb += r;
  float L = -INFINITY, best = -INFINITY;
  int idx = 0;
  for (uint c = t; c < nch; c += 1024) {
    const float4 v = lo[c];
    L = max(L, v.x);
    best_of(best, idx, v.y, as_type<int>(v.z));
  }
  L = simd_max(L);
  if (lane == 0) red[sg] = L;
  tg_argmax(best, idx, bv, bi, sg, lane, 32);
  for (uint s = 0; s < 32; ++s) L = max(L, red[s]);
  float d = 0;  // fp16 logit of the best int4 row
  for (uint k = t; k < p.K; k += 1024) d += float(W[size_t(idx) * p.K + k]) * float(x[k]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  d = tg_sum(d, red, sg, lane, 32);
  if (t == 0) hb[0] = float2(max(L, d), lo[0].w);
}

// One threadgroup (8 simdgroups) per 256-row chunk: the candidate rows are listed, then each
// simdgroup scores 4 at a time in fp16 (8 weights per lane per 256 columns).
kernel void head_rescore(device const float* lq [[buffer(0)]], device const half* E [[buffer(1)]], device const float2* hb [[buffer(2)]],
                         device const half* W [[buffer(3)]], device const half* x [[buffer(4)]], device float2* part [[buffer(5)]],
                         constant Dims& p [[buffer(6)]], uint2 gr [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bv[8];
  threadgroup int bi[8];
  threadgroup uint list[HC + 4];
  threadgroup atomic_uint count;
  const uint g = gr.x, nch = (p.N + HC - 1) / HC;  // row gr.y
  lq += gr.y * p.N, x += gr.y * p.K, part += gr.y * nch;
  const float L = hb[gr.y].x, r = hb[gr.y].y;
  const uint i = g * HC + t;
  if (t == 0) atomic_store_explicit(&count, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i < p.N && lq[i] + float(E[i]) * r >= L) list[atomic_fetch_add_explicit(&count, 1, memory_order_relaxed)] = i;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n = atomic_load_explicit(&count, memory_order_relaxed);
  float best = -INFINITY;
  int idx = 0;
  for (uint c = 4 * sg; c < n; c += 32) {
    uint row[4];
    for (uint j = 0; j < 4; ++j) row[j] = list[min(c + j, n - 1)];  // a short batch repeats its last row
    float acc[4] = {};
    for (uint k = lane * 8; k < p.K; k += 256) {
      const float4 x0 = float4(*(device const half4*)(x + k)), x1 = float4(*(device const half4*)(x + k + 4));
      for (uint j = 0; j < 4; ++j) {
        device const half4* w = (device const half4*)(W + size_t(row[j]) * p.K + k);
        acc[j] += dot(float4(w[0]), x0) + dot(float4(w[1]), x1);
      }
    }
    for (uint j = 0; j < 4; ++j) best_of(best, idx, simd_sum(acc[j]), int(row[j]));
  }
  if (lane == 0) bv[sg] = best, bi[sg] = idx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    best = bv[0], idx = bi[0];
    for (uint s = 1; s < 8; ++s) best_of(best, idx, bv[s], bi[s]);
    part[g] = float2(best, as_type<float>(idx));
  }
}

// ---------------------------------------------------------------- prefill GEMM on the tensor units
// Y[M][N] = X[M][K] W^T (int4 W, Q4_0 groups); M is padded to a multiple of TM by the host (rows past M are
// scratch), N may end in a partial tile. EPI 0: half out; 2: SwiGLU.
// Weights repacked (repack_q4): per row and group of 32, four words; word w holds the codes of
// k = 4w .. 4w + 3 (low nibbles first) and then 4w + 16 .. 4w + 19 - exactly the 8 weights a
// lane holds of a matmul2d right-input cooperative tensor (single simdgroup, K = 32): elements
// [4j, 4j + 4) are k = kb .. kb + 3 of column n_off + 8j, elements TN/2 + [4j, 4j + 4) the same
// at k + 16. So each simdgroup decodes its own weights straight into registers, one 4-byte load
// and one scale per column per group: no threadgroup memory, no barriers. Each simdgroup owns a
// TM x TN tile of Y; a threadgroup is SG simdgroups along M (they read the same weights).
template <uint TM, uint TN, uint SG, uint NG, int EPI>  // NG: groups of 32 per matmul2d call
kernel void qgemm_r(device const half* X [[buffer(0)]], device const uint* W [[buffer(1)]], device const half* S [[buffer(2)]],
                    device void* Y [[buffer(3)]], constant Dims& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint KC = NG * G;
  const uint K = p.K, N = p.N, ng = K / G;
  const uint m0 = (tg.x * SG + sg) * TM, n0 = tg.y * TN;
  if (n0 >= N || m0 >= (p.M + TM - 1) / TM * TM) return;  // a tile of padding rows only (a short prompt): nothing to do
  constexpr auto desc = matmul2d_descriptor(TM, TN, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  using XT = tensor<device half, extents<int32_t, KC, TM>, tensor_inline>;
  auto bT = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto cT = op.template get_destination_cooperative_tensor<XT, decltype(bT), float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) cT[i] = 0;
  const auto i0 = bT.get_multidimensional_index(uint16_t(0));
  const uint kw = uint(i0[0]) / 4, noff = uint(i0[1]);  // this lane's word in a group, its first column
  device const half* xb = X + size_t(m0) * K;
  for (uint g0 = 0; g0 < ng; g0 += NG) {
    XT tX((device half*)xb + g0 * G, extents<int32_t, KC, TM>(), array<int32_t, 2>{1, int32_t(K)});
    for (uint gl = 0; gl < NG; ++gl)
      for (uint j = 0; j < TN / 8; ++j) {
        const size_t n = min(n0 + noff + 8 * j, N - 1), gi = n * ng + g0 + gl;  // past N (last tile): a copy, not stored
        const uint v = W[gi * 4 + kw];
        const half d = S[gi];
        const half2 a = (as_type<half2>((v & 0x000F000Fu) | 0x64006400u) - 1032.0h) * d;          // k, k + 16
        const half2 b = (as_type<half2>(((v >> 4) & 0x000F000Fu) | 0x64006400u) - 1032.0h) * d;
        const half2 c = (as_type<half2>(((v >> 8) & 0x000F000Fu) | 0x64006400u) - 1032.0h) * d;
        const half2 e = (as_type<half2>(((v >> 12) & 0x000F000Fu) | 0x64006400u) - 1032.0h) * d;
        const uint e0 = TN * gl + 4 * j, e1 = e0 + TN / 2;  // elements: 16-wide k block, then column, then 4 k
        bT[e0] = a.x, bT[e0 + 1] = b.x, bT[e0 + 2] = c.x, bT[e0 + 3] = e.x;
        bT[e1] = a.y, bT[e1 + 1] = b.y, bT[e1 + 2] = c.y, bT[e1 + 3] = e.y;
      }
    op.run(tX, bT, cT);
  }
  if (EPI == 2) {  // SwiGLU: a lane holds 4 consecutive columns in consecutive elements, so (2i, 2i + 1) = (w1, w3) of output i
    for (uint16_t i = 0; i < cT.get_capacity(); i += 2) {
      if (!cT.is_valid_element(i)) continue;
      const auto ix = cT.get_multidimensional_index(i);
      const float a = cT[i];
      ((device half*)Y)[size_t(m0 + ix[1]) * (N / 2) + (n0 + ix[0]) / 2] = half(a * sigmoid(a) * cT[i + 1]);
    }
    return;
  }
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    if (!cT.is_valid_element(i)) continue;
    const auto ix = cT.get_multidimensional_index(i);
    if (n0 + ix[0] >= N) continue;
    ((device half*)Y)[size_t(m0 + ix[1]) * N + n0 + ix[0]] = half(cT[i]);
  }
}
#define QGEMMR(tm, tn, sg, ngc, epi, sfx) \
  template [[host_name("qgemm_r_" #tm "_" #tn "_" #sg "_" #ngc sfx)]] kernel void qgemm_r<tm, tn, sg, ngc, epi>(device const half*, \
      device const uint*, device const half*, device void*, constant Dims&, uint2, uint);
QGEMMR(64, 32, 4, 1, 0, "") QGEMMR(32, 32, 4, 2, 0, "") QGEMMR(64, 32, 4, 1, 2, "_swiglu") QGEMMR(32, 32, 4, 2, 2, "_swiglu")

// ---------------------------------------------------------------- prefill attention on the tensor units
// Flash attention for M query rows at positions pos0 .. (causal; sliding window if p.window).
// Threadgroup = (32 query rows, query head), 2 simdgroups. Per 32-key block: simdgroup s computes
// S = Q K^T for rows 16 s .. 16 s + 15 (matmul2d straight from Q and the K cache) into threadgroup
// memory; lane r of simdgroup 0 runs the online softmax of row r (log2 units, masks) and writes P
// and the row's rescale alpha; then simdgroup s rescales its half of O (64 of the 128 dims, in a
// cooperative tensor) and adds P V. The output gets 1 / l and the sigmoid gate.
constant constexpr uint FQ = 32, FK = 32;
kernel void attn_prefill(device const half* Q [[buffer(0)]], device const half* Kc [[buffer(1)]], device const half* Vc [[buffer(2)]],
                         device const half* qkvg [[buffer(3)]], device half* O [[buffer(4)]], constant Dims& p [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sS[FQ * FK];
  threadgroup half sP[FQ * FK];
  threadgroup float sA[FQ], sL[FQ];
  const uint q0 = tg.x * FQ, head = tg.y, hk = head / (p.Hq / p.Hkv), QS = p.Hq * AD;
  const float qscale = LOG2E * rsqrt(float(AD));
  using QT = tensor<device half, extents<int32_t, AD, FQ / 2>, tensor_inline>;
  using KT = tensor<device half, extents<int32_t, AD, FK>, tensor_inline>;
  using ST = tensor<threadgroup float, extents<int32_t, FK, FQ / 2>, tensor_inline>;
  using PT = tensor<threadgroup half, extents<int32_t, FK, FQ>, tensor_inline>;
  using VT = tensor<device half, extents<int32_t, AD / 2, FK>, tensor_inline>;
  constexpr auto dqk = matmul2d_descriptor(FQ / 2, FK, AD, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto dpv = matmul2d_descriptor(FQ, AD / 2, FK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dqk, execution_simdgroup> qk;
  matmul2d<dpv, execution_simdgroup> pv;
  QT tQ((device half*)Q + size_t(q0 + 16 * sg) * QS + head * AD, extents<int32_t, AD, FQ / 2>(), array<int32_t, 2>{1, int32_t(QS)});
  auto cO = pv.template get_destination_cooperative_tensor<PT, VT, float>();
  for (uint16_t i = 0; i < cO.get_capacity(); ++i)
    if (cO.is_valid_element(i)) cO[i] = 0;
  float m_r = -INFINITY, l_r = 0;  // lane r of simdgroup 0: row r's running max and sum
  const uint qlast = p.pos0 + q0 + FQ - 1;  // the block's last query position
  const uint kmin = p.window && p.pos0 + q0 + 1 > p.window ? (p.pos0 + q0 + 1 - p.window) / FK * FK : 0;
  device const half* kb = Kc + size_t(hk) * p.Lmax * AD;
  device const half* vb = Vc + size_t(hk) * p.Lmax * AD;
  for (uint k0 = kmin; k0 <= qlast; k0 += FK) {
    {
      KT tK((device half*)kb + size_t(k0) * AD, extents<int32_t, AD, FK>(), array<int32_t, 2>{1, int32_t(AD)});
      ST tS(sS + 16 * sg * FK, extents<int32_t, FK, FQ / 2>());
      qk.run(tQ, tK, tS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      const uint qpos = p.pos0 + q0 + lane;
      float mx = m_r, sc[FK];
      for (uint j = 0; j < FK; ++j) {
        const uint kp = k0 + j;
        const bool ok = kp <= qpos && (!p.window || kp + p.window > qpos);
        sc[j] = ok ? sS[lane * FK + j] * qscale : -INFINITY;
        mx = max(mx, sc[j]);
      }
      const float base = mx == -INFINITY ? 0.0f : mx, alpha = exp2(m_r - base);
      float sum = 0;
      for (uint j = 0; j < FK; ++j) {
        const float e = exp2(sc[j] - base);
        sum += e;
        sP[lane * FK + j] = half(e);
      }
      l_r = l_r * alpha + sum, m_r = mx;
      sA[lane] = alpha;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < cO.get_capacity(); ++i)
      if (cO.is_valid_element(i)) cO[i] *= sA[cO.get_multidimensional_index(i)[1]];
    PT tP(sP, extents<int32_t, FK, FQ>());
    VT tV((device half*)vb + size_t(k0) * AD + sg * (AD / 2), extents<int32_t, AD / 2, FK>(), array<int32_t, 2>{1, int32_t(AD)});
    pv.run(tP, tV, cO);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // sS / sP are rewritten by the next block
  }
  if (sg == 0) sL[lane] = l_r;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint gs = p.Hq * AD + 2 * p.Hkv * AD + p.Hq;
  for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
    if (!cO.is_valid_element(i)) continue;
    const auto ix = cO.get_multidimensional_index(i);  // (dim within this half, row)
    const uint r = ix[1], q = q0 + r;
    if (q >= p.M) continue;
    const float gate = sigmoid(float(qkvg[size_t(q) * gs + (p.Hq + 2 * p.Hkv) * AD + head]));
    O[size_t(q) * QS + head * AD + sg * (AD / 2) + ix[0]] = half(cO[i] / sL[r] * gate);
  }
}

constant constexpr uint CG = 16;  // DFlash2 conv group size
// kc row layout (lfm.py's conv_layout tile8): per 32-column tile t, groups 8 t .. 8 t + 7 x [side 0 tap 0, side 0 tap 1,
// side 1 tap 0, side 1 tap 1]
inline uint kc_at(uint grp, uint side, uint tap) { return (grp / 8) * 32 + (side * 2 + tap) * 8 + grp % 8; }

// ---------------------------------------------------------------- verify GEMM, split K
// M <= 16 rows (a verify): a threadgroup owns one 16 x 32 tile of Y; its SGK simdgroups take every
// SGK-th chunk of NG groups along K (weights decoded into registers, as qgemm_r), and the partial
// tiles are summed in threadgroup memory. Grid: N / 32 threadgroups. EPI 0: half; 1: float; 2: SwiGLU; 3: the
// head screen (below); 4: a DFlash2 conv projection and the input-side conv (below). TM = 32 / 64 (grid x: row tiles): a short prompt's or a long verify's rows.
// TN columns per threadgroup (32 x TN / 32 tiles of the tile-major layout) in one matmul2d: a lane's
// columns noff + 8 j, j < TN / 8, fall in tile j / 4 (word j % 4 of that tile's lane chunk). Wider TN
// reads each X chunk from L2 once for more columns.
template <uint SGK, uint NG, int EPI, uint TN = 32, uint TM = 16>
kernel void qgemm_vk(device const half* X [[buffer(0)]], device const uint4* W [[buffer(1)]], device const half* S [[buffer(2)]],
                     device void* Y [[buffer(3)]], constant Dims& p [[buffer(4)]], device const half* E [[buffer(5)]],
                     device const float* xnr [[buffer(6)]], device float4* lo [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint t [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint KC = NG * G, NT = TN / 32;
  threadgroup float part[SGK][TM * TN];
  const uint K = p.K, N = p.N, ng = K / G, ntile = (N + 31) / 32, n0 = tg.y * TN, m0 = tg.x * TM;  // rows m0 .. (grid x: row tiles)
  X += size_t(m0) * K;
  constexpr auto desc = matmul2d_descriptor(TM, TN, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  using XT = tensor<device half, extents<int32_t, KC, TM>, tensor_inline>;
  auto bT = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto cT = op.template get_destination_cooperative_tensor<XT, decltype(bT), float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) cT[i] = 0;
  const auto i0 = bT.get_multidimensional_index(uint16_t(0));
  const uint noff = uint(i0[1]);
  for (uint g0 = sg * NG; g0 < ng; g0 += SGK * NG) {
    XT tX((device half*)X + g0 * G, extents<int32_t, KC, TM>(), array<int32_t, 2>{1, int32_t(K)});
    uint4 wv[NT][NG];
    half dv[NT][NG];
    for (uint u = 0; u < NT; ++u) {
      const size_t tb = size_t(min(tg.y * NT + u, ntile - 1)) * ng * 32 + lane;  // (past the last tile: a copy, not stored)
      for (uint gl = 0; gl < NG; ++gl) {
        dv[u][gl] = S[tb + (g0 + gl) * 32];
        wv[u][gl] = W[tb + (g0 + gl) * 32];
      }
    }
    for (uint gl = 0; gl < NG; ++gl)
      for (uint j = 0; j < TN / 8; ++j) {
        const uint v = wv[j / 4][gl][j % 4];
        const half d = simd_shuffle(dv[j / 4][gl], noff + 8 * (j % 4));
        constexpr half z = 1032.0h;  // 1024 + the code's zero
        const half2 a = (as_type<half2>((v & 0x000F000Fu) | 0x64006400u) - z) * d;
        const half2 b = (as_type<half2>(((v >> 4) & 0x000F000Fu) | 0x64006400u) - z) * d;
        const half2 c = (as_type<half2>(((v >> 8) & 0x000F000Fu) | 0x64006400u) - z) * d;
        const half2 e = (as_type<half2>(((v >> 12) & 0x000F000Fu) | 0x64006400u) - z) * d;
        const uint e0 = TN * gl + 4 * j, e1 = e0 + TN / 2;
        bT[e0] = a.x, bT[e0 + 1] = b.x, bT[e0 + 2] = c.x, bT[e0 + 3] = e.x;
        bT[e1] = a.y, bT[e1 + 1] = b.y, bT[e1 + 2] = c.y, bT[e1 + 3] = e.y;
      }
    op.run(tX, bT, cT);
  }
  for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) {
      const auto ix = cT.get_multidimensional_index(i);
      part[sg][ix[1] * TN + ix[0]] = cT[i];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = t; i < TM * TN; i += SGK * 32) {
    if (EPI == 3) {  // the head screen (TN = 32: a simdgroup's lanes are one row's 32 columns): the logits, and per tile
      static_assert(EPI != 3 || TN == 32, "head epilogue: 32-column tiles");  // (best lower bound, best logit, its
      const uint r = m0 + i / TN, col = n0 + i % TN;                          // column, ||x||) for head_bound, as head_lo
      float v = 0;
      for (uint s = 0; s < SGK; ++s) v += part[s][i];
      const bool ok = r < p.M && col < N;
      if (ok) ((device float*)Y)[size_t(r) * N + col] = v;
      const float xr = xnr[min(r, p.M - 1)];
      const float bl = simd_max(ok ? v - float(E[min(col, N - 1)]) * xr : -INFINITY), bv = simd_max(ok ? v : -INFINITY);
      const int bi = simd_min(ok && v == bv ? int(col) : INT_MAX);
      if (i % TN == 0 && r < p.M) lo[size_t(r) * ((N + 31) / 32) + col / 32] = float4(bl, bv, as_type<float>(bi), xr);
      continue;
    }
    if (EPI == 4) {  // DFlash2 conv projection (TN = 32: groups 8 tile .. + 7, see kc_at): kc to Y, the tile sums kept
      float v = 0;
      for (uint s = 0; s < SGK; ++s) v += part[s][i];
      part[0][i] = v;
      if (m0 + i / TN < p.M) ((device half*)Y)[size_t(m0 + i / TN) * N + n0 + i % TN] = half(v);
      continue;
    }
    if (m0 + i / TN >= p.M) continue;
    float v = 0;
    for (uint s = 0; s < SGK; ++s) v += part[s][i];
    const uint r = m0 + i / TN, c = i % TN;
    if (n0 + c >= N) continue;
    if (EPI == 2) {
      const float w = simd_shuffle_down(v, 1);  // (c, c + 1) are neighbouring lanes
      if (c % 2 == 0) ((device half*)Y)[size_t(r) * (N / 2) + (n0 + c) / 2] = half(v * sigmoid(v) * w);
    } else if (EPI == 1) ((device float*)Y)[size_t(r) * N + n0 + c] = v;
    else ((device half*)Y)[size_t(r) * N + n0 + c] = half(v);
  }
  if (EPI == 4) {  // ... then the input-side conv of this tile's 128 channels: xc (buffer 7) = conv(X), base (buffer 5)
    static_assert(EPI != 4 || (TN == 32 && TM == 16), "conv epilogue: 16 x 32 tiles");
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* xc = (device half*)lo;
    for (uint i = t; i < p.M * 128; i += SGK * 32) {
      const uint r = i / 128, ch = tg.y * 128 + i % 128, gl = (i % 128) / CG;
      const float c0 = float(E[ch]) + part[0][r * 32 + gl], c1 = float(E[p.H + ch]) + part[0][r * 32 + 8 + gl];
      float v = c0 * float(X[size_t(r) * K + ch]);
      if (r > 0) v += c1 * float(X[size_t(r - 1) * K + ch]);
      xc[size_t(r) * K + ch] = half(v);
    }
  }
}
// fp16 weights (an fp16 target): as qgemm_vk with the weights [N][K] read by the tensor
// op itself. A threadgroup owns TM x TN of Y (grid x: row tiles); its SGK simdgroups take every SGK-th chunk of KC
// along K, the partial tiles summed in threadgroup memory. EPI 0: half; 1: float (the full lm_head of a sampled
// verify, head_full_k); 2: SwiGLU.
template <uint SGK, uint KC, uint TN, int EPI, uint TM = 16>
kernel void hgemm_vk(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device void* Y [[buffer(2)]],
                     constant Dims& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint t [[thread_index_in_threadgroup]]) {
  constexpr uint PS = SGK * TM * TN * 4 <= 32768 ? SGK : SGK / 2;  // partial tiles kept (past 32 KB: two passes)
  threadgroup float part[PS][TM * TN];
  const uint K = p.K, N = p.N, n0 = min(tg.y * TN, N - TN), m0 = tg.x * TM;  // (a last partial tile overlaps the one
  X += size_t(m0) * K;                                                           // before: same values written twice)
  constexpr auto desc = matmul2d_descriptor(TM, TN, KC, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  using XT = tensor<device half, extents<int32_t, KC, TM>, tensor_inline>;
  using WT = tensor<device half, extents<int32_t, KC, TN>, tensor_inline>;
  auto cT = op.template get_destination_cooperative_tensor<XT, WT, float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) cT[i] = 0;
  for (uint k0 = sg * KC; k0 < K; k0 += SGK * KC) {
    XT tX((device half*)X + k0, extents<int32_t, KC, TM>(), array<int32_t, 2>{1, int32_t(K)});
    WT tW((device half*)W + size_t(n0) * K + k0, extents<int32_t, KC, TN>(), array<int32_t, 2>{1, int32_t(K)});
    op.run(tX, tW, cT);
  }
  if (sg >= PS)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
      if (cT.is_valid_element(i)) {
        const auto ix = cT.get_multidimensional_index(i);
        part[sg - PS][ix[1] * TN + ix[0]] = cT[i];
      }
  if (PS < SGK) threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < PS)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
      if (cT.is_valid_element(i)) {
        const auto ix = cT.get_multidimensional_index(i);
        part[sg][ix[1] * TN + ix[0]] = (PS < SGK ? part[sg][ix[1] * TN + ix[0]] : 0.0f) + cT[i];
      }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = t; i < TM * TN; i += SGK * 32) {
    if (m0 + i / TN >= p.M) continue;
    float v = 0;
    for (uint s = 0; s < PS; ++s) v += part[s][i];
    const uint r = m0 + i / TN, c = i % TN;
    if (EPI == 2) {
      const float w = simd_shuffle_down(v, 1);
      if (c % 2 == 0) ((device half*)Y)[size_t(r) * (N / 2) + (n0 + c) / 2] = half(v * sigmoid(v) * w);
    } else if (EPI == 1) ((device float*)Y)[size_t(r) * N + n0 + c] = v;
    else ((device half*)Y)[size_t(r) * N + n0 + c] = half(v);
  }
}
#define HGEMMVK1(sgk, kc, tn, epi, sfx) \
  template [[host_name("hgemm_vk_" #sgk "_" #kc "_" #tn sfx)]] kernel void hgemm_vk<sgk, kc, tn, epi>(device const half*, \
      device const half*, device void*, constant Dims&, uint2, uint, uint);
#define HGEMMVK(sgk, kc, tn) HGEMMVK1(sgk, kc, tn, 0, "") HGEMMVK1(sgk, kc, tn, 2, "_swiglu")
#define HGEMMM1(sgk, kc, tn, tm, epi, sfx) \
  template [[host_name("hgemm_vk_" #sgk "_" #kc "_" #tn "_m" #tm sfx)]] kernel void hgemm_vk<sgk, kc, tn, epi, tm>(device const half*, \
      device const half*, device void*, constant Dims&, uint2, uint, uint);
#define HGEMMM(sgk, kc, tn, tm) HGEMMM1(sgk, kc, tn, tm, 0, "") HGEMMM1(sgk, kc, tn, tm, 2, "_swiglu")
HGEMMVK(16, 32, 32) HGEMMVK1(16, 32, 32, 1, "_f32") HGEMMM(8, 32, 32, 32) HGEMMM(4, 32, 32, 64)
#define QGEMMVK1(sgk, ngc, tn, epi, sfx) \
  template [[host_name("qgemm_vk_" #sgk "_" #ngc "_" #tn sfx)]] kernel void qgemm_vk<sgk, ngc, epi, tn>(device const half*, \
      device const uint4*, device const half*, device void*, constant Dims&, device const half*, device const float*, device float4*, \
      uint2, uint, uint, uint);
#define QGEMMVKM(sgk, ngc, tm, epi, sfx) \
  template [[host_name("qgemm_vk_" #sgk "_" #ngc "_m" #tm sfx)]] kernel void qgemm_vk<sgk, ngc, epi, 32, tm>(device const half*, \
      device const uint4*, device const half*, device void*, constant Dims&, device const half*, device const float*, device float4*, \
      uint2, uint, uint, uint);
#define QGEMMVKM2(sgk, ngc, tm) QGEMMVKM(sgk, ngc, tm, 0, "") QGEMMVKM(sgk, ngc, tm, 2, "_swiglu")
#define QGEMMVK(sgk, ngc, tn) QGEMMVK1(sgk, ngc, tn, 0, "") QGEMMVK1(sgk, ngc, tn, 1, "_f32") QGEMMVK1(sgk, ngc, tn, 2, "_swiglu")
QGEMMVK(8, 2, 32) QGEMMVK(4, 2, 32) QGEMMVK1(4, 2, 32, 3, "_head")                   // a verify (the head: N > 8192)
QGEMMVK1(8, 2, 32, 4, "_conv")                                                        // DFlash2 conv projection + input-side conv
QGEMMVKM2(8, 2, 32) QGEMMVKM2(4, 2, 32) QGEMMVKM2(4, 2, 64)                           // a short prompt
QGEMMVKM(4, 2, 32, 1, "_f32") QGEMMVKM(4, 2, 32, 3, "_head")                         // a verify of 17 .. 32 rows: the head

// ---------------------------------------------------------------- verify attention (tensor units)
// The M rows of a verify (or the drafter's block) at positions pos0 ..: per kv head the 4 query heads x M tokens
// (grouped by qk_rope: row 4 t + j). Grid (splits, Hkv); split s takes keys [k0 + s KS, ...), KS a multiple of 32,
// k0 the window start. Masks: keys before pos0 by the sliding window at the row's position; the block's own keys:
// its ancestors - a chain's earlier rows, a tree's path - or all of them for the drafter. The split's (O, m, l) go
// to Op (fp16) / ML; attn_merge_v combines the splits (one split: the attention writes the output itself).
inline uint vkeys_end(constant Dims& p, uint pos0) { return pos0 + p.M; }
inline uint vkeys_begin(constant Dims& p, uint pos0) {  // the window start of row 0 (the earliest row)
  return p.window && pos0 + 1 > p.window ? (pos0 + 1 - p.window) / 32 * 32 : 0;
}

// Verify attention without threadgroup barriers: each simdgroup owns 16 of the (4 heads x M tokens) query
// rows of its kv head and walks the split's keys alone: S = Q K^T (16 x 32) into its own threadgroup
// slice, the online softmax of its 16 rows (2 lanes per row, 16 keys each), P V into its 16 x 128 output
// (cooperative tensor). NSG simdgroups (16 NSG rows: M <= 4 NSG).
// q / k norm and RoPE of one head row held 4 dims a lane (lane l: dims 4 l .. 4 l + 3), as qk_rope computes it;
// rope_cs: the cos / sin of position pos for the lane's dims (dims past rot: cos 1, sin 0)
inline void rope_cs(uint lane, uint pos, constant Dims& p, thread float4& cs, thread float4& sn) {
  for (uint c = 0; c < 4; ++c) {
    const uint i = (4 * lane + c) % (AD / 2);
    const float ang = float(pos) * pow(p.theta, -2.0f * float(i) / float(AD));
    cs[c] = i < p.rot ? cos(ang) : 1.0f, sn[c] = i < p.rot ? sin(ang) : 0.0f;
  }
}
inline float4 norm_rope4(float4 x, device const half* w, uint lane, float4 cs, float4 sn, constant Dims& p) {
  const float inv = rsqrt(simd_sum(dot(x, x)) / AD + p.eps);  // (summed in another order than qk_rope: rare near-tie flips)
  x = x * inv * float4(*(device const half4*)(w + 4 * lane));
  const float4 y = simd_shuffle_xor(x, 16u);  // the dims 64 away
  float4 out = x;
  for (uint c = 0; c < 4; ++c)
    if (sn[c] != 0.0f || cs[c] != 1.0f) out[c] = lane < 16 ? x[c] * cs[c] - y[c] * sn[c] : x[c] * cs[c] + y[c] * sn[c];
  return out;
}

// ROPE (a target verify of up to 16 rows, instead of qk_rope): each simdgroup computes its 16 query rows' norm + RoPE
// from qkvg into threadgroup memory, and the new rows' K (norm + RoPE) and V of this split's slots into the cache
// (every simdgroup the same values; each reads only its own writes).
template <uint NSG, bool ROPE = false>
kernel void attn_verify_sg(device const half* Q [[buffer(0)]], device half* Kc [[buffer(1)]], device half* Vc [[buffer(2)]],
                           device half* Op [[buffer(3)]], device float2* ML [[buffer(4)]], constant Dims& p [[buffer(5)]],
                           device const int* tr [[buffer(6)]], device const half* qkvg [[buffer(7)]], device half* O [[buffer(8)]],
                           device const half* qn [[buffer(9)]], device const half* kn [[buffer(10)]],
                           ST_PARAM, PF_PARAM, uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                           uint t [[thread_index_in_threadgroup]]) {
  constexpr uint SR = 16;
  if (tg.x >= p.nsplit) { prefetch(pf, p, (tg.x - p.nsplit) * p.Hkv + tg.y, t, 32 * NSG, Op); return; }
  threadgroup float sS[NSG][SR * 32];
  threadgroup half sP[NSG][SR * 32];
  threadgroup float sA[NSG][SR];
  threadgroup half sQ[ROPE ? NSG : 1][ROPE ? SR * AD : 1];
  const uint split = tg.x, hk = tg.y, pos0 = pos0_of(p, st), G4 = p.Hq / p.Hkv, rows = G4 * p.M, r0 = sg * SR;
  if (r0 >= rows) return;
  const uint kb = vkeys_begin(p, pos0), ke = vkeys_end(p, pos0);
  const uint KS = ((ke - kb + p.nsplit - 1) / p.nsplit + 31) / 32 * 32;
  const uint s0 = kb + split * KS, s1 = min(s0 + KS, ke);
  if (ROPE) {
    const uint gs = p.Hq * AD + 2 * p.Hkv * AD + p.Hq;
    const uint n0 = max(s0, pos0), n1 = min(s1, pos0 + p.M);
    for (uint b = n0; b < n1; b += 4) {  // slots b .. b + 3 at once (a tree row m: RoPE at pos0 + its depth, slot pos0 + m)
      float4 k[4];
      half4 v[4];
      for (uint j = 0; j < 4; ++j) {
        device const half* src = qkvg + size_t(min(b + j, n1 - 1) - pos0) * gs;
        k[j] = float4(*(device const half4*)(src + (p.Hq + hk) * AD + 4 * lane));
        v[j] = *(device const half4*)(src + (p.Hq + p.Hkv + hk) * AD + 4 * lane);
      }
      for (uint j = 0; j < 4 && b + j < n1; ++j) {
        const uint slot = b + j, m = slot - pos0;
        float4 cs, sn;
        rope_cs(lane, p.tree ? pos0 + uint(tr[TR_DEPTH + m]) : slot, p, cs, sn);
        *(device half4*)(Kc + (size_t(hk) * p.Lmax + slot) * AD + 4 * lane) = half4(norm_rope4(k[j], kn, lane, cs, sn, p));
        *(device half4*)(Vc + (size_t(hk) * p.Lmax + slot) * AD + 4 * lane) = v[j];
      }
    }
    for (uint i = 0; i < SR; i += 4) {  // query rows r0 + i .. + 3: token (r0 + i) / 4, heads hk 4 .. + 3 (G4 = 4)
      const uint tk = min((r0 + i) / 4, p.M - 1);
      float4 cs, sn, x[4];
      for (uint j = 0; j < 4; ++j) x[j] = float4(*(device const half4*)(qkvg + size_t(tk) * gs + (hk * 4 + j) * AD + 4 * lane));
      rope_cs(lane, p.tree ? pos0 + uint(tr[TR_DEPTH + tk]) : pos0 + tk, p, cs, sn);
      for (uint j = 0; j < 4; ++j) *(threadgroup half4*)(sQ[sg] + (i + j) * AD + 4 * lane) = half4(norm_rope4(x[j], qn, lane, cs, sn, p));
    }
    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }
  const float qscale = LOG2E * rsqrt(float(AD));
  using QT = tensor<device half, extents<int32_t, AD, SR>, tensor_inline>;
  using QTt = tensor<threadgroup half, extents<int32_t, AD, SR>, tensor_inline>;
  using KT = tensor<device half, extents<int32_t, AD, 32>, tensor_inline>;
  using ST = tensor<threadgroup float, extents<int32_t, 32, SR>, tensor_inline>;
  using PT = tensor<threadgroup half, extents<int32_t, 32, SR>, tensor_inline>;
  using VT = tensor<device half, extents<int32_t, AD / 2, 32>, tensor_inline>;  // P V in two halves of the head dims
                                                                                 // (registers: the V operand + O fit, no spill)
  constexpr auto dqk = matmul2d_descriptor(SR, 32, AD, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto dpv = matmul2d_descriptor(SR, AD / 2, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dqk, execution_simdgroup> qk;
  matmul2d<dpv, execution_simdgroup> pv;
  QT tQd((device half*)Q + (size_t(hk) * QGS + r0) * AD, extents<int32_t, AD, SR>(), array<int32_t, 2>{1, int32_t(AD)});
  QTt tQt(sQ[ROPE ? sg : 0], extents<int32_t, AD, SR>(), array<int32_t, 2>{1, int32_t(AD)});
  auto cO = pv.template get_destination_cooperative_tensor<PT, VT, float>();  // dims 0 .. AD / 2 - 1
  auto cO2 = pv.template get_destination_cooperative_tensor<PT, VT, float>();  // dims AD / 2 ..
  for (uint16_t i = 0; i < cO.get_capacity(); ++i)
    if (cO.is_valid_element(i)) cO[i] = 0, cO2[i] = 0;
  // lane pair (2 rr, 2 rr + 1) handles row r0 + rr, keys j = half * 16 .. + 15
  const uint rr = lane / 2, hf = lane % 2, r = r0 + rr;
  const uint tok = min(r / G4, p.M - 1), dep = p.tree ? uint(tr[TR_DEPTH + tok]) : tok;
  const uint anc = p.draft ? 0xFFFFFFFFu : p.tree ? uint(tr[TR_ANC + tok]) : (2u << tok) - 1, qpos = pos0 + dep;
  float m_r = -INFINITY, l_r = 0;
  device const half* kbase = Kc + size_t(hk) * p.Lmax * AD;
  device const half* vbase = Vc + size_t(hk) * p.Lmax * AD;
  for (uint k0 = s0; k0 < s1; k0 += 32) {
    {
      KT tK((device half*)kbase + size_t(k0) * AD, extents<int32_t, AD, 32>(), array<int32_t, 2>{1, int32_t(AD)});
      ST tS(sS[sg], extents<int32_t, 32, SR>());
      if (ROPE) qk.run(tQt, tK, tS);
      else qk.run(tQd, tK, tS);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY, sc[16];
    for (uint j = 0; j < 16; ++j) {
      const uint kk = hf * 16 + j, kp = k0 + kk;
      const bool ok = r < rows && kp < s1 && (kp < pos0 ? (!p.window || kp + p.window > qpos) : bool(anc >> (kp - pos0) & 1));
      sc[j] = ok ? sS[sg][rr * 32 + kk] * qscale : -INFINITY;
      mx = max(mx, sc[j]);
    }
    mx = max(mx, simd_shuffle_xor(mx, 1));
    const float m_new = max(m_r, mx), base = m_new == -INFINITY ? 0.0f : m_new, alpha = exp2(m_r - base);
    float sum = 0;
    for (uint j = 0; j < 16; ++j) {
      const float e = exp2(sc[j] - base);
      sum += e;
      sP[sg][rr * 32 + hf * 16 + j] = half(e);
    }
    sum += simd_shuffle_xor(sum, 1);
    l_r = l_r * alpha + sum, m_r = m_new;
    if (hf == 0) sA[sg][rr] = alpha;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < cO.get_capacity(); ++i)
      if (cO.is_valid_element(i)) {
        const float a = sA[sg][cO.get_multidimensional_index(i)[1]];
        cO[i] *= a, cO2[i] *= a;
      }
    PT tP(sP[sg], extents<int32_t, 32, SR>());
    VT tV((device half*)vbase + size_t(k0) * AD, extents<int32_t, AD / 2, 32>(), array<int32_t, 2>{1, int32_t(AD)});
    pv.run(tP, tV, cO);
    VT tV2((device half*)vbase + size_t(k0) * AD + AD / 2, extents<int32_t, AD / 2, 32>(), array<int32_t, 2>{1, int32_t(AD)});
    pv.run(tP, tV2, cO2);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (p.nsplit == 1) {  // one split: the output itself, as attn_merge_v writes it (1 / l, the gate)
    if (hf == 0) sA[sg][rr] = l_r;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint gofs = (p.Hq + 2 * p.Hkv) * AD, gs = p.Hq * AD + 2 * p.Hkv * AD + p.Hq;
    // Rows past `rows` (the last simdgroup's padding: tokens M .. M + 3) are written too, into att's unused rows
    // (R >= 256 tokens; the next matmul's outputs for them are dropped): a row test here kept the loop from
    // unrolling, and cO (both halves) then lived on the stack for the whole kernel (288 B; tools/kstats.py).
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
      const auto ix = cO.get_multidimensional_index(i);
      const uint row = r0 + ix[1], tk = row / G4, head = hk * G4 + row % G4;
      if (cO.is_valid_element(i)) {
        const float gate = p.draft ? 1.0f : sigmoid(float(qkvg[size_t(tk) * gs + gofs + head]));
        O[(size_t(tk) * p.Hq + head) * AD + ix[0]] = half(cO[i] / sA[sg][ix[1]] * gate);
        O[(size_t(tk) * p.Hq + head) * AD + AD / 2 + ix[0]] = half(cO2[i] / sA[sg][ix[1]] * gate);
      }
    }
    return;
  }
  const size_t base = (size_t(split) * p.Hkv + hk) * QGS;
  if (hf == 0) ML[base + r] = float2(m_r, l_r);
#pragma clang loop unroll(full)
  for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
    const auto ix = cO.get_multidimensional_index(i);
    if (cO.is_valid_element(i)) {
      Op[(base + r0 + ix[1]) * AD + ix[0]] = half(cO[i]);
      Op[(base + r0 + ix[1]) * AD + AD / 2 + ix[0]] = half(cO2[i]);
    }
  }
}

#define ATTNVSG(name, nsg, rope) template [[host_name(name)]] kernel void attn_verify_sg<nsg, rope>(device const half*, device half*, \
    device half*, device half*, device float2*, constant Dims&, device const int*, device const half*, device half*, device const half*, \
    device const half*, ST_PARAM_T, device const uint4*, uint2, uint, uint, uint);
ATTNVSG("attn_verify_sg", 4, false) ATTNVSG("attn_verify_sg8", 8, false) ATTNVSG("attn_verify_sgr", 4, true)

// O[t][head][d] = gate * merge of the splits' (O, m, l) for row (t, head). Grid M * Hq, D threads.
// Dims.draft: no gate.
kernel void attn_merge_v(device const half* Op [[buffer(0)]], device const float2* ML [[buffer(1)]], device const half* qkvg [[buffer(2)]],
                         device half* O [[buffer(3)]], constant Dims& p [[buffer(4)]], PF_PARAM, uint i [[threadgroup_position_in_grid]],
                         uint d [[thread_index_in_threadgroup]]) {
  if (i >= p.M * p.Hq) { prefetch(pf, p, i - p.M * p.Hq, d, AD, O); return; }
  const uint G4 = p.Hq / p.Hkv, t = i / p.Hq, head = i % p.Hq, hk = head / G4, r = t * G4 + head % G4;
  float mx = -INFINITY;
  for (uint s = 0; s < p.nsplit; ++s) mx = max(mx, ML[(s * p.Hkv + hk) * QGS + r].x);
  float den = 0, num = 0;
  for (uint s = 0; s < p.nsplit; ++s) {
    const float2 ml = ML[(s * p.Hkv + hk) * QGS + r];
    const float w = ml.x == -INFINITY ? 0.0f : exp2(ml.x - mx);
    den += w * ml.y;
    num += w * float(Op[((size_t(s) * p.Hkv + hk) * QGS + r) * AD + d]);
  }
  const float gate = p.draft ? 1.0f : sigmoid(float(qkvg[size_t(t) * (p.Hq * AD + 2 * p.Hkv * AD + p.Hq) + (p.Hq + 2 * p.Hkv) * AD + head]));
  O[(size_t(t) * p.Hq + head) * AD + d] = half(num / den * gate);
}

// ---------------------------------------------------------------- DSpark drafter
// Interleaved RoPE (pairs 2i, 2i + 1) over the whole head, theta from Dims.
inline float rope_il(float xv, threadgroup float* buf, uint d, uint pos, float theta) {
  const float ang = float(pos) * pow(theta, -2.0f * float(d / 2) / float(AD)), c = cos(ang), s = sin(ang);
  return d % 2 == 0 ? xv * c - buf[d + 1] * s : xv * c + buf[d - 1] * s;
}

// Context rows: kv [M][L][k (Hkv D) | v (Hkv D)] (ctx_kv's output) -> every drafter layer's K / V cache
// at positions pos0 + m (k: RMSNorm with that layer's k_norm, then RoPE). Grid (M, L * 2 Hkv), D threads.
// Caches [L][Hkv][Lmax][D]; kn [L][D].
kernel void draft_ctx_kv(device const half* kv [[buffer(0)]], device const half* kn [[buffer(1)]], device half* Kc [[buffer(2)]],
                         device half* Vc [[buffer(3)]], constant Dims& p [[buffer(4)]], ST_PARAM, uint2 g [[threadgroup_position_in_grid]],
                         uint d [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[32], buf[AD];
  const uint m = g.x, l = g.y / (2 * p.Hkv), hh = g.y % (2 * p.Hkv), pos = pos0_of(p, st) + m, L = p.N;
  device const half* row = kv + (size_t(m) * L + l) * 2 * p.Hkv * AD;
  const size_t at = ((size_t(l) * p.Hkv + hh % p.Hkv) * p.Lmax + pos) * AD + d;
  if (hh >= p.Hkv) { Vc[at] = row[hh * AD + d]; return; }
  const float v = row[hh * AD + d];
  const float xv = v * rsqrt(tg_sum(v * v, red, sg, lane, AD / 32) / AD + p.eps) * float(kn[l * AD + d]);
  buf[d] = xv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  Kc[at] = half(rope_il(xv, buf, d, pos, p.theta));
}

// The block's q | k | v [M][Hq D + 2 Hkv D] of drafter layer Dims.K: q heads -> norm, RoPE, grouped Q
// (attn_verify_sg's rows); k -> norm, RoPE, the K cache at pos0 + m; v -> the V cache. Grid (Hq + 2 Hkv, M).
kernel void draft_rope(device const half* qkv [[buffer(0)]], device const half* qn [[buffer(1)]], device const half* kn [[buffer(2)]],
                       device half* Q [[buffer(3)]], device half* Kc [[buffer(4)]], device half* Vc [[buffer(5)]], constant Dims& p [[buffer(6)]],
                       ST_PARAM, PF_PARAM, uint2 g [[threadgroup_position_in_grid]], uint2 ng [[threadgroups_per_grid]],
                       uint d [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (g.y >= p.M) { prefetch(pf, p, (g.y - p.M) * ng.x + g.x, d, AD, Q); return; }
  threadgroup float red[32], buf[AD];
  const uint head = g.x, m = g.y, l = p.K, pos = pos0_of(p, st) + m, G4 = p.Hq / p.Hkv;
  device const half* row = qkv + size_t(m) * (p.Hq + 2 * p.Hkv) * AD;
  if (head >= p.Hq + p.Hkv) {
    const uint hv = head - p.Hq - p.Hkv;
    Vc[((size_t(l) * p.Hkv + hv) * p.Lmax + pos) * AD + d] = row[head * AD + d];
    return;
  }
  const bool is_q = head < p.Hq;
  const float v = row[head * AD + d];
  const float xv = v * rsqrt(tg_sum(v * v, red, sg, lane, AD / 32) / AD + p.eps) * float((is_q ? qn : kn)[l * AD + d]);
  buf[d] = xv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const half out = half(rope_il(xv, buf, d, pos, p.theta));
  if (is_q) Q[(size_t(head / G4) * QGS + m * G4 + head % G4) * AD + d] = out;
  else Kc[((size_t(l) * p.Hkv + head - p.Hq) * p.Lmax + pos) * AD + d] = out;
}

// The best three (value, row) with best_of's order, and an online softmax normalizer (max, sum of exp).
struct Top3 {
  float v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY, m = -INFINITY, s = 0;
  int i1 = 0, i2 = 0, i3 = 0;
  static bool better(float v, int i, float w, int j) { return v > w || (v == w && i < j); }
  void insert(float v, int i) {
    if (better(v, i, v1, i1)) v3 = v2, i3 = i2, v2 = v1, i2 = i1, v1 = v, i1 = i;
    else if (better(v, i, v2, i2)) v3 = v2, i3 = i2, v2 = v, i2 = i;
    else if (better(v, i, v3, i3)) v3 = v, i3 = i;
  }
  void merge(Top3 o) {
    if (o.v1 > -INFINITY) insert(o.v1, o.i1);
    if (o.v2 > -INFINITY) insert(o.v2, o.i2);
    if (o.v3 > -INFINITY) insert(o.v3, o.i3);
    const float M = max(m, o.m);
    s = (m > -INFINITY ? s * exp(m - M) : 0.0f) + (o.m > -INFINITY ? o.s * exp(o.m - M) : 0.0f), m = M;
  }
  Top3 shuffle_down(uint o) const {
    Top3 x;
    x.v1 = simd_shuffle_down(v1, o), x.v2 = simd_shuffle_down(v2, o), x.v3 = simd_shuffle_down(v3, o);
    x.i1 = simd_shuffle_down(i1, o), x.i2 = simd_shuffle_down(i2, o), x.i3 = simd_shuffle_down(i3, o);
    x.m = simd_shuffle_down(m, o), x.s = simd_shuffle_down(s, o);
    return x;
  }
};
// A simdgroup's best three (value, then lower index) of one value per lane, and its softmax normalizer
// relative to the max (valid in every lane)
inline Top3 simd_top3(float v, int i) {
  Top3 t;
  t.v1 = simd_max(v);
  t.i1 = simd_min(v == t.v1 ? i : INT_MAX);
  t.m = t.v1;
  t.s = simd_sum(v > -INFINITY ? exp(v - t.v1) : 0.0f);
  float w = i == t.i1 ? -INFINITY : v;
  t.v2 = simd_max(w);
  t.i2 = simd_min(w == t.v2 && w > -INFINITY ? i : INT_MAX);
  w = i == t.i2 ? -INFINITY : w;
  t.v3 = simd_max(w);
  t.i3 = simd_min(w == t.v3 && w > -INFINITY ? i : INT_MAX);
  if (t.v2 == -INFINITY) t.i2 = 0;
  if (t.v3 == -INFINITY) t.i3 = 0;
  if (t.v1 == -INFINITY) t.i1 = 0, t.m = -INFINITY, t.s = 0;
  return t;
}
inline void top3_store(Top3 a, device float4* part, uint i) {
  part[2 * i] = float4(a.v1, as_type<float>(a.i1), a.v2, as_type<float>(a.i2));
  part[2 * i + 1] = float4(a.m, a.s, a.v3, as_type<float>(a.i3));
}
inline Top3 top3_load(device const float4* part, uint i) {
  const float4 a = part[2 * i], b = part[2 * i + 1];
  Top3 t;
  t.v1 = a.x, t.i1 = as_type<int>(a.y), t.v2 = a.z, t.i2 = as_type<int>(a.w), t.m = b.x, t.s = b.y, t.v3 = b.z, t.i3 = as_type<int>(b.w);
  return t;
}

// Markov step of a chain draft: logits[Dims.M][i] + markov_w2[i] . markov_w1[prev] for the draft vocabulary rows i,
// each 256-row chunk's best three and softmax normalizer to part. prev: the anchor dtok[0] (M = 0), then the chain
// draft tokens[pos0 + M]. markov_w2 is int4 [DV][256], repacked (8 groups of four words per row); markov_w1 fp16
// [V][256]. The last threadgroup to finish (an atomic count in ctr, reset by it) merges the chunks (pick_one): no
// separate dispatch.
inline void pick_one(device const float4* part, uint nch, device const int* dvocab, bool dv, device int* f, device int* tok_out,
                     uint t, uint sg, uint lane, threadgroup Top3* tops);
kernel void markov(device const half* W1 [[buffer(0)]], device const uint4* W2 [[buffer(1)]], device const half* S2 [[buffer(2)]],
                   device const float* logits [[buffer(3)]], device float4* part [[buffer(4)]], device int* tokens [[buffer(5)]],
                   device const int* dtok [[buffer(6)]], device int* info [[buffer(7)]], constant Dims& p [[buffer(8)]],
                   device atomic_uint* ctr [[buffer(9)]], device const int* dvocab [[buffer(10)]], ST_PARAM, PF_PARAM,
                   uint g [[threadgroup_position_in_grid]], uint ngrid [[threadgroups_per_grid]], uint t [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint ng = ngrid - p.pfT;  // the chunks; threadgroups past them prefetch (and are not in the join)
  if (g >= ng) { prefetch(pf, p, g - ng, t, 256, part); return; }
  threadgroup half2 w1[128];  // markov_w1[prev] in the decode's pair order: [group][word][i] = (k = 4w + i, 4w + 16 + i)
  threadgroup Top3 tops[8];
  const uint k = p.M, i = g * 256 + t;
  const uint prev = uint(k == 0 ? dtok[0] : tokens[pos0_of(p, st) + k]);
  if (t < 128) {
    const uint gi = t / 16, w = t / 4 % 4, ii = t % 4, kk = gi * 32 + 4 * w + ii;
    w1[t] = half2(W1[size_t(prev) * 256 + kk], W1[size_t(prev) * 256 + kk + 16]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint row = min(i, p.N - 1);
  float acc = 0;
  for (uint gi = 0; gi < 8; ++gi) {
    const uint4 v = W2[size_t(row) * 8 + gi];
    const float d = S2[size_t(row) * 8 + gi];
    float s = 0;
    for (uint w = 0; w < 4; ++w)
      for (uint ii = 0; ii < 4; ++ii) {  // nibbles ii and ii + 4: k = 4w + ii, 4w + 16 + ii
        const float2 w0 = float2(w1[gi * 16 + w * 4 + ii]);
        const float2 q = float2(as_type<half2>(((v[w] >> (4 * ii)) & 0x000F000Fu) | 0x64006400u)) - 1032.0f;
        s += dot(q, w0);
      }
    acc = fma(d, s, acc);
  }
  const float l = i < p.N ? logits[size_t(k) * p.N + i] : -INFINITY;
  const Top3 x = simd_top3(i < p.N ? l + acc : -INFINITY, int(i));
  if (lane == 0) tops[sg] = x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    Top3 b = tops[0];
    for (uint s = 1; s < 8; ++s) b.merge(tops[s]);
    top3_store(b, part, g);
  }
  threadgroup bool last;
  threadgroup_barrier(mem_flags::mem_device);
  if (t == 0) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    last = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed) == ng - 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!last) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  if (t == 0) atomic_store_explicit(ctr, 0u, memory_order_relaxed);
  pick_one(part, ng, dvocab, p.N != 0 && p.D, info + k * 8, tokens + pos0_of(p, st) + k + 1, t, sg, lane, tops);
}
// The step's chunks (nch of them) merged: its best three tokens (dv: dvocab maps rows to token ids) and their drafter
// probabilities to f = (t1, t2, t3, p1, p2, p3 as float bits), the best to tok_out. Threadgroup of 256.
inline void pick_one(device const float4* part, uint nch, device const int* dvocab, bool dv, device int* f, device int* tok_out,
                     uint t, uint sg, uint lane, threadgroup Top3* tops) {
  Top3 a;
  for (uint i = t; i < nch; i += 256) a.merge(top3_load(part, i));
  for (uint o = 16; o > 0; o /= 2) {
    const Top3 x = a.shuffle_down(o);
    if (lane + o < 32) a.merge(x);
  }
  if (lane == 0) tops[sg] = a;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t != 0) return;
  a = tops[0];
  for (uint s = 1; s < 8; ++s) a.merge(tops[s]);
  const int t1 = dv ? dvocab[a.i1] : a.i1, t2 = dv ? dvocab[a.i2] : a.i2, t3 = dv ? dvocab[a.i3] : a.i3;
  f[0] = t1, f[1] = t2, f[2] = t3;
  f[3] = as_type<int>(exp(a.v1 - a.m) / a.s), f[4] = as_type<int>(exp(a.v2 - a.m) / a.s), f[5] = as_type<int>(exp(a.v3 - a.m) / a.s);
  *tok_out = t1;
}

// Best-first draft tree (--tree): per block position k a Markov step for the frontier, up to BEAM_W nodes of the
// previous step (step 0: the anchor dtok[0]): each frontier token's distribution softmax(logits[k] + markov_w2 .
// markov_w1[prev]) and its best three into the node pool (parent, token, path probability, depth), the BEAM_W
// likeliest of them the next frontier (markov_select / markov_persist below). bm: [BM_N] pool size, [BM_POOL + 4 n]
// pool node (parent pool index or -1, token, path prob bits, depth).
constant constexpr uint BEAM_W = 3;    // frontier nodes per step
constant constexpr uint MK_T = 256;    // markov_persist: threads per threadgroup
constant constexpr uint SL_M = 2048;   // Markov shortlists (markov_select): sl[k] the count, sl[VMAX + k SL_M ..] the rows
constant constexpr uint BM_N = 32, BM_POOL = 64;

// The tree: the `nodes` likeliest pool nodes (ties: the earlier, so a parent before its child) become verify rows
// 1 .. nodes in pool order (by depth: a parent's row before its child's); tokens to tokens[pos0 + row], parent row /
// depth / ancestor mask to tr. One threadgroup of 256 (the pool: <= 256 nodes).
inline void tree_pick(device const int* bm, device int* tokens, device int* tr, uint nodes, uint pos0, uint t,
                      threadgroup float* pp, threadgroup bool* take, threadgroup int* rowof) {  // 256 threads
  const uint n = min(uint(bm[BM_N]), 256u);
  if (t < n) pp[t] = as_type<float>(bm[BM_POOL + 4 * t + 2]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < n) {
    uint rank = 0;
    for (uint c = 0; c < n; ++c) rank += pp[c] > pp[t] || (pp[c] == pp[t] && c < t);
    take[t] = rank < nodes;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < n) {
    int r = 1;
    for (uint c = 0; c < t; ++c) r += take[c];
    rowof[t] = take[t] ? r : -1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) tr[0] = -1, tr[TR_DEPTH] = 0, tr[TR_ANC] = 1;
  if (t >= n || !take[t]) return;
  const int row = rowof[t], par = bm[BM_POOL + 4 * t];
  uint anc = 1u | 1u << row;
  for (int a = par; a >= 0; a = bm[BM_POOL + 4 * a]) anc |= 1u << rowof[a];
  tokens[pos0 + row] = bm[BM_POOL + 4 * t + 1];
  tr[row] = par < 0 ? 0 : rowof[par], tr[TR_DEPTH + row] = bm[BM_POOL + 4 * t + 3] + 1, tr[TR_ANC + row] = int(anc);
}

// An accepted tree path that left the chain (st[ST_MOVED]): its rows st[ST_PATH + i] (depth i =
// 1 .. st[ST_KEPT] - 1 of the cycle at st[ST_PREV]) move to slot depth i, shallower first: K / V of one
// attention layer (grid D x Hkv), the drafter taps (tap_move, grid: row width).
kernel void kv_move(device half* Kc [[buffer(0)]], device half* Vc [[buffer(1)]], constant Dims& p [[buffer(2)]], ST_PARAM,
                    uint2 g [[thread_position_in_grid]]) {
  if (!st[ST_MOVED]) return;
  const size_t base = size_t(g.y) * p.Lmax + st[ST_PREV];
  for (int i = 1; i < st[ST_KEPT]; ++i)
    if (st[ST_PATH + i] != i) {
      const size_t from = (base + st[ST_PATH + i]) * AD + g.x, to = (base + i) * AD + g.x;
      Kc[to] = Kc[from], Vc[to] = Vc[from];
    }
}
kernel void tap_move(device half* tap [[buffer(0)]], constant Dims& p [[buffer(1)]], ST_PARAM, uint i [[thread_position_in_grid]]) {
  if (!st[ST_MOVED] || i >= p.K) return;
  for (int d = 1; d < st[ST_KEPT]; ++d)
    if (st[ST_PATH + d] != d) tap[size_t(d) * p.K + i] = tap[size_t(st[ST_PATH + d]) * p.K + i];
}

// ---------------------------------------------------------------- DFlash2 drafter
// Block-local dynamic conv (2 taps) around each sublayer, on its input (side 0) or output (side 1): per block row m
// and channel i (group g = i / CG), y[m][i] = (base[0][i] + kc[m][side][0][g]) x[m][i] + (base[1][i] + kc[m][side][1][g])
// x[m - 1][i] (row 0, the anchor, has no predecessor). kc [M][2][2][H / CG] (the conv's projection of the normed input,
// by qgemm_vk's "_conv" epilogue, which also applies side 0). The tree: a top-16 candidate selector per block row and
// its 16 x 16 transition lattice (low-rank predecessor x successor), the likeliest paths best-first.

// Residual add of a conv'd sublayer output, then the next norm (the drafter's add_norm with dconv side 1 folded in):
// h[m] += conv(o)[m]; x[m] = rmsnorm(h[m]) w_next. One threadgroup of 256 per row; prefetch threadgroups past p.M.
kernel void add_conv_norm(device const half* o [[buffer(0)]], device float* h [[buffer(1)]], device const half* kc [[buffer(2)]],
                          device const half* w_next [[buffer(3)]], device half* x [[buffer(4)]], constant Dims& p [[buffer(5)]],
                          device const half* base [[buffer(6)]], PF_PARAM, uint m [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  if (m >= p.M) { prefetch(pf, p, m - p.M, t, 256, x); return; }
  threadgroup float red[32];
  const uint NG = p.H / CG;
  device const half* k = kc + m * 4 * NG;
  float hv[8], sh = 0;
  for (uint j = 0; j < 8; ++j) {
    const uint i = t + 256 * j, grp = i / CG;
    float v = (float(base[i]) + float(k[kc_at(grp, 1, 0)])) * float(o[m * p.H + i]);
    if (m > 0) v += (float(base[p.H + i]) + float(k[kc_at(grp, 1, 1)])) * float(o[(m - 1) * p.H + i]);
    hv[j] = h[m * p.H + i] + v;
    h[m * p.H + i] = hv[j];
    sh += hv[j] * hv[j];
  }
  const float inv = rsqrt(tg_sum(sh, red, sg, lane, 8) / p.H + p.eps);
  for (uint j = 0; j < 8; ++j) x[m * p.H + t + 256 * j] = half(hv[j] * inv * float(w_next[t + 256 * j]));
}

// Selector, step 1: per block row k = 1 .. M - 1 (threadgroup k - 1) the SK = 16 likeliest draft-vocabulary rows of
// its logits (ties: lower row) -> cand [M][SK], their logits -> cu [M][SK], and log(their softmax mass) -> cm [M].
// As markov_select: a histogram of max - logit in 1/TB steps finds the fewest whole bins holding >= 16 rows; those
// rows (a few dozen) are ranked exactly. Dims: N = DV, M = block rows. 1024 threads, logits in registers.
constant constexpr uint SK = 16, TOPV = 128, TB = 64, TNB = 1024, TCAP = 1024;  // (TOPV x 1024: the largest draft vocabulary)
kernel void df2_top(device const float* lg [[buffer(0)]], device int* cand [[buffer(1)]], device float* cu [[buffer(2)]],
                    device float* cm [[buffer(3)]], constant Dims& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[32], cv[TCAP];
  threadgroup uint sums[32];
  threadgroup int ci[TCAP];
  threadgroup atomic_uint hist[TNB];
  threadgroup atomic_uint cnt;
  threadgroup uint cut;
  const uint k = tg + 1;
  lg += size_t(k) * p.N;
  float v[TOPV], m = -INFINITY;
  const uint nv = min((p.N + 1023) / 1024, TOPV);
  for (uint r = 0; r < nv; ++r) v[r] = t + 1024 * r < p.N ? lg[t + 1024 * r] : -INFINITY, m = max(m, v[r]);
  m = simd_max(m);
  if (lane == 0) red[sg] = m;
  atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
  if (t == 0) atomic_store_explicit(&cnt, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = simd_max(red[lane]);
  float s = 0;
  for (uint r = 0; r < nv; ++r) {
    s += exp(v[r] - m);
    const float d = (m - v[r]) * float(TB);
    if (d < float(TNB)) atomic_fetch_add_explicit(&hist[uint(d)], 1u, memory_order_relaxed);
  }
  const float lse = m + log(tg_sum(s, red, sg, lane, 32));  // (its barriers also order the histogram)
  const uint h = atomic_load_explicit(&hist[t], memory_order_relaxed), ps = simd_prefix_inclusive_sum(h);
  if (lane == 31) sums[sg] = ps;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint off = simd_prefix_exclusive_sum(sums[lane]);
  const uint incl = ps + simd_shuffle(off, sg);  // rows in bins 0 .. t
  const uint few = simd_sum(uint(incl < SK));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) sums[sg] = few;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    uint c = 0;
    for (uint i = 0; i < 32; ++i) c += sums[i];
    cut = min(c + 1, TNB);  // bins 0 .. c: the first prefix with >= 16 rows
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ct = float(cut);
  for (uint r = 0; r < nv; ++r)
    if ((m - v[r]) * float(TB) < ct) {
      const uint x = atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
      if (x < TCAP) cv[x] = v[r], ci[x] = int(t + 1024 * r);
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n = min(atomic_load_explicit(&cnt, memory_order_relaxed), TCAP);
  float e16 = 0;
  if (t < n) {  // exact rank among the collected rows
    const float a = cv[t];
    const int ai = ci[t];
    uint rank = 0;
    for (uint j = 0; j < n; ++j) rank += cv[j] > a || (cv[j] == a && ci[j] < ai);
    if (rank < SK) cand[k * SK + rank] = ai, cu[k * SK + rank] = a, e16 = exp(a - m);
  }
  if (t >= n && t < SK) cand[k * SK + t] = 0, cu[k * SK + t] = -INFINITY;  // (fewer than 16 rows within range: never in practice)
  e16 = tg_sum(e16, red, sg, lane, 32);
  if (t == 0) cm[k] = m + log(e16) - lse;
}

// Selector, steps 2 + 3 in one dispatch. Step 2, the lattice at block rows k = 1 .. M - 1: for predecessor p (the
// anchor at k = 1, else candidate p of row k - 1) and candidate c of row k, s = cu[k][c] + sum_r P[pred][r] hp[k][r]
// S[c][r]; lp[k][p][c] = log softmax_c(s) + cm[k] (log P(c | p), the top-16 mass times the selector's choice).
// P [V][R] (by token id), S [DV][R] (by draft row), hp [M][R] (selector projection of the final hidden rows).
// Step 3, the draft tree on one simdgroup (shuffles only): exactly the p.K likeliest paths of the lattice (best-first,
// a child only after its parent); verify rows 1 .. K in the order taken: tokens[pos0 + row], parent / depth / ancestor
// mask to tr. Dims: N = selector rank R, M = block rows, K = nodes. 1024 threads; lpo: the lattice (LFM_DUMP).
kernel void df2_select(device const half* P [[buffer(0)]], device const half* S [[buffer(1)]], device const half* hp [[buffer(2)]],
                       device const int* cand [[buffer(3)]], device const float* cu [[buffer(4)]], device const float* cm [[buffer(5)]],
                       device const int* bt [[buffer(6)]], device const int* dvocab [[buffer(7)]], device float* lpo [[buffer(8)]],
                       constant Dims& p [[buffer(9)]], device int* tokens [[buffer(10)]], device int* tr [[buffer(11)]], ST_PARAM,
                       uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float lp[16 * SK * SK];
  threadgroup float nl[32];
  threadgroup int nd[32], nj[32];
  const uint R = p.N, NE = (p.M - 1) * SK * SK;
  for (uint i = t; i < NE; i += 1024) {  // entry i: row k = 1 + i / 256, predecessor pi, candidate c
    const uint k = 1 + i / (SK * SK), pi = (i / SK) % SK, c = i % SK;
    const int pred = k == 1 ? bt[0] : dvocab[cand[(k - 1) * SK + pi]];
    device const half* pr = P + size_t(pred) * R;
    device const half* sr = S + size_t(cand[k * SK + c]) * R;
    device const half* hr = hp + k * R;
    float d = 0;
    for (uint r = 0; r < R; r += 4) {
      const float4 a = float4(*(device const half4*)(pr + r)), h = float4(*(device const half4*)(hr + r)), b = float4(*(device const half4*)(sr + r));
      d += dot(a * h, b);
    }
    const float s = cu[k * SK + c] + d;
    float m = s;
    for (uint o = 8; o > 0; o /= 2) m = max(m, simd_shuffle_xor(m, o));
    float e = exp(s - m);
    for (uint o = 8; o > 0; o /= 2) e += simd_shuffle_xor(e, o);
    const float v = s - m - log(e) + cm[k];
    lp[i] = v, lpo[(k * SK + pi) * SK + c] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  const uint N = min(p.K, 31u), D = p.M - 1, pos0 = pos0_of(p, st);
  if (lane == 0) nl[0] = 0, nd[0] = 0, nj[0] = 0, tr[0] = -1, tr[TR_DEPTH] = 0, tr[TR_ANC] = 1;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  uint used = 0;  // this lane's slots s = lane + 32 q (node a = s / 16, candidate c = s % 16), q < 16
  int anc[32];
  anc[0] = 1;
  for (uint n = 1; n <= N; ++n) {
    float bv = -INFINITY;
    int bs = 0x7fffffff;
    for (uint q = 0; q < 16; ++q) {
      const uint s = lane + 32 * q, a = s / SK, c = s % SK;
      if (a < n && !(used >> q & 1) && uint(nd[a]) < D) {
        const uint k = nd[a] + 1;
        const float v = nl[a] + lp[((k - 1) * SK + (k == 1 ? 0 : nj[a])) * SK + c];
        if (v > bv) bv = v, bs = int(s);
      }
    }
    for (uint o = 16; o > 0; o /= 2) {
      const float ov = simd_shuffle_xor(bv, o);
      const int os = simd_shuffle_xor(bs, o);
      if (ov > bv || (ov == bv && os < bs)) bv = ov, bs = os;
    }
    if (uint(bs) % 32 == lane) used |= 1u << (uint(bs) / 32);
    const uint pa = uint(bs) / SK, pc = uint(bs) % SK, k = nd[pa] + 1;
    anc[n] = anc[pa] | (1 << n);
    if (lane == 0) {
      nl[n] = bv, nd[n] = int(k), nj[n] = int(pc);
      tokens[pos0 + n] = dvocab[cand[k * SK + pc]];
      tr[n] = int(pa), tr[TR_DEPTH + n] = int(k), tr[TR_ANC + n] = anc[n];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---------------------------------------------------------------- sampling (ported from apple-m4-max at 8d3341e)
// With a temperature or a repetition penalty (st[ST_TEMP] / st[ST_PEN] nonzero) the head after the int4 screen
// (head_lo or the head GEMM's epilogue) takes the exact top of each row's distribution:
//   head_seed_k     a bound from the best int4 rows rescored in fp16 (and penalized)
//   head_rescore_k  every row that can reach the bound, rescored in fp16 into a list
//   (a verify: head_full_k instead of the two, on the full fp16 logits of its rows - the screen's bound, E ||x||,
//   is 7 to 10 logits, and at top-k 50 that reaches the bulk of the vocabulary: 10k to 50k rows a row to rescore)
//   topk_list       the list's top SMP_K with the repetition penalty (as llama.cpp's; a verify row's history: its
//                   tree or chain ancestors, then the tokens before the anchor), sorted
//   sample_rows     as llama.cpp: top-k, top-p and min-p on the probabilities at temperature 1, then softmax(z / T)
//                   over what is left -> dp / dt [row][SMP_K]. Not a verify: a draw from it to out[0]
// spec_accept then takes the drafts with the target's distribution (spec_sample).
constexpr constant uint SMP_K = 64;  // the largest top-k

// A uniform in [0, 1) from (seed, position, draw): splitmix64 of the three.
inline float rng_u(uint seed, uint pos, uint draw) {
  ulong z = ((ulong(seed) << 32) | ulong(pos)) * 0x9E3779B97F4A7C15ul + ulong(draw) * 0xD1B54A32D192ED03ul;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
  z ^= z >> 31;
  return float(uint(z >> 40)) * (1.0f / 16777216.0f);
}

inline uint fkey(float f) { const uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : u | 0x80000000u; }
inline float funkey(uint k) { return as_type<float>((k & 0x80000000u) ? k & 0x7FFFFFFFu : ~k); }
// head_seed_k: the SMP_K blocks of 32 rows with the best int4 rows (lo[c].y, its row lo[c].z), those rows rescored
// in fp16 and penalized if in the row's history; the top-k-th largest of these exact values is attained by top-k
// distinct rows, so it bounds the top-k-th largest exact (penalized) logit from below. Also zeroes the row's
// candidate count (head_rescore_k). hb = (bound, ||x||). Grid rows, 1024 threads; Dims: pos0 (a verify: the anchor),
// verify, tree, dyn; nsplit: lo's
// chunk size (0: HC).
constant constexpr uint CAPC = 131072;  // candidates kept a row (head_rescore_k): the whole vocabulary, never full
constant constexpr float DELTA = 20;    // head_seed_k: the margin below the top, in units of T
inline void tg_history(threadgroup int* hist, threadgroup uint& nh, device const int* tokens, device const int* tr,
                       constant Dims& p, device const int* st, uint row) {  // a row's last ST_PEN_N tokens
  const uint N = min(uint(st[ST_PEN_N]), 256u), pos0 = pos0_of(p, st);
  uint n = 0;
  int pos;
  if (p.verify) {
    for (int r = int(row); r > 0 && n < N; r = p.tree ? tr[r] : r - 1) hist[n++] = tokens[pos0 + r];
    pos = int(pos0);
  } else
    pos = int(pos0) - 1;
  for (; pos >= 0 && n < N; --pos) hist[n++] = tokens[pos];
  nh = n;
}
// The same by a whole threadgroup (every thread calls it; barriers inside): thread 0 the row's draft ancestors, then
// a thread a context token.
inline void tg_history_par(threadgroup int* hist, threadgroup uint& nh, device const int* tokens, device const int* tr,
                           constant Dims& p, device const int* st, uint row, uint t) {
  const uint N = min(uint(st[ST_PEN_N]), 256u), pos0 = pos0_of(p, st);
  if (t == 0) {
    uint n = 0;
    if (p.verify)
      for (int r = int(row); r > 0 && n < N; r = p.tree ? tr[r] : r - 1) hist[n++] = tokens[pos0 + r];
    nh = n;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint na = nh;
  const int top = p.verify ? int(pos0) : int(pos0) - 1;  // the newest token before the row's draft path
  if (na + t < N && int(t) <= top) hist[na + t] = tokens[top - int(t)];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) nh = min(N, na + uint(max(top + 1, 0)));
}
inline float penalized(float v, float pen) { return v > 0 ? v / pen : v * pen; }
kernel void head_seed_k(device const float4* lo [[buffer(0)]], device const half* W [[buffer(1)]], device const half* x [[buffer(2)]],
                        device const int* tokens [[buffer(3)]], device const int* tr [[buffer(4)]], device float2* hb [[buffer(5)]],
                        device uint* ccnt [[buffer(6)]], constant Dims& p [[buffer(7)]], ST_PARAM,
                        uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint cnt[32];
  threadgroup float ex[SMP_K];
  threadgroup int stok[SMP_K], hist[256];
  threadgroup uint nh, ns;
  threadgroup float s_L, s_top;
  const uint C = p.nsplit ? p.nsplit : HC, nch = (p.N + C - 1) / C;
  lo += size_t(row) * nch;
  uint key[4];
  for (uint j = 0; j < 4; ++j) key[j] = t + 1024 * j < nch ? fkey(lo[t + 1024 * j].y) : 0u;
  const uint want = min(SMP_K, nch);
  uint T = 0;
  for (int b = 31; b >= 0; --b) {  // the largest T with at least `want` block bests >= T
    const uint c = T | (1u << b);
    uint n = 0;
    for (uint j = 0; j < 4; ++j) n += key[j] >= c;
    n = simd_sum(n);
    if (lane == 0) cnt[sg] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot = 0;
    for (uint q = 0; q < 32; ++q) tot += cnt[q];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tot >= want) T = c;
  }
  if (t == 0) ns = 0, ccnt[row] = 0, s_L = -INFINITY, s_top = -INFINITY;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint pass = 0; pass < 2; ++pass) {  // above T, then at T, up to SMP_K rows
    for (uint j = 0; j < 4; ++j)
      if (pass ? key[j] == T : key[j] > T) {
        const uint i = atomic_fetch_add_explicit((threadgroup atomic_uint*)&ns, 1, memory_order_relaxed);
        if (i < SMP_K) stok[i] = as_type<int>(lo[t + 1024 * j].z);
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint n = min(ns, SMP_K);
  device const half* xr = x + size_t(row) * p.K;
  for (uint j = sg; j < n; j += 32) {  // their fp16 logits: a simdgroup a row
    device const half* w = W + size_t(stok[j]) * p.K;
    float v = 0;
    for (uint k = lane * 8; k < p.K; k += 256) {
      const half4 w0 = *(device const half4*)(w + k), w1 = *(device const half4*)(w + k + 4);
      const half4 x0 = *(device const half4*)(xr + k), x1 = *(device const half4*)(xr + k + 4);
      v += dot(float4(w0), float4(x0)) + dot(float4(w1), float4(x1));
    }
    v = simd_sum(v);
    if (lane == 0) ex[j] = v;
  }
  const float pen = as_type<float>(st[ST_PEN]);
  if (pen != 0) tg_history_par(hist, nh, tokens, tr, p, st, row, t);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (pen != 0 && t < n) {  // a thread a seed row
    bool h = false;
    for (uint i = 0; i < nh; ++i) h = h || hist[i] == stok[t];
    if (h) ex[t] = penalized(ex[t], pen);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint k = min(clamp(uint(st[ST_TOPK]), 1u, SMP_K), n);
  if (t < n) {  // the k-th largest of ex, the largest (ranks are distinct: one thread writes each)
    uint above = 0;
    for (uint i = 0; i < n; ++i) above += ex[i] > ex[t] || (ex[i] == ex[t] && i < t);
    if (above == k - 1) s_L = ex[t];
    if (above == 0) s_top = ex[t];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t != 0) return;
  float L = s_L;
  const float top = s_top;
  // Rows more than DELTA T below the top weigh at most e^-DELTA each against it: leaving them out moves the sampled
  // distribution by at most SMP_K e^-DELTA (1.3e-7) in total variation. Top-p ranks at temperature 1 (sample_rows):
  // then the margin is taken at T >= 1. T 0 (greedy with a penalty): only the exact maximum matters.
  const float temp = as_type<float>(st[ST_TEMP]), top_p = as_type<float>(st[ST_TOPP]);
  const float Tc = top_p < 1 ? max(temp, 1.0f) : temp;
  L = max(L, top - DELTA * Tc);
  hb[row] = float2(L, lo[0].w);
}

// The top SMP_K of a row's candidates (head_rescore_k's list, exact fp16 logits) with the repetition penalty applied
// (a history token missing from the list gets its exact logit here), sorted, as the first of the row's lists of SMP_K
// per 1024-row chunk; the other chunks' lists start at -inf. Grid rows, 1024 threads; Dims as head_seed_k.
// A listed candidate's value; a history token's comes through hv instead (exact and penalized): -inf here.
inline float listed(device const float2* cand, uint i, threadgroup const int* hist, uint nh) {
  const float2 c = cand[i];
  const int tk = as_type<int>(c.y);
  for (uint h = 0; h < nh; ++h)
    if (hist[h] == tk) return -INFINITY;
  return c.x;
}
kernel void topk_list(device float2* cand [[buffer(0)]], device const uint* ccnt [[buffer(1)]], device float2* part [[buffer(2)]],
                      device const half* W [[buffer(3)]], device const half* x [[buffer(4)]], device const int* tokens [[buffer(5)]],
                      device const int* tr [[buffer(6)]], constant Dims& p [[buffer(7)]], ST_PARAM,
                      uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup int hist[256];
  threadgroup float hv[256];
  threadgroup uint nh, cnt[32], ns;
  threadgroup float sv[SMP_K];
  threadgroup int si[SMP_K];
  const uint nchunk = (p.N + 1023) / 1024, n = min(ccnt[row], CAPC);
  cand += size_t(row) * CAPC;
  const float pen = as_type<float>(st[ST_PEN]);
  if (pen != 0) tg_history_par(hist, nh, tokens, tr, p, st, row, t);
  else if (t == 0) nh = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = sg; j < nh; j += 32) {  // each history token once, its exact penalized logit (duplicates and listed
    bool dup = false;                   // ones: -inf here); a simdgroup a token, summed as head_seed_k's
    for (uint i = 0; i < j && !dup; ++i) dup = hist[i] == hist[j];
    float a = 0;
    if (!dup) {
      device const half* w = W + size_t(hist[j]) * p.K;
      device const half* xr = x + size_t(row) * p.K;
      for (uint k = lane * 8; k < p.K; k += 256)
        a += dot(float4(*(device const half4*)(w + k)), float4(*(device const half4*)(xr + k))) +
             dot(float4(*(device const half4*)(w + k + 4)), float4(*(device const half4*)(xr + k + 4)));
    }
    a = simd_sum(a);
    if (lane == 0) hv[j] = dup ? -INFINITY : penalized(a, pen);
  }
  if (nh)  // once: a listed history token's value moves to hv (-inf in the list)
    for (uint i = t; i < n; i += 1024) cand[i].x = listed(cand, i, hist, nh);
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  uint T = 0;
  const uint want = min(SMP_K, n + nh);
  for (int b = 31; b >= 0; --b) {
    const uint c = T | (1u << b);
    uint m = 0;
    for (uint i = t; i < n; i += 1024) m += fkey(cand[i].x) >= c;
    if (t < nh) m += fkey(hv[t]) >= c;
    m = simd_sum(m);
    if (lane == 0) cnt[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot = 0;
    for (uint q = 0; q < 32; ++q) tot += cnt[q];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tot >= want) T = c;
  }
  if (t == 0) ns = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint pass = 0; pass < 2; ++pass) {
    for (uint i = t; i < n; i += 1024) {
      const float v = cand[i].x;
      if (pass ? fkey(v) == T : fkey(v) > T) {
        const uint j = atomic_fetch_add_explicit((threadgroup atomic_uint*)&ns, 1, memory_order_relaxed);
        if (j < SMP_K) sv[j] = v, si[j] = as_type<int>(cand[i].y);
      }
    }
    if (t < nh && (pass ? fkey(hv[t]) == T : fkey(hv[t]) > T) && hv[t] > -INFINITY) {
      const uint j = atomic_fetch_add_explicit((threadgroup atomic_uint*)&ns, 1, memory_order_relaxed);
      if (j < SMP_K) sv[j] = hv[t], si[j] = hist[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint m = min(ns, SMP_K);
  device float2* out = part + size_t(row) * nchunk * SMP_K;
  if (t < SMP_K) {  // rank by value (ties: lower token), the list sorted descending
    float v = t < m ? sv[t] : -INFINITY;
    int tk = t < m ? si[t] : 0x7FFFFFFF;
    uint rank = 0;
    for (uint i = 0; i < m; ++i) rank += sv[i] > v || (sv[i] == v && si[i] < tk);
    if (t < m) out[rank] = float2(v, as_type<float>(tk));
    else out[t] = float2(-INFINITY, as_type<float>(0));
  }
  for (uint c = 1 + t; c < nchunk; c += 1024) out[c * SMP_K] = float2(-INFINITY, as_type<float>(0));
}

// Every row whose upper bound lq + E ||x|| reaches the bound: its fp16 logit and row into the row's candidate list
// (cand, its count ccnt), so topk_list sees the exact top of the distribution. Grid (chunks of HC, rows).
kernel void head_rescore_k(device const float* lq [[buffer(0)]], device const half* E [[buffer(1)]], device const float2* hb [[buffer(2)]],
                           device const half* W [[buffer(3)]], device const half* x [[buffer(4)]], constant Dims& p [[buffer(5)]],
                           device float2* cand [[buffer(6)]], device atomic_uint* ccnt [[buffer(8)]],
                           uint2 gr [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint list[HC + 4];
  threadgroup atomic_uint count;
  const uint g = gr.x;
  lq += size_t(gr.y) * p.N, x += size_t(gr.y) * p.K;
  const float L = hb[gr.y].x, r = hb[gr.y].y;
  const uint i = g * HC + t;
  if (t == 0) atomic_store_explicit(&count, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool keep = i < p.N && lq[i] + float(E[i]) * r >= L;
  if (keep) list[atomic_fetch_add_explicit(&count, 1, memory_order_relaxed)] = i;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n = atomic_load_explicit(&count, memory_order_relaxed);
  threadgroup uint base;
  if (t == 0) base = n ? atomic_fetch_add_explicit(&ccnt[gr.y], n, memory_order_relaxed) : 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  cand += size_t(gr.y) * CAPC;
  for (uint c = 4 * sg; c < n; c += 32) {
    uint row[4];
    for (uint j = 0; j < 4; ++j) row[j] = list[min(c + j, n - 1)];
    float acc[4] = {};
    for (uint k = lane * 8; k < p.K; k += 256) {
      const float4 x0 = float4(*(device const half4*)(x + k)), x1 = float4(*(device const half4*)(x + k + 4));
      for (uint j = 0; j < 4; ++j) {
        device const half4* w = (device const half4*)(W + size_t(row[j]) * p.K + k);
        acc[j] += dot(float4(w[0]), x0) + dot(float4(w[1]), x1);
      }
    }
    for (uint j = 0; j < 4; ++j) {
      const float v = simd_sum(acc[j]);
      if (lane == 0 && c + j < n && base + c + j < CAPC) cand[base + c + j] = float2(v, as_type<float>(int(row[j])));
    }
  }
}

// A verify's rows from their full fp16 logits lg [row][N] (hgemm_vk_f32, the tied embedding): every token that can be
// in the row's top-k into the row's candidate list, for topk_list. The bound: the (k + history)-th largest of the
// 1024 threads' bests (each a distinct token, at most `history` of them penalized: k unpenalized tokens reach it, so
// the k-th largest penalized logit does), and DELTA T below the top as head_seed_k (a penalized top is at least
// min(top, penalized(top))). History tokens below the bound: topk_list scores them itself. cest: the rows the screen
// would have rescored for this row (logit + E ||x|| reaching the bound), for head_mode. Grid rows, 1024 threads.
kernel void head_full_k(device const float* lg [[buffer(0)]], device float2* cand [[buffer(1)]], device uint* ccnt [[buffer(2)]],
                        device const half* E [[buffer(3)]], device const float* xnorm [[buffer(4)]], device uint* cest [[buffer(5)]],
                        constant Dims& p [[buffer(6)]], ST_PARAM,
                        uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint cnt[32];
  threadgroup float red[32];
  threadgroup atomic_uint count;
  lg += size_t(row) * p.N, cand += size_t(row) * CAPC;
  float best = -INFINITY;
  for (uint i = t; i < p.N; i += 1024) best = max(best, lg[i]);
  const uint key = fkey(best);
  const float pen = as_type<float>(st[ST_PEN]);
  const uint k = clamp(uint(st[ST_TOPK]), 1u, SMP_K), nh = pen != 0 ? min(uint(st[ST_PEN_N]), 256u) : 0u;
  const uint want = min(k + nh, min(p.N, 1024u));
  float top = simd_max(best);
  if (lane == 0) red[sg] = top;
  uint T = 0;
  for (int b = 31; b >= 0; --b) {  // the largest T with at least `want` thread bests >= T
    const uint c = T | (1u << b);
    const uint n = simd_sum(uint(key >= c));
    if (lane == 0) cnt[sg] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot = 0;
    for (uint q = 0; q < 32; ++q) tot += cnt[q];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tot >= want) T = c;
  }
  for (uint q = 0; q < 32; ++q) top = max(top, red[q]);
  const float temp = as_type<float>(st[ST_TEMP]), top_p = as_type<float>(st[ST_TOPP]);
  const float Tc = top_p < 1 ? max(temp, 1.0f) : temp;
  const float L = max(funkey(T), (pen != 0 ? min(top, penalized(top, pen)) : top) - DELTA * Tc);
  if (t == 0) atomic_store_explicit(&count, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float r = xnorm[row];
  uint est = 0;
  for (uint i = t; i < p.N; i += 1024) {
    const float v = lg[i];
    if (v >= L) cand[atomic_fetch_add_explicit(&count, 1, memory_order_relaxed)] = float2(v, as_type<float>(int(i)));
    est += v + float(E[i]) * r >= L;
  }
  est = simd_sum(est);
  if (lane == 0) cnt[sg] = est;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t != 0) return;
  ccnt[row] = atomic_load_explicit(&count, memory_order_relaxed);
  uint tot = 0;
  for (uint q = 0; q < 32; ++q) tot += cnt[q];
  cest[row] = tot;
}

// Which head the next sampled verify takes, from this one's rows the screen rescores (ccnt: head_rescore_k's lists; a
// full head's: cest, head_full_k's estimate of them): the screen costs its GEMM, the seeds and 4 KB a row rescored, the full head the
// embedding once (512 MB), whatever the rows; the two meet near HM_FULL rows (EXPERIMENTS.md, "The sampled verify's
// head"). hm: the five dispatches' indirect grids [5][3] (the screen's GEMM, head_seed_k, head_rescore_k; the fp16
// GEMM, head_full_k), a mode's own set and the other's zero; then counters (lfm.mm: HM_NFULL ..). One thread.
// Dims: N the vocabulary, M the verify's rows, K: 1 the screen always, 2 the full head always (LFM_SAMPLED_HEAD).
constant constexpr uint HM_FULL = 100000, HM_SCREEN = 60000;  // to the full head above, back to the screen below (measured)
enum : int { HM_NFULL = 15, HM_N = 16, HM_ROWS = 17 };  // verifies with the full head, verifies; rows the screen rescores (a float sum)
kernel void head_mode(device const uint* ccnt [[buffer(0)]], device const uint* cest [[buffer(1)]], device uint* hm [[buffer(2)]],
                      constant Dims& p [[buffer(3)]]) {
  const bool was = hm[9] != 0;
  uint tot = 0;
  for (uint r = 0; r < p.M; ++r) tot += was ? cest[r] : ccnt[r];
  const bool full = p.K ? p.K == 2 : tot > (was ? HM_SCREEN : HM_FULL);
  const uint tiles = (p.N + 31) / 32, s = full ? 0 : 1, f = full ? 1 : 0;
  hm[0] = s, hm[1] = s * tiles, hm[2] = s;
  hm[3] = s * p.M, hm[4] = s, hm[5] = s;
  hm[6] = s * ((p.N + HC - 1) / HC), hm[7] = s * p.M, hm[8] = s;
  hm[9] = f, hm[10] = f * tiles, hm[11] = f;
  hm[12] = f * p.M, hm[13] = f, hm[14] = f;
  hm[HM_NFULL] += was, hm[HM_N] += 1;
  ((device float*)hm)[HM_ROWS] += float(tot);
}

// Grid rows, 128 threads (a thread a chunk: a vocabulary up to 131072). p.N: the vocabulary, p.verify: a
// verify's rows (distributions only), p.pos0: the position a draw is for.
kernel void sample_rows(device const float2* part [[buffer(0)]], device float* dp [[buffer(1)]], device int* dt [[buffer(2)]],
                        device int* out [[buffer(3)]], constant Dims& p [[buffer(4)]], ST_PARAM,
                        uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float bv[4], sv[SMP_K];
  threadgroup int bi[4], stok[SMP_K];
  const uint nchunk = (p.N + 1023) / 1024, k = clamp(uint(st[ST_TOPK]), 1u, SMP_K);
  device const float2* mine = part + (size_t(row) * nchunk + t) * SMP_K;
  uint at = 0;
  float head = t < nchunk ? mine[0].x : -INFINITY;
  for (uint r = 0; r < k; ++r) {  // a k-way merge of the chunks' sorted lists: the best head, k times
    float best = head;
    int idx = int(t);
    for (uint o = 16; o > 0; o /= 2) best_of(best, idx, simd_shuffle_down(best, o), simd_shuffle_down(idx, o));
    if (lane == 0) bv[sg] = best, bi[sg] = idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    best = bv[0], idx = bi[0];
    for (uint q = 1; q < 4; ++q) best_of(best, idx, bv[q], bi[q]);
    if (int(t) == idx) {
      sv[r] = head, stok[r] = as_type<int>(mine[at].y);
      head = ++at < SMP_K ? mine[at].x : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t != 0) return;
  const float T = as_type<float>(st[ST_TEMP]), top_p = as_type<float>(st[ST_TOPP]), min_p = as_type<float>(st[ST_MINP]);
  const float z0 = sv[0];
  // Tokens more than DELTA T below the top are left out here, whatever list they came in (the screen's lists hold
  // some of them, the full head's none: head_seed_k, head_full_k), so a row's distribution does not depend on the
  // head that made its list; they weigh e^-DELTA each against the top (head_seed_k's note).
  uint kk = k;
  for (const float cut = z0 - DELTA * (top_p < 1 ? max(T, 1.0f) : T); kk > 1 && !(sv[kk - 1] >= cut);) --kk;
  float s1 = 0;
  for (uint i = 0; i < kk; ++i) s1 += exp(sv[i] - z0);
  uint keep = kk;
  if (top_p < 1) {
    float cum = 0;
    for (uint i = 0; i < kk; ++i)
      if ((cum += exp(sv[i] - z0) / s1) >= top_p) { keep = i + 1; break; }
  }
  if (min_p > 0)
    for (uint i = 1; i < keep; ++i)
      if (exp(sv[i] - z0) < min_p) { keep = i; break; }
  float w[SMP_K], sum = 0;
  for (uint i = 0; i < keep; ++i) sum += w[i] = T > 0 ? exp((sv[i] - z0) / T) : float(i == 0);
  for (uint i = 0; i < SMP_K; ++i) {
    dp[row * SMP_K + i] = i < keep ? w[i] / sum : 0;
    dt[row * SMP_K + i] = i < keep ? stok[i] : -1;
  }
  if (p.verify) return;
  const float u = rng_u(uint(st[ST_SEED]), p.pos0, 0) * sum;
  float cum = 0;
  uint pick = keep - 1;
  for (uint i = 0; i < keep; ++i)
    if ((cum += w[i]) > u) { pick = i; break; }
  out[0] = stok[pick];
}

// Sampling: the drafts are certain (a point mass each), so a draft x after row r is kept with probability p_r(x);
// a rejected one leaves p_r without x (renormalized) for the next child, and a row whose children are all rejected
// draws its token from what is left (speculative sampling with deterministic drafts, over a tree as in SpecInfer).
// tk: the verify rows' tokens (tk[r] = tokens[c + r]), par: each row's parent.
inline int spec_sample(device const int* sw, threadgroup const int* tk, threadgroup const int* par, device const float* dp,
                       device const int* dt, int B, int c, thread int* path, thread int& acc) {
  const uint seed = uint(sw[ST_SEED]);
  int row = 0;
  for (;;) {
    device const float* pr = dp + row * SMP_K;
    device const int* tkr = dt + row * SMP_K;
    float gone = 0;  // the probability of the children rejected so far
    bool rej[SMP_K] = {};
    int next = -1;
    for (int r = 1, draw = 0; r <= B && next < 0; ++r) {
      if (par[r] != row) continue;
      const int x = tk[r];
      uint i = 0;
      while (i < SMP_K && tkr[i] >= 0 && tkr[i] != x) ++i;
      const float px = i < SMP_K && tkr[i] == x && !rej[i] ? pr[i] : 0;
      if (px > 0 && rng_u(seed, uint(c + acc + 1), uint(draw++)) * (1 - gone) < px) next = r;
      else if (px > 0) rej[i] = true, gone += px;
    }
    if (next >= 0) {
      row = path[++acc] = next;
      continue;
    }
    const float u = rng_u(seed, uint(c + acc + 1), 100) * (1 - gone);  // the residual: p_row without the rejected
    float cum = 0;
    int pick = -1;
    for (uint i = 0; i < SMP_K && tkr[i] >= 0; ++i)
      if (!rej[i]) {
        pick = tkr[i];
        if ((cum += pr[i]) > u) break;
      }
    return pick;
  }
}

// ---------------------------------------------------------------- speculative cycles queued on the GPU
// The end of a cycle: keep the drafts the verify agrees with (chain: the longest matching prefix;
// tree: follow the rows whose token is the target's greedy token after their parent), write the
// verify's next token after them, advance the state to the next anchor. Dims.M: draft rows. One thread.
kernel void spec_accept(device int* sw [[buffer(0)]], device int* tokens [[buffer(1)]], device const int* vout [[buffer(2)]],
                        device const int* tr [[buffer(3)]], device int* dtok [[buffer(4)]], constant Dims& p [[buffer(5)]],
                        device const float* dp [[buffer(6)]], device const int* dt [[buffer(7)]],
                        uint t [[thread_position_in_grid]]) {
  // 32 threads load what the decision reads (independent loads in parallel), thread 0 decides
  threadgroup int tk[VMAX + 1], vo[VMAX], par[VMAX], s_c, s_stop, s_done, s_lim, s_eos;
  if (t == 0) s_c = sw[ST_ANCHOR], s_stop = sw[ST_STOP], s_done = sw[ST_DONE], s_lim = sw[ST_LIMIT], s_eos = sw[ST_EOS];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int B = int(p.M), c = s_c;
  if (s_stop) return;
  if (int(t) <= B) tk[t] = tokens[c + t];
  if (int(t) < VMAX) vo[t] = vout[t], par[t] = p.tree ? tr[t] : int(t) - 1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t != 0) return;
  int acc = 0, row = 0, path[VMAX];
  int sampled = -1;
  if (sw[ST_TEMP] || sw[ST_PEN]) {  // sampling (greedy with a penalty: one-hot distributions, the same path)
    sampled = spec_sample(sw, tk, par, dp, dt, B, c, path, acc);
    row = acc ? path[acc] : 0;
    if (p.tree)
      for (int i = 1; i <= acc; ++i) tokens[c + i] = tk[path[i]];
  } else if (p.tree) {
    for (bool more = true; more;) {
      more = false;
      for (int r = 1; r <= B; ++r)
        if (par[r] == row && tk[r] == vo[row]) { row = path[++acc] = r, more = true; break; }
    }
    for (int i = 1; i <= acc; ++i) tokens[c + i] = tk[path[i]];
  } else
    while (acc < B && tk[1 + acc] == vo[acc]) row = ++acc;
  const int next = sampled >= 0 ? sampled : vo[row];
  tokens[c + acc + 1] = next;
  int done = s_done, stop = 0;
  for (int i = 1; i <= acc + 1; ++i)
    if (++done >= s_lim || (i <= acc ? tk[p.tree ? path[i] : i] : next) == s_eos) { stop = 1; break; }
  const bool moved = p.tree && row != acc;
  if (p.tree)
    for (int i = 0; i <= acc; ++i) sw[ST_PATH + i] = i ? path[i] : 0;
  sw[ST_STOP] = stop, sw[ST_DONE] = done, sw[ST_PREV] = c, sw[ST_KEPT] = acc + 1, sw[ST_MOVED] = moved, sw[ST_ANCHOR] = c + acc + 1;
  sw[ST_CYCLES] += 1, sw[ST_ACCEPTED] += acc + 1, sw[ST_OFFCHAIN] += moved;
  sw[ST_HIST + acc] += 1;  // histogram of accepted drafts per cycle
  dtok[0] = next;
}

// Shortlist Markov: markov_select keeps, per block position k (a threadgroup each), the rows of the
// draft vocabulary whose base logit is among the ~SL_M largest (a histogram of max - logit in 1/SL_BIN steps;
// whole bins only: at most SL_M rows, ties and order deterministic); the counts at sl[k], the rows at
// sl[VMAX + k SL_M ..]. markov_persist then scores each step's frontier on its position's shortlist only (the
// distribution normalized over it): SL_M / 256 threadgroups instead of the whole vocabulary. Drafts only: the verify keeps the output exact.
constant constexpr uint SL_BIN = 32, SL_NB = 1024, SL_NV = 128;  // (SL_NV x 1024: the largest draft vocabulary)
kernel void markov_select(device const float* logits [[buffer(0)]], device int* sl [[buffer(1)]], constant Dims& p [[buffer(2)]],
                          uint k [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[32];
  threadgroup uint sums[32];
  threadgroup atomic_uint hist[SL_NB];
  threadgroup atomic_uint cnt;
  threadgroup uint cut;
  device const float* l = logits + size_t(k) * p.N;
  float v[SL_NV];  // this thread's logits (rows t, t + 1024, ..)
  float m = -INFINITY;
  const uint nv = min((p.N + 1023) / 1024, SL_NV);
  for (uint r = 0; r < nv; ++r) v[r] = t + 1024 * r < p.N ? l[t + 1024 * r] : -INFINITY, m = max(m, v[r]);
  m = simd_max(m);
  if (lane == 0) red[sg] = m;
  atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
  if (t == 0) atomic_store_explicit(&cnt, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = simd_max(red[lane]);
  for (uint r = 0; r < nv; ++r) {
    const float d = (m - v[r]) * float(SL_BIN);
    if (d < float(SL_NB)) atomic_fetch_add_explicit(&hist[uint(d)], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint h = atomic_load_explicit(&hist[t], memory_order_relaxed), ps = simd_prefix_inclusive_sum(h);
  if (lane == 31) sums[sg] = ps;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint off = simd_prefix_exclusive_sum(sums[lane]);
  const uint incl = ps + simd_shuffle(off, sg);  // rows in bins 0 .. t
  const uint ok = simd_sum(uint(incl <= uint(SL_M)));
  if (lane == 0) sums[sg] = ok;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    uint c = 0;
    for (uint s = 0; s < 32; ++s) c += sums[s];
    cut = max(c, 1u);  // bins 0 .. cut - 1 (one bin at least: its rows up to SL_M, in no fixed order - rare)
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint ct = cut;
  for (uint r = 0; r < nv; ++r) {
    const float d = (m - v[r]) * float(SL_BIN);
    if (d < float(ct)) {
      const uint x = atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
      if (x < uint(SL_M)) sl[VMAX + k * SL_M + x] = int(t + 1024 * r);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) sl[k] = int(min(atomic_load_explicit(&cnt, memory_order_relaxed), uint(SL_M)));
}

// All the shortlist Markov steps in one dispatch of SL_M / 256 threadgroups (all resident): per step each
// threadgroup scores its 256 shortlist rows for the frontier and stores its top three per node; a device-wide
// barrier; then every threadgroup merges the partials and picks the next frontier itself (same inputs, same
// result), threadgroup 0 also writing the pool and then picking the tree (tree_pick). ctr[0]: barrier arrivals, ctr[1]: exits (the last resets both).
kernel void markov_persist(device const half* W1 [[buffer(0)]], device const uint4* W2 [[buffer(1)]], device const half* S2 [[buffer(2)]],
                           device const float* logits [[buffer(3)]], device float4* part [[buffer(4)]], device int* bm [[buffer(5)]],
                           device const int* dtok [[buffer(6)]], constant Dims& p [[buffer(7)]],
                           device atomic_uint* ctr [[buffer(9)]], device const int* dvocab [[buffer(10)]], device const int* sl [[buffer(11)]],
                           device int* tokens [[buffer(12)]], device int* tr [[buffer(13)]], ST_PARAM, uint g [[threadgroup_position_in_grid]], uint ng [[threadgroups_per_grid]], uint t [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half2 w1[BEAM_W][128];
  threadgroup Top3 tops[BEAM_W][MK_T / 32];
  threadgroup int fr[BEAM_W][3];  // frontier: pool index, token, path prob bits
  threadgroup int pick[BEAM_W][6];
  threadgroup uint nft;
  // The repetition penalty in the drafts too (the target's own, on the drafter's logits): a frontier node's history is
  // its draft path (fpath, depth k) and the tokens before the draft (hist: the anchor, then the context, newest first),
  // ST_PEN_N in all, as the verify row's (tg_history).
  threadgroup int hist[MK_T], fpath[BEAM_W][VMAX];
  threadgroup uint hbits[8];  // which (token & 255) occur in hist: most rows skip the search
  const float pen = as_type<float>(st[ST_PEN]);
  const bool dopen = pen != 0 && pen != 1;
  const uint PN = min(uint(st[ST_PEN_N]), uint(MK_T));
  if (dopen) {
    const uint pos0 = pos0_of(p, st);
    hist[t] = t == 0 ? dtok[0] : t < PN && pos0 >= t ? tokens[pos0 - t] : -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 8) {
      uint w = 0;
      for (uint j = 0; j < PN; ++j)
        if (hist[j] >= 0 && (uint(hist[j]) >> 5 & 7) == t) w |= 1u << (uint(hist[j]) & 31);
      hbits[t] = w;
    }
  }
  uint n = 0;  // pool size (thread 0)
  const uint i = g * MK_T + t;
  bool valid = i < uint(sl[0]);  // this step's row, its markov_w2 words, scales and base logit: loaded a step ahead
  uint row = valid ? uint(sl[VMAX + i]) : 0;
  int rtok = dopen && valid ? (p.D ? dvocab[row] : int(row)) : -2;
  uint4 wv[8];
  half ws[8];
  for (uint gi = 0; gi < 8; ++gi) wv[gi] = W2[size_t(row) * 8 + gi], ws[gi] = S2[size_t(row) * 8 + gi];
  float l = valid ? logits[row] : -INFINITY;
  for (uint k = 0; k < p.M; ++k) {
    const uint nf = k == 0 ? 1 : nft;
    if (t < 128) {
      const uint gi = t / 16, w = t / 4 % 4, ii = t % 4, kk = gi * 32 + 4 * w + ii;
      for (uint c = 0; c < BEAM_W; ++c) {
        device const half* r = W1 + size_t(k == 0 ? dtok[0] : fr[min(c, nf - 1)][1]) * 256;
        w1[c][t] = c < nf ? half2(r[kk], r[kk + 16]) : half2(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[BEAM_W];
    for (uint c = 0; c < BEAM_W; ++c) acc[c] = 0;
    for (uint gi = 0; gi < 8; ++gi) {
      const uint4 v = wv[gi];
      const float d = ws[gi];
      half s[BEAM_W];
      for (uint c = 0; c < BEAM_W; ++c) s[c] = 0;
      for (uint w = 0; w < 4; ++w) {
        uint4 u[BEAM_W];
        for (uint c = 0; c < BEAM_W; ++c) u[c] = ((threadgroup const uint4*)w1[c])[gi * 4 + w];
        for (uint ii = 0; ii < 4; ++ii) {
          const half2 q = as_type<half2>(((v[w] >> (4 * ii)) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
          for (uint c = 0; c < BEAM_W; ++c) s[c] += dot(q, as_type<half2>(u[c][ii]));
        }
      }
      for (uint c = 0; c < BEAM_W; ++c) acc[c] = fma(d, float(s[c]), acc[c]);
    }
    bool inctx = false;  // this row's token among the tokens before the draft still in the window
    if (dopen && valid && (hbits[uint(rtok) >> 5 & 7] >> (uint(rtok) & 31) & 1))
      for (uint j = 0; j + k < PN; ++j) inctx = inctx || hist[j] == rtok;
    for (uint c = 0; c < nf; ++c) {
      float v = l + acc[c];
      if (dopen && valid) {
        bool h = inctx;
        for (uint j = 0; j < k; ++j) h = h || fpath[c][j] == rtok;
        if (h) v = penalized(v, pen);
      }
      const Top3 x = simd_top3(valid ? v : -INFINITY, int(row));
      if (lane == 0) tops[c][sg] = x;
    }
    if (k + 1 < p.M) {  // the next step's row (its shortlist does not depend on this step)
      valid = i < uint(sl[k + 1]);
      row = valid ? uint(sl[VMAX + (k + 1) * SL_M + i]) : 0;
      rtok = dopen && valid ? (p.D ? dvocab[row] : int(row)) : -2;
      for (uint gi = 0; gi < 8; ++gi) wv[gi] = W2[size_t(row) * 8 + gi], ws[gi] = S2[size_t(row) * 8 + gi];
      l = valid ? logits[size_t(k + 1) * p.N + row] : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float4* pk = part + 2 * BEAM_W * ng * k;  // (per step: no reuse while others still read)
    if (t < nf) {
      Top3 b = tops[t][0];
      for (uint s = 1; s < MK_T / 32; ++s) b.merge(tops[t][s]);
      top3_store(b, pk + 2 * t * ng, g);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (t == 0) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
      while (atomic_load_explicit(ctr, memory_order_relaxed) < (k + 1) * ng) {}
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (sg < nf) {  // simdgroup c: node c's best three over the threadgroups
      device const float4* pc = pk + 2 * sg * ng;
      Top3 a;
      for (uint j = lane; j < ng; j += 32) a.merge(top3_load(pc, j));
      for (uint o = 16; o > 0; o /= 2) {
        const Top3 x = a.shuffle_down(o);
        if (lane + o < 32) a.merge(x);
      }
      if (lane == 0) {
        threadgroup int* f = pick[sg];
        f[0] = p.D ? dvocab[a.i1] : a.i1, f[1] = p.D ? dvocab[a.i2] : a.i2, f[2] = p.D ? dvocab[a.i3] : a.i3;
        f[3] = as_type<int>(exp(a.v1 - a.m) / a.s), f[4] = as_type<int>(exp(a.v2 - a.m) / a.s), f[5] = as_type<int>(exp(a.v3 - a.m) / a.s);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      float kp[3 * BEAM_W];
      int kt[3 * BEAM_W], kn[3 * BEAM_W];
      uint m = 0;
      for (uint c = 0; c < nf; ++c) {
        const int par = k == 0 ? -1 : fr[c][0];
        const float pp = k == 0 ? 1.0f : as_type<float>(fr[c][2]);
        for (uint a = 0; a < 3; ++a, ++m, ++n) {
          kp[m] = pp * as_type<float>(pick[c][3 + a]), kt[m] = pick[c][a], kn[m] = int(n);
          if (g == 0) {
            device int* q = bm + BM_POOL + 4 * n;
            q[0] = par, q[1] = pick[c][a], q[2] = as_type<int>(kp[m]), q[3] = int(k);
          }
        }
      }
      const uint nn = min(uint(BEAM_W), m);
      uint taken = 0;
      int np[BEAM_W][VMAX];  // the new frontier's draft paths (candidate b's parent: frontier node b / 3)
      for (uint j = 0; j < nn; ++j) {
        uint b = 0;
        float bp = -1;
        for (uint x = 0; x < m; ++x)
          if (!(taken >> x & 1) && kp[x] > bp) b = x, bp = kp[x];
        taken |= 1u << b;
        fr[j][0] = kn[b], fr[j][1] = kt[b], fr[j][2] = as_type<int>(kp[b]);
        if (dopen) {
          for (uint d = 0; d < k; ++d) np[j][d] = fpath[b / 3][d];
          np[j][k] = kt[b];
        }
      }
      if (dopen)
        for (uint j = 0; j < nn; ++j)
          for (uint d = 0; d <= k; ++d) fpath[j][d] = np[j][d];
      nft = nn;
      if (g == 0 && k + 1 == p.M) bm[BM_N] = int(n);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t == 0 && atomic_fetch_add_explicit(ctr + 1, 1u, memory_order_relaxed) == ng - 1)
    atomic_store_explicit(ctr, 0u, memory_order_relaxed), atomic_store_explicit(ctr + 1, 0u, memory_order_relaxed);
  if (g != 0) return;  // threadgroup 0: the tree (p.K nodes)
  threadgroup float pp[256];
  threadgroup bool take[256];
  threadgroup int rowof[256];
  threadgroup_barrier(mem_flags::mem_device);
  tree_pick(bm, tokens, tr, p.K, pos0_of(p, st), t, pp, take, rowof);
}
