// lfm (apple-m5-max/lfm3-vl): batch-size-1 inference for LiquidAI LFM3-VL on the Apple M5 (Metal 4): pictures through
// the vision tower (vision.h), the conversation through the language model, with DSpark speculative decoding. The
// language model's engine is apple-m5-max/lfm3-dense's (its EXPERIMENTS.md has every measurement behind it).
//
//   lfm MODEL.bin --vision VISION.bin --image FILE,W,H,HB,WB --tokens 1,2,3 ...   (a picture: raw uint8 RGB, W x H; the
//     processor's grid HB x WB, lfm.py picture; the prompt's <|image|> rows (HB / 32) (WB / 32) of them, lfm.py vl_ids)
//   lfm MODEL.bin --vision VISION.bin --serve ...   ("image FILE W H HB WB" lines before a request line, ENGINE.md)
//
//   lfm MODEL.bin --tokens 1,2,3 [-n 128] [--eos ID] [--ctx 4096] [--warmup]   (greedy decoding)
//   lfm MODEL.bin ... --draft DRAFT.bin [--tree [--nodes N]]   (DSpark speculative decoding: chain, or a draft tree)
//   lfm MODEL.bin ... --draft DFLASH2.bin --tree [--nodes N]   (a DFlash2 drafter: its selector's tree; DSpark is faster)
//   lfm MODEL.bin ... --temp T [--top-k K --top-p P --min-p P --seed S --repeat-penalty R --repeat-last-n N]  (sampling)
//   lfm MODEL.bin --serve [--ctx N] [--draft D [--tree]]  (requests on stdin, ENGINE.md); lfm --capabilities
//   --ane-auto PATTERN, or --chunk C [--ane-ffn PATTERN --gpu-share K]: the prefill split with the Neural Engine (Split)
// Measuring and checking:
//   lfm MODEL.bin --bench 512 128                         (random 512-token prompt, 128 tokens)
//   lfm MODEL.bin --bench 512 1 --bench-verify 1,8,16     (GPU time of one forward over M tokens)
//   lfm MODEL.bin --bench 512 1 [--bench-verify M] --profile   (GPU time per kernel / matmul weight of a
//     forward at the prompt's end, each run alone; --profile-prefill: of the prompt's prefill)
//   lfm MODEL.bin --bench 512 1 --draft D --bench-cycle   (GPU time of the parts of a speculative cycle)
//   lfm MODEL.bin --tokens ... -n 1 --verify-test 8       (an 8-row verify against 8 decode steps)
//   lfm MODEL.bin --tokens ... --dump-logits FILE         (the prefill's last logits, fp32)
//   --full-head: the full fp16 lm_head instead of the int4 screen (same tokens).
//   lfm MODEL.bin --tokens ... -n 512 --draft D --tree --capture C.gputrace   (Xcode GPU trace of cycle 20
//     of the real run - or of that decode step without --draft - its dispatches labeled "phase | key" as in
//     --profile; the run goes on with one cycle queued, same tokens)
//   python3 ../lfm3-dense/experiments/tools/kstats.py [kernel ...]   (registers and stack / spill bytes per kernel, no Xcode)
//
// MODEL.bin and DRAFT.bin come from `lfm.py convert` (QAD Q4_0 target: symmetric int4,
// groups of 32, fp16 embedding; a --sym --group 32 drafter). Token ids go to stdout one per line;
// timings go to stderr in apple-m4-max's format. The int4 codes are repacked at load (repack_q4). An fp16 target
// (format fp16) works too; every target file has the int4 head screen ("head", "head.err").
//
// Speculative decoding: a cycle commits the last verify's accepted inputs (conv states), runs the
// drafter (context: the last verify's taps; block: [anchor, mask x (B - 1)]), verifies the anchor and
// the drafts (a chain, or the tree's nodes) in one forward and accepts on the GPU (spec_accept). Every
// kernel of a cycle takes its positions from the cycle state st, so cycles run queued two ahead and the
// CPU only streams finished tokens.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreML/CoreML.h>
#include <thread>
#include <poll.h>
#include <memory>
#include <mach-o/dyld.h>
#include <mach/mach_time.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "vision.h"

[[noreturn]] static void die(const std::string& msg) {
  fprintf(stderr, "lfm: %s\n", msg.c_str());
  exit(1);
}

static double now() {
  static mach_timebase_info_data_t tb = [] { mach_timebase_info_data_t t; mach_timebase_info(&t); return t; }();
  return double(mach_absolute_time()) * tb.numer / tb.denom * 1e-9;
}

struct Dims {  // lfm.metal
  uint32_t H, N, K, M, pos0, Lmax, Hq, Hkv, D, window, rot;
  float theta, eps;
  uint32_t nsplit, verify, dyn, tree, tapN, tapK, draft;
  uint32_t pfN, pfT;
  uint32_t xn;
};
constexpr int VMAX = 32;  // lfm.metal: largest verify, tree-row stride
enum { ST_ANCHOR = 0, ST_PREV = 1, ST_KEPT = 2, ST_MOVED = 4, ST_DONE = 6, ST_STOP = 7, ST_CYCLES = 8, ST_ACCEPTED = 9,
       ST_OFFCHAIN = 10, ST_LIMIT = 11, ST_EOS = 12, ST_PATH = 16, ST_HIST = 40,
       ST_TEMP = 56, ST_TOPK = 57, ST_SEED = 58, ST_TOPP = 59, ST_MINP = 60, ST_PEN = 61, ST_PEN_N = 62 };  // sampling (lfm.metal)
enum { TR_DEPTH = VMAX, TR_ANC = 2 * VMAX };

// ------------------------------------------------------------------ model file
// A text header (key value lines, "tensor NAME OFFSET BYTES" lines, "end"), then
// tensors at 256-byte aligned offsets; the file is padded to 16 KiB, so it is
// mapped and wrapped in a Metal buffer without a copy.
struct Model {
  std::map<std::string, std::string> cfg;
  std::map<std::string, size_t> off, bytes;
  id<MTLBuffer> buf;
  id<MTLBuffer> wq;                 // the int4 codes, repacked (repack_q4)
  std::map<std::string, size_t> qoff;
  id<MTLBuffer> wt, st;             // tile-major codes and scales for the tensor-unit GEMMs (repack_tile)
  std::map<std::string, size_t> toff, soff;
  int H, L, Hq, Hkv, D, I, V, window, group;
  float eps;
  std::string types;  // per layer: c = conv, f = full attention, s = sliding attention

  int i(const char* k) const { return std::stoi(cfg.at(k)); }
  bool q4(const std::string& name) const { return off.count(name + ".scales"); }
  size_t at(const std::string& name) const {
    auto it = off.find(name);
    if (it == off.end()) die("tensor missing: " + name);
    return it->second;
  }
};

static Model load(id<MTLDevice> dev, const char* path) {
  const int fd = open(path, O_RDONLY);
  if (fd < 0) die(std::string("cannot open ") + path);
  const size_t size = lseek(fd, 0, SEEK_END);
  void* p = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
  close(fd);
  if (p == MAP_FAILED) die("mmap failed");
  Model m;
  std::istringstream hdr(std::string((const char*)p, strnlen((const char*)p, 1 << 20)));
  std::string line;
  std::getline(hdr, line);
  if (line != "LFM1") die("not an lfm model file");
  while (std::getline(hdr, line) && line != "end") {
    std::istringstream ls(line);
    std::string k;
    ls >> k;
    if (k == "tensor") {
      std::string name;
      size_t o, n;
      ls >> name >> o >> n;
      m.off[name] = o, m.bytes[name] = n;
    } else {
      std::string v;
      ls >> v;
      m.cfg[k] = v;
    }
  }
  m.buf = [dev newBufferWithBytesNoCopy:p length:size options:MTLResourceStorageModeShared deallocator:nil];
  if (!m.buf) die("cannot wrap the model file in a Metal buffer");
  m.H = m.i("hidden"), m.L = m.i("layers"), m.Hq = m.i("heads"), m.Hkv = m.i("kv_heads"), m.D = m.i("head_dim");
  m.I = m.i("intermediate"), m.V = m.i("vocab"), m.window = m.i("window"), m.eps = std::stof(m.cfg["eps"]);
  m.types = m.cfg["layer_types"];
  m.group = m.cfg.count("group") ? m.i("group") : 0;
  return m;
}

// ------------------------------------------------------------------ engine
struct Engine {
  id<MTLDevice> dev;
  id<MTLCommandQueue> q;
  std::map<std::string, id<MTLComputePipelineState>> k;
  Model m;
  int Lmax, QKVG, nconv = 0;
  static constexpr int HC = 256;       // rows per head chunk (lfm.metal)
  static constexpr int MAX_SPLIT = 32;  // attention key splits
  // Kernel shapes (measured, see EXPERIMENTS.md)
  int qv_r = 2, qv_s = 4;      // decode matvec: rows per simdgroup, simdgroups per threadgroup
  int qk_r = 2, qk_s = 8;      // decode matvec, N <= 2048: split K (rows per threadgroup, simdgroups)
  int split_keys = 64;         // decode attention: keys per split
  int res_n = 1024;            // threads of a decode residual_norm (prefill rows: 256)
  int vres_n = 1024;           // threads of a verify residual_norm row
  int hvk_s = 16, hvk_k = 32, hvk_t = 32;  // fp16 GEMM (M <= 16): simdgroups along K, K per tensor op, columns per threadgroup
  int hvn_s = 16, hvn_k = 32, hvn_t = 32;  // the same for N <= 4096 (more, narrower threadgroups)
  int hgm32_s = 8;             // fp16 GEMM, 17 .. 32 rows (32 x 32 tiles, K 32 per tensor op): simdgroups along K
  int hgm_s = 4;               // fp16 prefill GEMM (64 x 32 tiles): simdgroups along K
  int vk_s[2] = {8, 4}, vk_n[2] = {2, 2}, vk_t[2] = {32, 32};  // verify GEMM (M <= 16), [narrow, wide (N > 8192)]: simdgroups
                                                             // splitting K, groups per call, column tiles per threadgroup
  int head32_s = 4;            // a verify's head of 17 .. 32 rows (32-row tiles, 2 groups per call): simdgroups along K
  int pm_s[4] = {8, 4, 4, 4};  // short-prompt GEMM: simdgroups splitting K for [32-row, wide 32-row, 64-row, wide 64-row] tiles
  int pm_t32 = 32;             // up to this many rows: 32-row tiles
  int pm_max = 128;            // rows up to which short prompts take it
  // Prefetch (verify): the upcoming matmuls' weight ranges in read order; latency-bound kernels (norms,
  // attention, its merge) take a byte budget from the front with extra threadgroups that read it into the
  // system cache; a matmul drops its own range.
  struct Range { std::string w; id<MTLBuffer> b; size_t off, len; };
  std::deque<Range> pfq;
  bool pf_on = false;
  size_t pf_budget[7] = {1u << 20, 6u << 20, 2u << 20, 0, 0, 0, 0};  // bytes: norm, attention, merge,
                                                                                        // rope, conv, Markov step, verify matmul's tail (measured)
  void pf_plan(const Model& mm, const std::string& w) {
    if (!mm.q4(w)) pfq.push_back({w, mm.buf, mm.at(w), mm.bytes.at(w)});  // an fp16 matrix (an fp16 target)
    else pfq.push_back({w, mm.wt, mm.toff.at(w), size_t((kdim_n(mm, w) + 31) / 32) * (kdim(mm, w) / 32) * 512});
  }
  void pf_drop(const std::string& w) {
    while (!pfq.empty() && pfq.front().w == w) pfq.pop_front();
  }
  // Up to the budget's bytes from the front into d (pfN, pfT: threadgroups for chunks of `chunk` bytes;
  // `per`: round pfT up to a multiple of it); returns the extra threadgroups. pf_bind binds the range at
  // buffer 29 after set().
  id<MTLBuffer> pf_b = nil;
  size_t pf_o = 0;
  int pf_take(Dims& d, int which, size_t chunk, int per = 1) {
    d.pfN = d.pfT = 0, pf_b = nil;
    if (!pf_on || pfq.empty() || !pf_budget[which]) return 0;
    Range& r = pfq.front();
    const size_t n = std::min(pf_budget[which], r.len);
    pf_b = r.b, pf_o = r.off;
    d.pfN = uint32_t(n / 16), d.pfT = uint32_t(((n + chunk - 1) / chunk + per - 1) / per * per);
    r.off += n, r.len -= n;
    if (!r.len) pfq.pop_front();
    return int(d.pfT);
  }
  void pf_bind(id<MTLComputeCommandEncoder> e) {
    if (pf_b) [e setBuffer:pf_b offset:pf_o atIndex:29];
  }
  int add_tg = 256;   // drafter norms: threads per row
  int conv_tg = 128;  // verify short conv: threads per threadgroup
  int vsplit = 32;    // verify / draft attention: keys per split
  bool fuse_rope = false;  // a target verify of <= 16 rows: q / k norm + RoPE inside the attention, no qk_rope (fp16 targets)
  static constexpr int SL_M = 2048, MK_T = 256;  // lfm.metal: Markov shortlist rows, markov_persist's threads per threadgroup
  id<MTLBuffer> xnb;  // ||x|| per row of the last norm (the head's bounds)
  id<MTLBuffer> h, x, bcx, y, o, qkvg, Q, att, ff, logits, dlogits, bm, slb, part, tokens, Op, ML, cstate, lo, hb;
  id<MTLBuffer> emb_rows, emb_feat;  // --embeds: prompt rows whose embedding is given (a VL model's image / video features)
  int n_emb = 0;
  // DFlash2 drafter: a dynamic conv around its sublayers (conv coefficients dkc, the conv'd input dxc), and the
  // selector's top-16 candidates per block row and their lattice (dhp, dcand, dcu, dcm, dlp) for the tree
  bool df2 = false;
  id<MTLBuffer> dkc, dxc, dhp, dcand, dcu, dcm, dlp;
  size_t conv_base = 0;  // a "_conv" matmul: its base kernel's offset in dm.buf
  bool screen = false;  // exact greedy head from the int4 screen (the file has "head" and "head.err")
  id<MTLBuffer> kvK, kvV;            // the target's K / V caches, [attention layer][Hkv][Lmax][D] each
  std::vector<size_t> kc;             // per layer: byte offset of its K (and V) cache (attention layers)
  int nattn = 0;
  std::vector<int> ci;                // conv layer index of each layer (-1: attention)
  // speculative decoding
  Model dm;  // DSpark drafter
  bool spec = false;
  int block = 0, mask = 0, DV = 0;
  std::vector<int> taps;
  id<MTLBuffer> tap, dtok, vout, cgated, st, chain_tr, dK, dV, dqn, dkn, mpart, info, mctr;
  // Draft tree (--tree): the verify rows are the `nodes` likeliest nodes of a best-first tree (markov_persist),
  // their parent / depth / ancestors in tr.
  bool tree = false;
  int nodes = 0;
  id<MTLBuffer> tr;
  int vrows() const { return (tree ? nodes : block) + 1; }  // verify rows of a cycle
  id<MTLBuffer> rows_tr() const { return tree ? tr : chain_tr; }
  bool cyc = false;  // encoding a queued cycle: positions from st
  // Sampling (ported from apple-m4-max at 8d3341e): a temperature or a repetition penalty takes each row's exact top
  // from the int4 screen, then sample_rows (lfm.metal); spec_accept keeps the target's distribution over the tree.
  bool sampling = false;
  // A sampled verify's head: from the int4 screen (few rows to rescore) or the full fp16 logits (many), chosen on
  // the GPU from the cycle before (head_mode, lfm.metal); hmode: the two heads' indirect dispatch grids, and counters.
  // LFM_SAMPLED_HEAD=screen | full: one of them always (A/B).
  enum { HM_NFULL = 15, HM_N = 16, HM_ROWS = 17 };  // (lfm.metal)
  id<MTLBuffer> hmode, cest;
  int hmode_rows = 0;
  const int head_forced = [] { const char* v = getenv("LFM_SAMPLED_HEAD"); return !v ? 0 : !strcmp(v, "screen") ? 1 : !strcmp(v, "full") ? 2 : 0; }();
  void head_mode_reset(int rows) {  // (nothing queued) the screen first, the counters zero
    const uint32_t tiles = (m.V + 31) / 32, f = head_forced == 2, s = !f;
    const uint32_t g[15] = {s, s * tiles, s, s * rows, s, s, s * uint32_t((m.V + HC - 1) / HC), s * rows, s, f, f * tiles, f, f * rows, f, f};
    memset(hmode.contents, 0, hmode.length);
    memcpy(hmode.contents, g, sizeof g);
    hmode_rows = rows;
  }
  static constexpr int SK = 64;  // the largest top-k (SMP_K in lfm.metal)
  id<MTLBuffer> sdp, sdt, spart, cand, ccnt, lo32;  // each row's distribution (probabilities, tokens); the chunks' top-k
  int head_pos0 = 0;  // the forward's pos0 (a verify's sampling head: the penalty's history)
  float s_temp = 0, s_top_p = 1, s_min_p = 0, s_pen = 1;
  int s_top_k = 50, s_pen_n = 64;
  unsigned s_seed = 0;
  void set_sampling(float T, int top_k, unsigned seed, float top_p, float min_p, float pen = 1, int pen_n = 64) {
    s_temp = T > 0 ? T : 0, s_top_k = std::clamp(top_k, 1, int(SK)), s_seed = seed, s_top_p = top_p, s_min_p = min_p;
    s_pen = pen > 0 ? pen : 1, s_pen_n = std::clamp(pen_n, 1, 256);
    sampling = s_temp > 0 || s_pen != 1;
    write_sampling();
  }
  void write_sampling() {  // into the cycle state (again after anything clears it)
    int* sw = (int*)st.contents;
    const float pen = s_pen != 1 ? s_pen : 0;
    memcpy(&sw[ST_TEMP], &s_temp, 4), sw[ST_TOPK] = s_top_k, sw[ST_SEED] = int(s_seed);
    memcpy(&sw[ST_TOPP], &s_top_p, 4), memcpy(&sw[ST_MINP], &s_min_p, 4), memcpy(&sw[ST_PEN], &pen, 4), sw[ST_PEN_N] = s_pen_n;
  }
  int c_max = 0;     // the largest anchor position a queued cycle can have (grids that depend on it)

  id<MTLBuffer> alloc(size_t bytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
    if (!b) die("out of memory");
    memset(b.contents, 0, b.length);  // attention reads padding keys: keep them finite
    return b;
  }
  void pipeline(id<MTLLibrary> lib, const std::string& key, const std::string& name) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@(name.c_str())];
    MTLComputePipelineDescriptor* pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = fn, pd.label = @(key.c_str());
    k[key] = fn ? [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone reflection:nil error:&err] : nil;
    if (!k[key]) die("pipeline " + name);
  }

  Engine(const char* path, int ctx, int mmax, const char* draft = nullptr) {
    dev = MTLCreateSystemDefaultDevice();
    q = [dev newCommandQueue];
    char exe[4096];
    uint32_t n = sizeof(exe);
    _NSGetExecutablePath(exe, &n);
    std::string dir(exe);
    dir = dir.substr(0, dir.find_last_of('/'));
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:@((dir + "/lfm.metal").c_str()) encoding:NSUTF8StringEncoding error:&err];
    if (!src) die("lfm.metal not found next to the executable");
    m = load(dev, path);
    const bool f16 = m.cfg["format"] == "fp16" && !m.q4("L0.w13") && m.q4("head") && m.off.count("head.err");  // fp16 target
    if (!f16 && (m.group != 32 || m.cfg["format"] != "int4" || m.q4("embed") || !m.q4("L0.w13") || m.off.count("L0.w13.biases")))
      die("this engine runs the QAD Q4_0 target (symmetric int4, groups of 32, fp16 embedding), or an fp16 one with the head screen");
    if (m.D != 128 || m.Hq != 4 * m.Hkv || m.H != 2048) die("unsupported model shape");
    fuse_rope = f16;  // (int4: a tie in real runs; fp16: -0.55% per cycle)
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion4_0;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) die(std::string("kernel compilation failed: ") + err.localizedDescription.UTF8String);
    const std::string qv = "_" + std::to_string(qv_r) + "_" + std::to_string(qv_s), qk = "_" + std::to_string(qk_r) + "_" + std::to_string(qk_s);
    for (const char* epi : {"", "_swiglu", "_f32"}) pipeline(lib, std::string("qgemv") + epi, std::string("qgemv") + epi + qv);
    for (const char* epi : {"", "_swiglu"}) pipeline(lib, std::string("qgemv_k") + epi, std::string("qgemv_k") + epi + qk);
    // prefill GEMM: 32 x 32 tiles, 2 groups per call; 64 x 32 for N >= 8192
    for (const char* epi : {"", "_swiglu"}) {
      pipeline(lib, std::string("qgemm") + epi, std::string("qgemm_r_32_32_4_2") + epi);
      pipeline(lib, std::string("qgemm_wide") + epi, std::string("qgemm_r_64_32_4_1") + epi);
    }
    const std::string h32 = "qgemm_vk_" + std::to_string(head32_s) + "_2_m32";  // a verify's head, 17 .. 32 rows
    pipeline(lib, "qgemm_vk_m32_wide_f32", h32 + "_f32"), pipeline(lib, "qgemm_vk_m32_wide_head", h32 + "_head");
    for (const char* epi : {"", "_swiglu"}) {  // short prompts (17 .. 128 rows): split-K tiles of 32 / 64 rows
      pipeline(lib, std::string("qgemm_vk_m32") + epi, "qgemm_vk_" + std::to_string(pm_s[0]) + "_2_m32" + epi);
      pipeline(lib, std::string("qgemm_vk_m32_wide") + epi, "qgemm_vk_" + std::to_string(pm_s[1]) + "_2_m32" + epi);
      pipeline(lib, std::string("qgemm_vk_m64") + epi, "qgemm_vk_" + std::to_string(pm_s[2]) + "_2_m64" + epi);
      pipeline(lib, std::string("qgemm_vk_m64_wide") + epi, "qgemm_vk_" + std::to_string(pm_s[3]) + "_2_m64" + epi);
    }
    pipeline(lib, "hgemm_vk_f32", "hgemm_vk_16_32_32_f32");  // a sampled verify's lm_head (the fp16 embedding), float logits
    for (const char* epi : {"", "_swiglu"}) {  // fp16 weights
      pipeline(lib, std::string("hgemm_vk") + epi, "hgemm_vk_" + std::to_string(hvk_s) + "_" + std::to_string(hvk_k) + "_" + std::to_string(hvk_t) + epi);
      pipeline(lib, std::string("hgemm_vn") + epi, "hgemm_vk_" + std::to_string(hvn_s) + "_" + std::to_string(hvn_k) + "_" + std::to_string(hvn_t) + epi);
      pipeline(lib, std::string("hgemm_m32") + epi, "hgemm_vk_" + std::to_string(hgm32_s) + "_32_32_m32" + epi);
      pipeline(lib, std::string("hgemm_m64") + epi, "hgemm_vk_" + std::to_string(hgm_s) + "_32_32_m64" + epi);
    }
    // Verify GEMM (M <= 16): split K, 8 simdgroups x 2 groups (narrow), 4 x 2 (N > 8192); the head's with head_lo's work
    pipeline(lib, "qgemm_vk_conv", "qgemm_vk_8_2_32_conv");  // DFlash2's conv projection (+ the input-side conv)
    pipeline(lib, "qgemm_vk_wide_head", "qgemm_vk_" + std::to_string(vk_s[1]) + "_" + std::to_string(vk_n[1]) + "_" + std::to_string(vk_t[1]) + "_head");
    for (const char* epi : {"", "_swiglu", "_f32"})
      for (int wd : {0, 1})
        pipeline(lib, std::string("qgemm_vk") + (wd ? "_wide" : "") + epi,
                 "qgemm_vk_" + std::to_string(vk_s[wd]) + "_" + std::to_string(vk_n[wd]) + "_" + std::to_string(vk_t[wd]) + epi);
    pipeline(lib, "residual_norm", "residual_norm_" + std::to_string(res_n));
    pipeline(lib, "residual_norm_pf", "residual_norm_256");
    pipeline(lib, "residual_norm_v", "residual_norm_" + std::to_string(vres_n));
    for (const char* name : {"repack_q4", "repack_tile", "embed", "embed_rows", "rmsnorm", "rmsnorm_h", "add_norm", "gemv_f32", "short_conv",
                             "short_conv_verify", "conv_commit", "short_conv_prefill", "conv_state", "qk_rope", "attn_dec", "attn_merge",
                             "attn_prefill", "attn_verify_sg", "attn_verify_sg8", "attn_verify_sgr", "attn_merge_v", "kv_move", "tap_move",
                             "argmax_part", "argmax_final", "head_lo", "head_bound", "head_rescore", "draft_ctx_kv", "draft_rope", "markov",
                             "markov_select", "markov_persist", "add_conv_norm", "df2_top", "df2_select", "spec_accept", "head_seed_k", "head_rescore_k", "head_full_k", "head_mode", "topk_list", "sample_rows"})
      pipeline(lib, name, name);
    Lmax = ctx + 64;  // keys are read in blocks of up to 32 past the last position
    QKVG = m.Hq * m.D + 2 * m.Hkv * m.D + m.Hq;
    const size_t R = (std::max(mmax, VMAX) + 255) / 256 * 256;  // rows of the activation buffers (prefill tiles of up to 256 rows)
    h = alloc(R * m.H * 4), x = alloc(R * m.H * 2), bcx = alloc(R * 3 * m.H * 2), y = alloc(R * m.H * 2), o = alloc(R * m.H * 2);
    qkvg = alloc(R * QKVG * 2), Q = alloc(R * m.Hq * m.D * 2), att = alloc(R * m.Hq * m.D * 2), ff = alloc(R * m.I * 2);
    logits = alloc(size_t(VMAX) * m.V * 4), part = alloc(size_t(VMAX) * (m.V / HC + 1) * 8), tokens = alloc(size_t(ctx + 16) * 4);
    xnb = alloc(R * 4), lo = alloc(size_t(VMAX) * (m.V / 32 + 1) * 16), hb = alloc(VMAX * 8), screen = m.off.count("head.err");
    Op = alloc(size_t(MAX_SPLIT) * m.Hkv * 4 * VMAX * m.D * 4), ML = alloc(size_t(MAX_SPLIT) * m.Hkv * 4 * VMAX * 8);  // (verify layout; holds decode's)
    for (int l = 0; l < m.L; ++l) {
      const bool attn = m.types[l] != 'c';
      kc.push_back(attn ? size_t(nattn) * m.Hkv * Lmax * m.D * 2 : 0);
      nattn += attn;
      ci.push_back(attn ? -1 : nconv++);
    }
    kvK = alloc(size_t(nattn) * m.Hkv * Lmax * m.D * 2), kvV = alloc(size_t(nattn) * m.Hkv * Lmax * m.D * 2);
    cstate = alloc(size_t(nconv) * 6 * m.H * 2), cgated = alloc(size_t(nconv) * VMAX * m.H * 2);
    vout = alloc(VMAX * 4), st = alloc(64 * 4), chain_tr = alloc(3 * VMAX * 4);
    hmode = alloc(32 * 4), cest = alloc(VMAX * 4);
    cand = alloc(size_t(VMAX) * 131072 * 8), ccnt = alloc(VMAX * 4), lo32 = alloc(size_t(VMAX) * (m.V / 32 + 1) * 16);  // (CAPC in lfm.metal)
    sdp = alloc(VMAX * SK * 4), sdt = alloc(VMAX * SK * 4), spart = alloc(size_t(VMAX) * ((m.V + 1023) / 1024) * SK * 8);
    int* ct = (int*)chain_tr.contents;
    for (int r = 0; r < VMAX; ++r) ct[r] = r - 1, ct[TR_DEPTH + r] = r, ct[TR_ANC + r] = int((2u << r) - 1);
    repack(m);
    if (draft) {
      dm = load(dev, draft);
      df2 = dm.cfg.count("arch") && dm.cfg["arch"] == "dflash2";
      if (dm.cfg["kind"] != "draft" || dm.H != m.H || dm.V != m.V || dm.D != 128 || dm.group != 32 || dm.off.count("fc.biases") ||
          !dm.off.count("lm_head") ||
          (df2 ? dm.i("conv_taps") != 2 || dm.i("conv_group") != 16 || dm.cfg["conv_layout"] != "tile8" || dm.i("sel_top_k") != 16 ||
                     dm.i("sel_rank") % 4
               : !dm.q4("markov_w2") || dm.i("markov_rank") != 256))
        die("not a symmetric int4 (group 32) DSpark / DFlash2 (2 conv taps, groups of 16, top-16 selector) drafter for this model");
      spec = true, block = dm.i("block"), mask = dm.i("mask");
      DV = dm.cfg.count("draft_vocab") ? dm.i("draft_vocab") : m.V;
      std::stringstream ss(dm.cfg["taps"]);
      for (std::string t; std::getline(ss, t, ',');) taps.push_back(std::stoi(t));
      if (block + 1 > VMAX || taps.size() != 5 || dm.Hq != 4 * dm.Hkv) die("unsupported drafter shape");
      if (DV > 131072) die("a draft vocabulary of up to 131072 rows (markov_select, df2_top)");
      tap = alloc(R * taps.size() * m.H * 2), dtok = alloc(VMAX * 4);
      dK = alloc(size_t(dm.L) * dm.Hkv * Lmax * dm.D * 2), dV = alloc(size_t(dm.L) * dm.Hkv * Lmax * dm.D * 2);
      dqn = alloc(size_t(dm.L) * dm.D * 2), dkn = alloc(size_t(dm.L) * dm.D * 2);
      for (int l = 0; l < dm.L; ++l) {  // the layers' q / k norms side by side
        memcpy((char*)dqn.contents + l * dm.D * 2, (char*)dm.buf.contents + dm.at("L" + std::to_string(l) + ".q_norm"), dm.D * 2);
        memcpy((char*)dkn.contents + l * dm.D * 2, (char*)dm.buf.contents + dm.at("L" + std::to_string(l) + ".k_norm"), dm.D * 2);
      }
      dlogits = alloc(size_t(block) * DV * 4);  // the drafter block's logits
      if (df2) {
        if (block > 16) die("DFlash2: blocks of up to 16 (the conv projection's 16-row tiles)");
        dkc = alloc(VMAX * 4 * (m.H / 16) * 2), dxc = alloc(VMAX * m.H * 2);
        dhp = alloc(VMAX * dm.i("sel_rank") * 2), dcand = alloc(VMAX * 16 * 4), dcu = alloc(VMAX * 16 * 4), dcm = alloc(VMAX * 4);
        dlp = alloc(VMAX * 16 * 16 * 4);
      }
      bm = alloc(4096 * 4), slb = alloc(size_t(VMAX) * (SL_M + 1) * 4);  // best-first pool; shortlists: counts, rows
      mctr = alloc(16), mpart = alloc(size_t(VMAX + 4) * (DV / 64 + 1) * 32), info = alloc(size_t(VMAX + 4) * 8 * 4), tr = alloc(3 * VMAX * 4);
      repack(dm);
    }
  }

  // The N (rows) of an int4 matrix
  static int kdim_n(const Model& mm, const std::string& name) { return int(mm.bytes.at(name + ".scales") / 2 / (kdim(mm, name) / 32)); }
  // The K (columns) of an int4 matrix, by name (the model file stores no shapes).
  static int kdim(const Model& mm, const std::string& name) {
    const std::string w = name[0] == 'L' ? name.substr(name.find('.') + 1) : name;
    if (w == "w2") return mm.I;
    if (w == "o_proj") return mm.Hq * mm.D;
    if (w == "fc") return 5 * mm.H;
    if (w == "markov_w2") return mm.i("markov_rank");
    if (w == "in_proj" || w == "out_proj" || w == "qkvg" || w == "qkv" || w == "w13" || w == "head" || w == "lm_head" || w == "ctx_kv" ||
        w == "embed" || w == "aconv" || w == "mconv" || w == "sel_h")
      return mm.H;
    die("unknown int4 matrix " + name);
  }

  // Every int4 matrix's codes into mm.wq, in the repacked order (repack_q4 in lfm.metal), and the tile-major copy
  // (repack_tile).
  void repack(Model& mm) {
    size_t total = 0;
    for (auto& [name, off] : mm.off)
      if (mm.q4(name)) mm.qoff[name] = total, total += (mm.bytes.at(name) + 255) / 256 * 256;
    mm.wq = [dev newBufferWithLength:total options:MTLResourceStorageModePrivate];
    if (!mm.wq) die("out of memory");
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:k["repack_q4"]];
    for (auto& [name, o] : mm.qoff) {
      const uint32_t n = uint32_t(mm.bytes.at(name) / 16);
      [e setBuffer:mm.buf offset:mm.at(name) atIndex:0];
      [e setBuffer:mm.wq offset:o atIndex:1];
      [e setBytes:&n length:4 atIndex:2];
      [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // the tile-major copy: per 32-row tile and group, 512 bytes of codes and 64 of scales
    size_t tw = 0, ts = 0;
    std::map<std::string, std::pair<uint32_t, uint32_t>> nk;  // rows, groups per row
    for (auto& [name, o] : mm.qoff) {
      const size_t groups = mm.bytes.at(name + ".scales") / 2;  // rows x groups per row
      const uint32_t ng = uint32_t(kdim(mm, name) / 32);
      const uint32_t N = uint32_t(groups / ng), tiles = (N + 31) / 32;
      nk[name] = {N, ng};
      mm.toff[name] = tw, mm.soff[name] = ts;
      tw += size_t(tiles) * ng * 512, ts += size_t(tiles) * ng * 64;
    }
    mm.wt = [dev newBufferWithLength:tw options:MTLResourceStorageModePrivate];
    mm.st = [dev newBufferWithLength:ts options:MTLResourceStorageModePrivate];
    if (!mm.wt || !mm.st) die("out of memory");
    [e setComputePipelineState:k["repack_tile"]];
    for (auto& [name, o] : mm.qoff) {
      const uint32_t v[2] = {nk[name].first, nk[name].second};
      [e setBuffer:mm.wq offset:o atIndex:0];
      [e setBuffer:mm.buf offset:mm.at(name + ".scales") atIndex:1];
      [e setBuffer:mm.wt offset:mm.toff[name] atIndex:2];
      [e setBuffer:mm.st offset:mm.soff[name] atIndex:3];
      [e setBytes:v length:8 atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake((v[0] + 31) / 32, v[1], 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
  }

  Dims dims(int N = 0, int K = 0, int pos0 = 0, int M = 1) const {
    Dims d{};
    d.H = m.H, d.N = N, d.K = K, d.M = M, d.pos0 = pos0, d.Lmax = Lmax, d.Hq = m.Hq, d.Hkv = m.Hkv, d.D = m.D, d.eps = m.eps, d.nsplit = 1;
    return d;
  }

  // Profiling (--profile): every dispatch has a key, its kernel or "mm WEIGHT" for a matmul;
  // with `only` set, just the dispatches of that key run. census collects keys, counts and weight bytes.
  std::string tag, only;
  bool active = true;
  bool labels = false, grouped = false;  // labels (--capture): each dispatch in a debug group named by its key (as --profile)
  struct Census { int n = 0; size_t bytes = 0; };
  std::map<std::string, Census>* census = nullptr;

  void set(id<MTLComputeCommandEncoder> e, const char* kernel, std::initializer_list<std::pair<id<MTLBuffer>, size_t>> bufs,
           const Dims& d) {
    active = true;
    if (census || !only.empty()) {
      const std::string key = tag.empty() ? kernel : tag;
      if (census) ++(*census)[key].n;
      active = only.empty() || key == only;
    }
    if (labels) [e pushDebugGroup:@(((phase.empty() ? "" : phase + " | ") + (tag.empty() ? std::string(kernel) : tag)).c_str())], grouped = true;
    [e setComputePipelineState:k[kernel]];
    int i = 0;
    for (auto& [b, off] : bufs) [e setBuffer:b offset:off atIndex:i++];
    [e setBytes:&d length:sizeof(d) atIndex:i];
    [e setBuffer:st offset:0 atIndex:30];  // the cycle state (kernels with ST_PARAM)
  }
  std::string phase;  // a label for the dispatches that follow (draft / verify / ...)
  void go(id<MTLComputeCommandEncoder> e, MTLSize grid, MTLSize tg) {
    if (active) [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    if (grouped) [e popDebugGroup], grouped = false;
    tag.clear();
  }
  void go_ind(id<MTLComputeCommandEncoder> e, int i, MTLSize tg) {  // the grid from hmode's i-th entry (head_mode)
    if (active) [e dispatchThreadgroupsWithIndirectBuffer:hmode indirectBufferOffset:size_t(i) * 12 threadsPerThreadgroup:tg];
    if (grouped) [e popDebugGroup], grouped = false;
    tag.clear();
  }
  void profile_tag(const Model& mm, const std::string& w) {
    if (census || !only.empty()) {
      tag = std::string(&mm == &dm ? "mm draft " : "mm ") + (w[0] == 'L' ? w.substr(w.find('.') + 1) : w);
      if (census) (*census)[tag].bytes += mm.bytes.at(w) + (mm.q4(w) ? mm.bytes.at(w + ".scales") : 0);
    }
  }

  // Y[M][N] = X[M][K] W^T, weights w of model mm (int4, or fp16: an fp16 target); epi "", "_swiglu" (silu(y[2i])
  // y[2i + 1], N / 2 outputs), "_f32" (int4 only). M = 1: matrix-vector kernels; M <= 16: split-K tensor-unit GEMM
  // (a verify, each weight read once); M <= 128: split-K tiles of 32 or 64 rows; else the prefill GEMM (tensor units).
  void matmul(id<MTLComputeCommandEncoder> e, const Model& mm, const std::string& w, id<MTLBuffer> in, size_t in_off,
              id<MTLBuffer> out, int M, int N, int K, const char* epi = "", size_t out_off = 0) {
    const bool f32w = !strcmp(epi, "_f32") && N > 8192;  // a 32-row tile with a float output (the head)
    if (M > 16 && M <= VMAX && !strcmp(epi, "_f32") && !f32w) {  // (no 32-row tiles with a float output) two verify GEMMs
      matmul(e, mm, w, in, in_off, out, 16, N, K, epi, out_off);
      matmul(e, mm, w, in, in_off + size_t(16) * K * 2, out, M - 16, N, K, epi, out_off + size_t(16) * N * 4);
      return;
    }
    pf_drop(w);
    profile_tag(mm, w);
    if (!mm.q4(w)) {  // fp16 weights (an fp16 target)
      if (!strcmp(epi, "_f32") || N % 2 || N < 64 || K % 256) die("fp16 matmul: half output, N even and >= 64, K a multiple of 256");
      const std::pair<id<MTLBuffer>, size_t> wf{mm.buf, mm.at(w)};
      if (M <= 16) {  // (decode too: the tensor op's idle rows cost nothing, its reads beat a GEMV's)
        const bool nw = N <= 4096;  // narrow
        set(e, (std::string(nw ? "hgemm_vn" : "hgemm_vk") + epi).c_str(), {{in, in_off}, wf, {out, out_off}}, dims(N, K, 0, M));
        go(e, MTLSizeMake(1, (N + (nw ? hvn_t : hvk_t) - 1) / (nw ? hvn_t : hvk_t), 1), MTLSizeMake(32 * (nw ? hvn_s : hvk_s), 1, 1));
      } else {  // row tiles of 32 (a verify) or 64 (prefill)
        const bool v = M <= 32;  // a verify: 32 x 32 tiles
        const int tm = v ? 32 : 64, sgk = v ? hgm32_s : hgm_s;
        set(e, (std::string("hgemm_m") + (v ? "32" : "64") + epi).c_str(), {{in, in_off}, wf, {out, out_off}}, dims(N, K, 0, M));
        go(e, MTLSizeMake((M + tm - 1) / tm, (N + 31) / 32, 1), MTLSizeMake(32 * sgk, 1, 1));
      }
      return;
    }
    const std::pair<id<MTLBuffer>, size_t> wb{mm.wq, mm.qoff.at(w)}, sb{mm.buf, mm.at(w + ".scales")};
    Dims d = dims(N, K, 0, M);
    if (M == 1) {
      if (N <= 2048 && strcmp(epi, "_f32")) {
        set(e, (std::string("qgemv_k") + epi).c_str(), {wb, sb, {in, in_off}, {out, 0}}, d);
        go(e, MTLSizeMake(N / qk_r, 1, 1), MTLSizeMake(32 * qk_s, 1, 1));
      } else {
        set(e, (std::string("qgemv") + epi).c_str(), {wb, sb, {in, in_off}, {out, 0}}, d);
        go(e, MTLSizeMake(N / (qv_r * qv_s), 1, 1), MTLSizeMake(32 * qv_s, 1, 1));
      }
    } else if (M <= 16) {
      const bool wd = N > 8192;
      set(e, (std::string("qgemm_vk") + (wd ? "_wide" : "") + epi).c_str(), {{in, in_off}, {mm.wt, mm.toff.at(w)}, {mm.st, mm.soff.at(w)}, {out, out_off}}, d);
      if (!strcmp(epi, "_conv")) {  // DFlash2: the base kernel and the conv'd input (buffers 5, 7)
        if (wd) die("_conv: the narrow verify GEMM only");
        [e setBuffer:dm.buf offset:conv_base atIndex:5];
        [e setBuffer:dxc offset:0 atIndex:7];
      }
      go(e, MTLSizeMake(1, (N + vk_t[wd] - 1) / vk_t[wd], 1), MTLSizeMake(32 * vk_s[wd], 1, 1));
    } else if (M <= pm_max && (strcmp(epi, "_f32") || (f32w && M <= 32))) {  // a short prompt: split-K tiles of 32 or 64 rows
      const bool wd = N > 8192;
      const int tm = M <= pm_t32 || f32w ? 32 : 64;
      set(e, ("qgemm_vk_m" + std::to_string(tm) + (wd ? "_wide" : "") + epi).c_str(), {{in, in_off}, {mm.wt, mm.toff.at(w)}, {mm.st, mm.soff.at(w)}, {out, out_off}}, d);
      go(e, MTLSizeMake((M + tm - 1) / tm, (N + 31) / 32, 1), MTLSizeMake(32 * (f32w ? head32_s : pm_s[(tm == 64) * 2 + wd]), 1, 1));
    } else {
      if (in_off || !strcmp(epi, "_f32")) die("prefill GEMM: no input offset or float output");
      const bool wide = N >= 8192;
      const int tm = wide ? 64 : 32;
      set(e, (std::string(wide ? "qgemm_wide" : "qgemm") + epi).c_str(), {{in, 0}, wb, sb, {out, 0}}, d);
      go(e, MTLSizeMake((M + 4 * tm - 1) / (4 * tm), (N + 31) / 32, 1), MTLSizeMake(128, 1, 1));
    }
  }

  // h += rmsnorm(o) w_post, x = rmsnorm(h) w_next for M rows; tap_i >= 0: the new residual is DSpark tap tap_i
  void residual(id<MTLComputeCommandEncoder> e, const std::string& post, const std::string& next, int M, int tap_i = -1, int tap_row = 0) {
    Dims d = dims(0, 0, 0, M);  // (threadgroups past M are prefetch threadgroups)
    d.xn = next == "final_norm" && screen;  // the last norm also gives ||x|| for the head's bounds
    if (tap_i >= 0) d.tapN = uint32_t(taps.size()) * m.H, d.tapK = tap_i * m.H;
    const char* kn = M == 1 ? "residual_norm" : M <= VMAX ? "residual_norm_v" : "residual_norm_pf";
    const int extra = M > 1 && M <= VMAX ? pf_take(d, 0, 64 << 10) : 0;
    set(e, kn, {{o, 0}, {h, 0}, {m.buf, m.at(post)}, {m.buf, m.at(next)}, {x, 0}}, d);
    [e setBuffer:tap_i >= 0 ? tap : x offset:tap_i >= 0 ? size_t(tap_row) * taps.size() * m.H * 2 : 0 atIndex:6];
    [e setBuffer:xnb offset:0 atIndex:7];
    pf_bind(e);
    go(e, MTLSizeMake(M + extra, 1, 1), MTLSizeMake(M == 1 ? res_n : M <= VMAX ? vres_n : 256, 1, 1));
  }

  // tokens[pos0 .. pos0 + M) through the model. Not verify: the greedy token after the last row goes
  // to tokens[pos0 + M] (its logits stay in `logits`); M = 1 runs the decode kernels, M > 1 the
  // prefill ones. verify (M <= VMAX): the greedy token after every row goes to vout, the conv states are
  // left for commit(); in a queued cycle (cyc) pos0 is the anchor in st. With a drafter, the residuals
  // of the tap layers go to tap.
  void forward(id<MTLComputeCommandEncoder> e, int M, int pos0, bool verify = false) {
    forward_prep(M, verify);
    forward_body(e, M, pos0, verify);
  }
  void forward_prep(int M, bool verify) {
    pf_on = verify;
    if (!verify || !cyc) pfq.clear();
    if (pf_on && pfq.empty()) plan_verify();
  }
  void plan_verify() {
      for (int l = 0; l < m.L; ++l) {
        const std::string P = "L" + std::to_string(l) + ".";
        for (const char* w : m.types[l] == 'c' ? std::initializer_list<const char*>{"in_proj", "out_proj", "w13", "w2"}
                                               : std::initializer_list<const char*>{"qkvg", "o_proj", "w13", "w2"})
          pf_plan(m, P + w);
      }
  }
  // The prompt's given rows in [pos0, pos0 + M) (a picture's features: emb_rows, emb_feat) in place of the token embedding
  void embed_given(id<MTLComputeCommandEncoder> e, int M, int pos0) {
    set(e, "embed_rows", {{emb_rows, 0}, {emb_feat, 0}, {h, 0}}, dims(0, 0, pos0, M));
    go(e, MTLSizeMake(m.H / 256, n_emb, 1), MTLSizeMake(256, 1, 1));
  }
  void forward_body(id<MTLComputeCommandEncoder> e, int M, int pos0, bool verify) {
    const int H = m.H, D = m.D;
    Dims de = dims(0, 0, pos0, M);
    de.dyn = cyc && verify;
    set(e, "embed", {{tokens, 0}, {m.buf, m.at("embed")}, {h, 0}}, de);
    go(e, MTLSizeMake(H / 256, M, 1), MTLSizeMake(256, 1, 1));
    if (n_emb && !verify && M > 1) embed_given(e, M, pos0);
    set(e, "rmsnorm", {{h, 0}, {m.buf, m.at("L0.op_norm")}, {x, 0}}, dims());
    go(e, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
    for (int l = 0; l < m.L; ++l) {
      const std::string P = "L" + std::to_string(l) + ".";
      if (m.types[l] == 'c') {
        matmul(e, m, P + "in_proj", x, 0, bcx, M, 3 * H, H);
        Dims dc = dims(0, 0, 0, M);
        const size_t so = size_t(ci[l]) * 6 * H * 2;
        if (verify) {
          dc.tree = tree;
          const int rows = pf_take(dc, 4, 16 << 10, H / conv_tg) / (H / conv_tg);
          set(e, "short_conv_verify", {{bcx, 0}, {m.buf, m.at(P + "conv_w")}, {cstate, so}, {y, 0}}, dc);
          [e setBuffer:cgated offset:size_t(ci[l]) * VMAX * H * 2 atIndex:5];
          [e setBuffer:rows_tr() offset:0 atIndex:6];
          pf_bind(e);
          go(e, MTLSizeMake(H / conv_tg, M + rows, 1), MTLSizeMake(conv_tg, 1, 1));
        } else {
          set(e, M == 1 ? "short_conv" : "short_conv_prefill", {{bcx, 0}, {m.buf, m.at(P + "conv_w")}, {cstate, so}, {y, 0}}, dc);
          go(e, MTLSizeMake(H / 256, (M + 15) / 16, 1), MTLSizeMake(256, 1, 1));
          if (M > 1) {
            set(e, "conv_state", {{bcx, 0}, {cstate, so}}, dc);
            go(e, MTLSizeMake(H / 256, 1, 1), MTLSizeMake(256, 1, 1));
          }
        }
        matmul(e, m, P + "out_proj", y, 0, o, M, H, H);
      } else {
        const bool full = m.types[l] == 'f';
        matmul(e, m, P + "qkvg", x, 0, qkvg, M, QKVG, H);  // q | k | v | gate rows
        Dims d = dims(0, 0, pos0, M);
        d.window = full ? 0 : m.window;
        d.theta = std::stof(m.cfg[full ? "theta_full" : "theta_sliding"]);
        d.rot = std::stoi(m.cfg[full ? "rot_full" : "rot_sliding"]);
        d.verify = verify, d.dyn = cyc && verify, d.tree = verify && tree;
        const bool fr = verify && fuse_rope && M <= 16;  // RoPE in the attention
        if (!fr) {
          Dims dr = d;
          const int rows = (verify ? pf_take(dr, 3, 16 << 10, m.Hq + 2 * m.Hkv) : 0) / (m.Hq + 2 * m.Hkv);
          set(e, "qk_rope", {{qkvg, 0}, {m.buf, m.at(P + "q_norm")}, {m.buf, m.at(P + "k_norm")}, {Q, 0}, {kvK, kc[l]}, {kvV, kc[l]}}, dr);
          [e setBuffer:rows_tr() offset:0 atIndex:7];
          pf_bind(e);
          go(e, MTLSizeMake(m.Hq + 2 * m.Hkv, M + rows, 1), MTLSizeMake(D, 1, 1));
        }
        if (verify) {  // tensor-unit attention per (key split, kv head), then the merge
          if (attn_verify(e, d, kvK, kc[l], kvV, kc[l], (cyc ? c_max : pos0) + M, true, fr ? m.at(P + "q_norm") : 0, fr ? m.at(P + "k_norm") : 0)) {
          const int extra = pf_take(d, 2, 16 << 10);
          set(e, "attn_merge_v", {{Op, 0}, {ML, 0}, {qkvg, 0}, {att, 0}}, d);
          pf_bind(e);
          go(e, MTLSizeMake(M * m.Hq + extra, 1, 1), MTLSizeMake(D, 1, 1));
          }
        } else if (M > 1) {  // prefill: flash attention on the tensor units
          set(e, "attn_prefill", {{Q, 0}, {kvK, kc[l]}, {kvV, kc[l]}, {qkvg, 0}, {att, 0}}, d);
          go(e, MTLSizeMake((M + 31) / 32, m.Hq, 1), MTLSizeMake(64, 1, 1));
        } else {  // decode: split keys, then the merge
          const int lk = full ? pos0 + 1 : std::min(pos0 + 1, m.window);
          d.nsplit = std::clamp((lk + split_keys - 1) / split_keys, 1, MAX_SPLIT);
          set(e, "attn_dec", {{Q, 0}, {kvK, kc[l]}, {kvV, kc[l]}, {Op, 0}, {ML, 0}, {qkvg, 0}, {att, 0}}, d);
          go(e, MTLSizeMake(d.nsplit, m.Hkv, 1), MTLSizeMake(256, 1, 1));
          if (d.nsplit > 1) {
            set(e, "attn_merge", {{Op, 0}, {ML, 0}, {qkvg, 0}, {att, 0}}, d);
            go(e, MTLSizeMake(m.Hq, 1, 1), MTLSizeMake(D, 1, 1));
          }
        }
        matmul(e, m, P + "o_proj", att, 0, o, M, H, m.Hq * D);
      }
      residual(e, P + "post_op_norm", P + "ffn_norm", M);
      matmul(e, m, P + "w13", x, 0, ff, M, 2 * m.I, H, "_swiglu");
      matmul(e, m, P + "w2", ff, 0, o, M, H, m.I);
      const int tap_i = spec ? int(std::find(taps.begin(), taps.end(), l) - taps.begin()) : -1;
      residual(e, P + "post_ffn_norm", l + 1 < m.L ? "L" + std::to_string(l + 1) + ".op_norm" : "final_norm", M,
               tap_i < int(taps.size()) ? tap_i : -1);
    }
    head_pos0 = pos0;
    if (verify) head(e, 0, M, 0, true);
    else head(e, size_t(M - 1) * H * 2, 1, pos0 + M - 1, false);
  }

  // A prefill chunk of M rows at pos0 in three parts per layer, for the prefill split with the Neural Engine
  // (Split): seg_mixer (with the embedding before layer 0) leaves the FFN's input in x, seg_ffn runs the FFN
  // into o, seg_next adds it to h and normalises for the next layer (after the last, with last: the head and
  // the greedy token to tokens[pos0 + M]). forward_body's prefill path, cut at the FFN.
  void seg_mixer(id<MTLComputeCommandEncoder> e, int l, int M, int pos0) {
    const int H = m.H, D = m.D;
    const std::string P = "L" + std::to_string(l) + ".";
    if (l == 0) {
      set(e, "embed", {{tokens, 0}, {m.buf, m.at("embed")}, {h, 0}}, dims(0, 0, pos0, M));
      go(e, MTLSizeMake(H / 256, M, 1), MTLSizeMake(256, 1, 1));
      if (n_emb) embed_given(e, M, pos0);
      set(e, "rmsnorm", {{h, 0}, {m.buf, m.at("L0.op_norm")}, {x, 0}}, dims());
      go(e, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
    }
    if (m.types[l] == 'c') {
      matmul(e, m, P + "in_proj", x, 0, bcx, M, 3 * H, H);
      Dims dc = dims(0, 0, 0, M);
      const size_t so = size_t(ci[l]) * 6 * H * 2;
      set(e, "short_conv_prefill", {{bcx, 0}, {m.buf, m.at(P + "conv_w")}, {cstate, so}, {y, 0}}, dc);
      go(e, MTLSizeMake(H / 256, (M + 15) / 16, 1), MTLSizeMake(256, 1, 1));
      set(e, "conv_state", {{bcx, 0}, {cstate, so}}, dc);
      go(e, MTLSizeMake(H / 256, 1, 1), MTLSizeMake(256, 1, 1));
      matmul(e, m, P + "out_proj", y, 0, o, M, H, H);
    } else {
      const bool full = m.types[l] == 'f';
      matmul(e, m, P + "qkvg", x, 0, qkvg, M, QKVG, H);
      Dims d = dims(0, 0, pos0, M);
      d.window = full ? 0 : m.window;
      d.theta = std::stof(m.cfg[full ? "theta_full" : "theta_sliding"]);
      d.rot = std::stoi(m.cfg[full ? "rot_full" : "rot_sliding"]);
      set(e, "qk_rope", {{qkvg, 0}, {m.buf, m.at(P + "q_norm")}, {m.buf, m.at(P + "k_norm")}, {Q, 0}, {kvK, kc[l]}, {kvV, kc[l]}}, d);
      [e setBuffer:rows_tr() offset:0 atIndex:7];
      go(e, MTLSizeMake(m.Hq + 2 * m.Hkv, M, 1), MTLSizeMake(D, 1, 1));
      set(e, "attn_prefill", {{Q, 0}, {kvK, kc[l]}, {kvV, kc[l]}, {qkvg, 0}, {att, 0}}, d);
      go(e, MTLSizeMake((M + 31) / 32, m.Hq, 1), MTLSizeMake(64, 1, 1));
      matmul(e, m, P + "o_proj", att, 0, o, M, H, m.Hq * D);
    }
    residual(e, P + "post_op_norm", P + "ffn_norm", M);
  }
  void seg_ffn(id<MTLComputeCommandEncoder> e, int l, int M) {
    const std::string P = "L" + std::to_string(l) + ".";
    matmul(e, m, P + "w13", x, 0, ff, M, 2 * m.I, m.H, "_swiglu");
    matmul(e, m, P + "w2", ff, 0, o, M, m.H, m.I);
  }
  void seg_next(id<MTLComputeCommandEncoder> e, int l, int M, int pos0, bool last) {
    const std::string P = "L" + std::to_string(l) + ".";
    const int tap_i = spec ? int(std::find(taps.begin(), taps.end(), l) - taps.begin()) : -1;
    residual(e, P + "post_ffn_norm", l + 1 < m.L ? "L" + std::to_string(l + 1) + ".op_norm" : "final_norm", M,
             tap_i < int(taps.size()) ? tap_i : -1, pos0);
    if (l + 1 == m.L && last) head(e, size_t(M - 1) * m.H * 2, 1, pos0 + M - 1, false);
  }

  // Attention of a verify (or the drafter's block): grid (splits, kv heads) over the keys up to kend
  // (a bound when queued); K / V at byte offsets of their buffers. Returns whether the merge is needed (more than
  // one split). qn / kn: byte offsets of the layer's q / k norms in the target (nonzero: RoPE inside, attn_verify_sgr).
  bool attn_verify(id<MTLComputeCommandEncoder> e, Dims& d, id<MTLBuffer> K, size_t ko, id<MTLBuffer> V, size_t vo, int kend, bool pf = false,
                   size_t qn = 0, size_t kn = 0) {
    const int kbeg = d.window && kend > int(d.window) ? kend - int(d.window) - 32 : 0;
    d.nsplit = std::clamp((kend - kbeg + vsplit - 1) / vsplit, 1, MAX_SPLIT);
    const bool sg8 = d.M > 16;  // 4 heads x up to 32 rows: 8 simdgroups
    Dims dp = d;
    const int extra = pf ? pf_take(dp, 1, 16 << 10, d.Hkv) / d.Hkv : 0;
    if (qn && sg8) die("RoPE in the attention: up to 16 rows");
    set(e, qn ? "attn_verify_sgr" : sg8 ? "attn_verify_sg8" : "attn_verify_sg", {{Q, 0}, {K, ko}, {V, vo}, {Op, 0}, {ML, 0}}, dp);
    [e setBuffer:rows_tr() offset:0 atIndex:6];
    [e setBuffer:qkvg offset:0 atIndex:7];
    [e setBuffer:att offset:0 atIndex:8];
    if (qn) [e setBuffer:m.buf offset:qn atIndex:9], [e setBuffer:m.buf offset:kn atIndex:10];
    pf_bind(e);
    go(e, MTLSizeMake(d.nsplit + extra, d.Hkv, 1), MTLSizeMake(sg8 ? 256 : 128, 1, 1));
    return d.nsplit != 1;
  }

  // Tied lm_head on `rows` x rows from byte offset xo: the greedy token of each to vout (verify) or
  // tokens[pos + 1]. Screen: int4 logits, a bound, fp16 rescoring of the rows that can still win; sampling: each
  // row's distribution from the screen, not a verify: a draw for tokens[pos + 1]. Without the screen (--full-head,
  // --dump-logits): the full fp16 head, one row.
  void head(id<MTLComputeCommandEncoder> e, size_t xo, int rows, int pos, bool verify) {
    if (sampling && !screen) die("sampling needs the int4 head screen (not with --full-head)");
    const int H = m.H, nch = (m.V + HC - 1) / HC;
    Dims d = dims(m.V, H, pos, rows);
    d.verify = verify;
    if (screen) {
      auto sample = [&] {  // the candidates' top SMP_K with the penalty, then each row's distribution (not a verify: a draw)
        Dims ds = dims(m.V, H, verify ? head_pos0 : pos + 1, rows);
        ds.verify = verify, ds.tree = verify && tree, ds.dyn = cyc && verify, ds.nsplit = 32;
        set(e, "topk_list", {{cand, 0}, {ccnt, 0}, {spart, 0}, {m.buf, m.at("embed")}, {x, xo}, {tokens, 0}, {rows_tr(), 0}}, ds);
        go(e, MTLSizeMake(rows, 1, 1), MTLSizeMake(1024, 1, 1));
        Dims dsr = dims(m.V, 0, verify ? 0 : pos + 1, rows);
        dsr.verify = verify;
        set(e, "sample_rows", {{spart, 0}, {sdp, 0}, {sdt, 0}, {tokens, verify ? 0 : size_t(pos + 1) * 4}}, dsr);
        go(e, MTLSizeMake(rows, 1, 1), MTLSizeMake(128, 1, 1));
      };
      const std::pair<id<MTLBuffer>, size_t> err{m.buf, m.at("head.err")};
      if (sampling && verify && rows <= 16) {  // a sampled verify: both heads encoded, one of them with an empty grid
        // (hmode). The screen: its GEMM with head_lo's work, the seeds, the rows that can reach their bound rescored -
        // a bound 7 to 10 logits wide, 1k to 50k rows a row. The full head: the rows' fp16 logits in one GEMM (the
        // embedding read once), the candidates from those. head_mode then picks the next verify's.
        if (hmode_rows != rows) {
          if (cyc) die("a sampled verify of other rows than the cycle's");
          head_mode_reset(rows);
        }
        const Dims dv = dims(m.V, H, 0, rows);
        Dims ds = dims(m.V, H, head_pos0, rows);
        ds.verify = true, ds.tree = tree, ds.dyn = cyc, ds.nsplit = 32;
        pf_drop("head");
        profile_tag(m, "head");
        set(e, "qgemm_vk_wide_head", {{x, xo}, {m.wt, m.toff.at("head")}, {m.st, m.soff.at("head")}, {logits, 0}}, dv);
        [e setBuffer:err.first offset:err.second atIndex:5];
        [e setBuffer:xnb offset:xo / (m.H * 2) * 4 atIndex:6];
        [e setBuffer:lo offset:0 atIndex:7];
        go_ind(e, 0, MTLSizeMake(32 * vk_s[1], 1, 1));
        set(e, "head_seed_k", {{lo, 0}, {m.buf, m.at("embed")}, {x, xo}, {tokens, 0}, {rows_tr(), 0}, {hb, 0}, {ccnt, 0}}, ds);
        go_ind(e, 1, MTLSizeMake(1024, 1, 1));
        set(e, "head_rescore_k", {{logits, 0}, err, {hb, 0}, {m.buf, m.at("embed")}, {x, xo}}, d);
        [e setBuffer:cand offset:0 atIndex:6];
        [e setBuffer:ccnt offset:0 atIndex:8];
        go_ind(e, 2, MTLSizeMake(HC, 1, 1));
        if (census) (*census)["mm head fp16"].bytes += m.bytes.at("embed");
        if (census || !only.empty()) tag = "mm head fp16";
        set(e, "hgemm_vk_f32", {{x, xo}, {m.buf, m.at("embed")}, {logits, 0}}, dv);
        go_ind(e, 3, MTLSizeMake(32 * 16, 1, 1));
        set(e, "head_full_k", {{logits, 0}, {cand, 0}, {ccnt, 0}, err, {xnb, xo / (m.H * 2) * 4}, {cest, 0}}, ds);
        go_ind(e, 4, MTLSizeMake(1024, 1, 1));
        sample();
        Dims dm_ = dv;  // (after the lists are read: its counts are this verify's)
        dm_.K = head_forced;
        set(e, "head_mode", {{ccnt, 0}, {cest, 0}, {hmode, 0}}, dm_);
        go(e, MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
        return;
      }
      const bool hf = verify && rows <= VMAX;  // a verify: the GEMM's epilogue does head_lo's work (per 32 rows)
      if (hf) {
        pf_drop("head");
        profile_tag(m, "head");
        const bool t16 = rows <= 16;
        set(e, t16 ? "qgemm_vk_wide_head" : "qgemm_vk_m32_wide_head", {{x, xo}, {m.wt, m.toff.at("head")}, {m.st, m.soff.at("head")}, {logits, 0}},
            dims(m.V, H, 0, rows));
        [e setBuffer:err.first offset:err.second atIndex:5];
        [e setBuffer:xnb offset:xo / (m.H * 2) * 4 atIndex:6];
        [e setBuffer:lo offset:0 atIndex:7];
        go(e, MTLSizeMake(t16 ? 1 : (rows + 31) / 32, (m.V + 31) / 32, 1), MTLSizeMake(32 * (t16 ? vk_s[1] : head32_s), 1, 1));
      } else {
        matmul(e, m, "head", x, xo, logits, rows, m.V, H, "_f32");
        Dims dl = d;
        dl.xn = 1;
        set(e, "head_lo", {{logits, 0}, err, {x, xo}, {lo, 0}}, dl);
        [e setBuffer:xnb offset:xo / (m.H * 2) * 4 atIndex:5];
        [e setBuffer:lo32 offset:0 atIndex:6];
        go(e, MTLSizeMake(nch, rows, 1), MTLSizeMake(HC, 1, 1));
      }
      Dims db = d;
      db.nsplit = hf ? 32 : 0;  // lo's chunk size
      if (sampling) {  // the exact top-k from the screen: a bound from the best int4 rows rescored, every row that can
        // reach it rescored into a list, its top SMP_K with the penalty (lfm.metal: head_seed_k, head_rescore_k, topk_list)
        Dims ds = dims(m.V, H, verify ? head_pos0 : pos + 1, rows);
        ds.verify = verify, ds.tree = verify && tree, ds.dyn = cyc && verify, ds.nsplit = 32;  // seeds per 32 rows
        set(e, "head_seed_k", {{hf ? lo : lo32, 0}, {m.buf, m.at("embed")}, {x, xo}, {tokens, 0}, {rows_tr(), 0}, {hb, 0}, {ccnt, 0}}, ds);
        go(e, MTLSizeMake(rows, 1, 1), MTLSizeMake(1024, 1, 1));
        set(e, "head_rescore_k", {{logits, 0}, err, {hb, 0}, {m.buf, m.at("embed")}, {x, xo}}, d);
        [e setBuffer:cand offset:0 atIndex:6];
        [e setBuffer:ccnt offset:0 atIndex:8];
        go(e, MTLSizeMake(nch, rows, 1), MTLSizeMake(HC, 1, 1));
        sample();
        return;
      }
      set(e, "head_bound", {{lo, 0}, {x, xo}, {m.buf, m.at("embed")}, {hb, 0}}, db);
      go(e, MTLSizeMake(rows, 1, 1), MTLSizeMake(1024, 1, 1));
      set(e, "head_rescore", {{logits, 0}, err, {hb, 0}, {m.buf, m.at("embed")}, {x, xo}, {part, 0}}, d);
      go(e, MTLSizeMake(nch, rows, 1), MTLSizeMake(256, 1, 1));
      d.K = nch;
    } else {
      if (rows > 1) die("the full fp16 head is for one row");
      if (census) (*census)["mm head fp16"].bytes += m.bytes.at("embed");
      if (census || !only.empty()) tag = "mm head fp16";
      set(e, "gemv_f32", {{m.buf, m.at("embed")}, {x, xo}, {logits, 0}}, dims(m.V, H));
      go(e, MTLSizeMake(m.V / 8, 1, 1), MTLSizeMake(64, 1, 1));
      set(e, "argmax_part", {{logits, 0}, {part, 0}}, dims(m.V));
      go(e, MTLSizeMake((m.V + 1023) / 1024, 1, 1), MTLSizeMake(1024, 1, 1));
      d.K = (m.V + 1023) / 1024;
    }
    set(e, "argmax_final", {{part, 0}, {verify ? vout : tokens, 0}}, d);
    go(e, MTLSizeMake(rows, 1, 1), MTLSizeMake(1024, 1, 1));
  }

  // Keeps the first n inputs of the last verify in the conv states (queued: n from st).
  void commit(id<MTLComputeCommandEncoder> e, int n) {
    Dims d = dims(0, 0, 0, n);
    d.dyn = cyc, d.tree = cyc && tree;  // a tree's accepted path: rows from st
    set(e, "conv_commit", {{cstate, 0}, {cgated, 0}}, d);
    go(e, MTLSizeMake(m.H / 256, nconv, 1), MTLSizeMake(256, 1, 1));
  }

  // DSpark draft. Context: the n rows of tap (positions ctx0 ..; queued: B + 1 rows at the previous
  // anchor - rows past the accepted ones land on positions the block overwrites) go through fc and
  // hidden_norm, and ctx_kv gives every drafter layer's K / V for them. Block: dtok = [anchor, mask
  // x (B - 1)] at positions c .. (queued: the anchor in st) through the drafter's layers, attending to
  // the context and all of itself; the int4 lm_head over the draft vocabulary; then the Markov steps:
  // block position k's logits + markov_w2 . markov_w1[draft k - 1] -> the draft at tokens[c + k + 1]
  // (a chain), or the best-first tree (--tree).
  enum { CONTEXT = 1, BLOCK = 2 };
  void draft(id<MTLComputeCommandEncoder> e, int n, int ctx0, int c, unsigned parts = CONTEXT | BLOCK) {
    const int H = m.H, D = dm.D, KVW = 2 * dm.Hkv * D;
    auto dd = [&](int M, int pos0, unsigned dyn) {
      Dims d = dims(0, 0, pos0, M);
      d.Hq = dm.Hq, d.Hkv = dm.Hkv, d.eps = dm.eps, d.theta = std::stof(dm.cfg["theta"]), d.dyn = cyc ? dyn : 0;
      return d;
    };
    pfq.clear();
    pf_on = cyc;  // prefetch the drafter's matrices in its latency-bound kernels
    if (pf_on) {
      for (int l = 0; l < dm.L; ++l)
        for (const char* w : {"qkv", "o_proj", "w13", "w2"}) pf_plan(dm, "L" + std::to_string(l) + "." + w);
      pf_plan(dm, "lm_head");
    }
    if (parts & CONTEXT) {
      if (cyc) n = vrows();
      matmul(e, dm, "fc", tap, 0, y, n, H, int(taps.size()) * H);
      set(e, "rmsnorm_h", {{y, 0}, {dm.buf, dm.at("hidden_norm")}, {x, 0}}, dd(n, 0, 0));
      go(e, MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
      matmul(e, dm, "ctx_kv", x, 0, ff, n, dm.L * KVW, H);  // [n][layer][k | v]
      Dims d = dd(n, ctx0, 2);
      d.N = dm.L;
      set(e, "draft_ctx_kv", {{ff, 0}, {dkn, 0}, {dK, 0}, {dV, 0}}, d);
      go(e, MTLSizeMake(n, dm.L * 2 * dm.Hkv, 1), MTLSizeMake(D, 1, 1));
    }
    if (parts & BLOCK) draft_block(e, c);
  }

  // The drafter's block [dtok[0], mask ...] at position c (queued: an offset from the anchor), its lm_head and
  // the Markov steps (drafts to tokens[c + 1 ..]; tree: the tree's nodes and tr).
  void draft_block(id<MTLComputeCommandEncoder> e, int c) {
    const int H = m.H, D = dm.D, B = block, KVW = 2 * dm.Hkv * D;
    auto dd = [&](int M, int pos0, unsigned dyn) {
      Dims d = dims(0, 0, pos0, M);
      d.Hq = dm.Hq, d.Hkv = dm.Hkv, d.eps = dm.eps, d.theta = std::stof(dm.cfg["theta"]), d.dyn = cyc ? dyn : 0;
      return d;
    };
    set(e, "embed", {{dtok, 0}, {m.buf, m.at("embed")}, {h, 0}}, dims(0, 0, 0, B));
    go(e, MTLSizeMake(H / 256, B, 1), MTLSizeMake(256, 1, 1));
    set(e, "rmsnorm", {{h, 0}, {dm.buf, dm.at("L0.in_norm")}, {x, 0}}, dd(B, 0, 0));
    go(e, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
    const size_t lstride = size_t(dm.Hkv) * Lmax * D * 2;
    const int NG4 = 4 * (H / 16);  // DFlash2 conv coefficients per row: [side][tap][group]
    auto conv_in = [&](const std::string& w) {  // dkc = x . w (both sides' coefficients), dxc = conv(x) (input side)
      conv_base = dm.at(w + "_base");
      matmul(e, dm, w, x, 0, dkc, B, NG4, H, "_conv");
    };
    auto conv_out_norm = [&](const std::string& w, const std::string& next) {  // h += conv(o) (output side), x = norm(h)
      Dims d = dd(B, 0, 0);
      const int ex = pf_take(d, 0, 64 << 10);
      set(e, "add_conv_norm", {{o, 0}, {h, 0}, {dkc, 0}, {dm.buf, dm.at(next)}, {x, 0}}, d);
      [e setBuffer:dm.buf offset:dm.at(w + "_base") + size_t(2) * H * 2 atIndex:6];
      pf_bind(e);
      go(e, MTLSizeMake(B + ex, 1, 1), MTLSizeMake(256, 1, 1));
    };
    for (int l = 0; l < dm.L; ++l) {
      const std::string P = "L" + std::to_string(l) + ".";
      if (df2) conv_in(P + "aconv");
      matmul(e, dm, P + "qkv", df2 ? dxc : x, 0, qkvg, B, dm.Hq * D + KVW, H);
      Dims d = dd(B, c, 1);
      d.K = l;
      {
        const int rows = pf_take(d, 3, 16 << 10, dm.Hq + 2 * dm.Hkv) / (dm.Hq + 2 * dm.Hkv);
        set(e, "draft_rope", {{qkvg, 0}, {dqn, 0}, {dkn, 0}, {Q, 0}, {dK, 0}, {dV, 0}}, d);
        pf_bind(e);
        go(e, MTLSizeMake(dm.Hq + 2 * dm.Hkv, B + rows, 1), MTLSizeMake(D, 1, 1));
      }
      Dims da = dd(B, c, 1);
      da.draft = 1, da.verify = 1;
      if (attn_verify(e, da, dK, l * lstride, dV, l * lstride, (cyc ? c_max : c) + B, true)) {
        const int ex = pf_take(da, 2, 16 << 10);
        set(e, "attn_merge_v", {{Op, 0}, {ML, 0}, {qkvg, 0}, {att, 0}}, da);
        pf_bind(e);
        go(e, MTLSizeMake(B * dm.Hq + ex, 1, 1), MTLSizeMake(D, 1, 1));
      }
      matmul(e, dm, P + "o_proj", att, 0, o, B, H, dm.Hq * D);
      if (df2) conv_out_norm(P + "aconv", P + "post_norm"), conv_in(P + "mconv");
      else add_norm(e, P + "post_norm", dd(B, 0, 0));
      matmul(e, dm, P + "w13", df2 ? dxc : x, 0, ff, B, 2 * dm.I, H, "_swiglu");
      matmul(e, dm, P + "w2", ff, 0, o, B, H, dm.I);
      const std::string next = l + 1 < dm.L ? "L" + std::to_string(l + 1) + ".in_norm" : "final_norm";
      if (df2) conv_out_norm(P + "mconv", next);
      else add_norm(e, next, dd(B, 0, 0));
    }
    matmul(e, dm, "lm_head", x, 0, dlogits, B, DV, H, "_f32");
    if (df2) {  // the selector: top-16 per block row, the 16 x 16 transition lattice, the best-first tree on it
      const int R = dm.i("sel_rank");
      matmul(e, dm, "sel_h", x, 0, dhp, B, R, H);
      pfq.clear();
      if (pf_on) plan_verify();
      Dims d = dd(B, c, 1);
      d.N = DV;
      set(e, "df2_top", {{dlogits, 0}, {dcand, 0}, {dcu, 0}, {dcm, 0}}, d);
      go(e, MTLSizeMake(B - 1, 1, 1), MTLSizeMake(1024, 1, 1));
      d.N = R, d.K = nodes;
      set(e, "df2_select", {{dm.buf, dm.at("sel_pred")}, {dm.buf, dm.at("sel_succ")}, {dhp, 0}, {dcand, 0}, {dcu, 0}, {dcm, 0}, {dtok, 0},
                            {dm.buf, dm.at("dvocab")}, {dlp, 0}}, d);
      [e setBuffer:tokens offset:0 atIndex:10];
      [e setBuffer:tr offset:0 atIndex:11];
      go(e, MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
      return;
    }
    pfq.clear();
    if (pf_on) plan_verify();  // the Markov steps read little: they prefetch the verify's first matrices
    const uint32_t dvoc = dm.off.count("dvocab") ? 1 : 0;  // (dvocab maps draft vocabulary rows to token ids)
    if (tree) {  // best-first on shortlists: each position's ~SL_M likeliest base rows (all positions at once), then every
      Dims d = dd(B, c, 1);  // step and the tree in one dispatch of SL_M / MK_T resident threadgroups
      d.N = DV;
      set(e, "markov_select", {{dlogits, 0}, {slb, 0}}, d);
      go(e, MTLSizeMake(B, 1, 1), MTLSizeMake(1024, 1, 1));
      d.N = DV, d.D = dvoc, d.K = nodes;
      set(e, "markov_persist", {{dm.buf, dm.at("markov_w1")}, {dm.wq, dm.qoff.at("markov_w2")}, {dm.buf, dm.at("markov_w2.scales")},
                                {dlogits, 0}, {mpart, 0}, {bm, 0}, {dtok, 0}}, d);
      [e setBuffer:mctr offset:0 atIndex:9];
      [e setBuffer:dm.buf offset:dvoc ? dm.at("dvocab") : 0 atIndex:10];
      [e setBuffer:slb offset:0 atIndex:11];
      [e setBuffer:tokens offset:0 atIndex:12];
      [e setBuffer:tr offset:0 atIndex:13];
      go(e, MTLSizeMake(SL_M / MK_T, 1, 1), MTLSizeMake(MK_T, 1, 1));
      return;
    }
    // A chain: step kk (block position kk) gives the draft after the previous one (markov: 256 rows per threadgroup)
    const int nch = (DV + 255) / 256, stride = nch * 32;
    for (int kk = 0; kk < B; ++kk) {
      Dims d = dd(kk, c, 1);
      d.N = DV, d.D = dvoc;
      const int ex = pf_take(d, 5, 64 << 10);
      set(e, "markov", {{dm.buf, dm.at("markov_w1")}, {dm.wq, dm.qoff.at("markov_w2")}, {dm.buf, dm.at("markov_w2.scales")},
                        {dlogits, 0}, {mpart, size_t(kk) * stride}, {tokens, 0}, {dtok, 0}, {info, 0}}, d);
      [e setBuffer:mctr offset:0 atIndex:9];
      [e setBuffer:dm.buf offset:dvoc ? dm.at("dvocab") : 0 atIndex:10];
      pf_bind(e);
      go(e, MTLSizeMake(nch + ex, 1, 1), MTLSizeMake(256, 1, 1));
    }
  }

  // h += o, x = rmsnorm(h) w for the drafter's block rows (prefetch threadgroups past them)
  void add_norm(id<MTLComputeCommandEncoder> e, const std::string& w, Dims d) {
    const int ex = pf_take(d, 0, 64 << 10);
    set(e, "add_norm", {{o, 0}, {h, 0}, {dm.buf, 0}, {dm.buf, dm.at(w)}, {x, 0}}, d);
    [e setBuffer:x offset:0 atIndex:6];
    [e setBuffer:xnb offset:0 atIndex:7];
    pf_bind(e);
    go(e, MTLSizeMake(d.M + ex, 1, 1), MTLSizeMake(add_tg, 1, 1));
  }

  void reset_block(int anchor) {  // the drafter's block input [anchor, mask ...]
    int* d = (int*)dtok.contents;
    d[0] = anchor;
    for (int i = 1; i < block; ++i) d[i] = mask;
  }

  // One speculative cycle for the GPU queue, positions from st: commit, draft, verify, accept.
  // c_bound: the largest anchor position it can have.
  id<MTLCommandBuffer> cycle(int c_bound) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    cyc = true, c_max = c_bound;
    encode_cycle(e);
    cyc = false;
    [e endEncoding];
    [cb commit];
    return cb;
  }
  void encode_cycle(id<MTLComputeCommandEncoder> e) {
    if (tree) {  // an accepted path that left the chain: its rows' K / V and taps move to their depth's slots
      set(e, "kv_move", {{kvK, 0}, {kvV, 0}}, dims());  // every attention layer's heads at once
      go(e, MTLSizeMake(1, m.Hkv * nattn, 1), MTLSizeMake(m.D, 1, 1));
      set(e, "tap_move", {{tap, 0}}, dims(0, int(taps.size()) * m.H));
      go(e, MTLSizeMake(taps.size() * m.H / 256, 1, 1), MTLSizeMake(256, 1, 1));
    }
    phase = "commit";
    commit(e, 0);
    phase = "draft";
    draft(e, 0, 0, 0);
    phase = "verify";
    forward(e, vrows(), 0, true);
    phase = "accept";
    Dims d = dims(0, 0, 0, vrows() - 1);
    d.tree = tree;
    set(e, "spec_accept", {{st, 0}, {tokens, 0}, {vout, 0}, {rows_tr(), 0}, {dtok, 0}}, d);
    [e setBuffer:sdp offset:0 atIndex:6];
    [e setBuffer:sdt offset:0 atIndex:7];
    go(e, MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
  }

  id<MTLCommandBuffer> submit(int M, int pos0, bool verify = false) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    forward(e, M, pos0, verify);
    [e endEncoding];
    [cb commit];
    return cb;
  }
};

static void check(id<MTLCommandBuffer> cb) {
  [cb waitUntilCompleted];
  if (cb.status == MTLCommandBufferStatusError) die(std::string("GPU error: ") + cb.error.localizedDescription.UTF8String);
}
// The prefill split between the GPU and the Neural Engine (EXPERIMENTS.md, "Prefill on the Neural Engine"):
// the prompt in chunks, layer by layer. The GPU runs every layer's mixer and norms, chunk after chunk; a
// layer's FFN of a chunk runs on the Neural Engine (a Core ML model per layer and chunk size from
// `lfm.py ane-models`, x [C, H] -> o [C, H] in FP16) on a thread of its own, or on the GPU. While the Neural
// Engine runs a chunk's FFN the GPU goes on with the next chunks. Shared events order them: the GPU signals
// when a chunk's FFN input is ready and waits for its output before the chunk's next layer. Each chunk has
// its own h, x and o.
//   --ane-auto PATTERN (%d for the layer, then for the rows) chooses for each prompt of P tokens, from the M5
//     sweep (2026-11-06, ../lfm3-dense/experiments/tools/sweep_split.py): no split below 768 tokens (the tensor-unit GPU alone
//     is faster); chunks of 256 rows below 1536 tokens, else 512; the GPU runs a share of the (layer, chunk) FFNs,
//     0.75 up to 2048 tokens and 0.033 less per doubling beyond (attention grows on the GPU), the Neural Engine
//     each layer's first chunks; a short last chunk on the GPU.
//   --chunk C --ane-ffn PATTERN fixes the chunk size instead, with the FFNs of K chunks spread over the prompt
//     (the last among them) on the GPU with --gpu-share K. --chunk C alone runs the chunks on the GPU only.
// The last chunk holds what is left; one of at most 32 rows (VMAX: it would take the verify kernels) takes 32
// from the one before. LFM_COREML_CPU=1 runs the Core ML models on the CPU instead, to check the split.
struct Split {
  static constexpr int AUTO_MIN = 768;  // --ane-auto: below, the split is slower than the tensor-unit GPU alone
  Engine& eng;
  int C;  // rows a chunk (the last run's)
  std::vector<MLModel*> ane;  // the last run's models per layer; nil: its FFN on the GPU
  std::map<int, std::vector<MLModel*>> sets;  // the models for each chunk size
  bool autom = false;
  int gpu_share = 0;
  bool tail_gpu = false;
  std::vector<char> gpu_c;  // per chunk of the run: its FFN on the GPU in every layer
  std::vector<char> gpu_lc;  // per layer and chunk: its FFN on the GPU
  int nc = 0;
  double fine = -1;  // the GPU's share of the (layer, chunk) FFNs (auto); < 0: whole chunks (gpu_share)
  bool on_ane(int l, int c) const { return ane[l] && !gpu_lc[size_t(l) * nc + c]; }
  NSString *in_name, *out_name;
  std::vector<id<MTLBuffer>> hc, xc, oc;
  id<MTLSharedEvent> ready, done;  // ready: a chunk's FFN input (GPU), done: its output (Neural Engine)
  uint64_t base = 0;
  double ane_busy = 0, ane_wait = 0, gpu_busy = 0;  // seconds, last run
  int calls = 0, gpu_used = 0, chunks = 0;  // last run: Neural Engine calls, chunks with their FFNs on the GPU, chunks

  Split(Engine& e, int chunk, const char* pattern, bool auto_) : eng(e), C(chunk), autom(auto_) {
    if (!autom && C <= VMAX) die("--chunk C needs C > 32");
    for (int rows : autom ? std::vector<int>{256, 512} : std::vector<int>{C}) sets[rows] = load(pattern, rows);
    ane = sets.begin()->second;
    ready = [eng.dev newSharedEvent], done = [eng.dev newSharedEvent];
  }

  std::vector<MLModel*> load(const char* pattern, int rows) {
    std::vector<MLModel*> ms(eng.m.L, nil);
    for (int l = 0; pattern && l < eng.m.L; ++l) {
      char path[4096];
      snprintf(path, sizeof(path), pattern, l, rows);
      NSString* pkg = @(path);
      NSString* compiled = [[pkg stringByDeletingPathExtension] stringByAppendingPathExtension:@"mlmodelc"];
      NSError* err = nil;
      if (![[NSFileManager defaultManager] fileExistsAtPath:compiled]) {  // compile once, kept next to the package
        NSURL* tmp = [MLModel compileModelAtURL:[NSURL fileURLWithPath:pkg] error:&err];
        if (!tmp) die(std::string("Core ML compile: ") + path + ": " + err.localizedDescription.UTF8String);
        if (![[NSFileManager defaultManager] moveItemAtURL:tmp toURL:[NSURL fileURLWithPath:compiled] error:&err]) die("cannot keep the compiled model");
      }
      MLModelConfiguration* cfg = [MLModelConfiguration new];
      cfg.computeUnits = getenv("LFM_COREML_CPU") ? MLComputeUnitsCPUOnly : MLComputeUnitsCPUAndNeuralEngine;  // CPU: to check the split
      MLModel* m = ms[l] = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:compiled] configuration:cfg error:&err];
      if (!m) die(std::string("Core ML load: ") + path + ": " + err.localizedDescription.UTF8String);
      in_name = m.modelDescription.inputDescriptionsByName.allKeys.firstObject;
      out_name = m.modelDescription.outputDescriptionsByName.allKeys.firstObject;
      NSArray<NSNumber*>* shape = m.modelDescription.inputDescriptionsByName[in_name].multiArrayConstraint.shape;
      if (shape.count != 2 || shape[0].intValue != rows || shape[1].intValue != eng.m.H) die(std::string("the input of ") + path + " is not [rows, H]");
    }
    return ms;
  }

  bool use(int P) const { return !autom || P >= AUTO_MIN; }

  // Prefill of the P tokens in eng.tokens from position 0; the greedy next token to tokens[P].
  void run(int P) {
    if (autom) {  // (the sweep above)
      C = P < 1536 ? 256 : 512;
      fine = std::min(0.75, 0.75 - 0.033 * std::log2(P / 2048.0));
      gpu_share = 0, tail_gpu = true;
    }
    ane = sets.at(C);
    const int L = eng.m.L, H = eng.m.H, n = (P + C - 1) / C, R = sets.rbegin()->first;
    std::vector<int> rows(n, C), at(n, 0);  // a chunk's rows and first position
    rows[n - 1] = P - (n - 1) * C;
    if (rows[n - 1] <= VMAX) {  // fewer would take the verify kernels
      if (n == 1) die("a split prefill needs more than 16 tokens");
      rows[n - 2] -= 32, rows[n - 1] += 32;
    }
    for (int c = 1; c < n; ++c) at[c] = at[c - 1] + rows[c - 1];
    gpu_c.assign(n, 0);
    for (int i = 0, k = std::min(gpu_share, n); i < k; ++i) gpu_c[(i + 1) * n / k - 1] = 1;
    if (tail_gpu && rows[n - 1] < C) gpu_c[n - 1] = 1;
    gpu_used = int(std::count(gpu_c.begin(), gpu_c.end(), 1)), chunks = n, nc = n;
    gpu_lc.assign(size_t(L) * n, 0);
    for (int l = 0; l < L; ++l)
      for (int c = 0; c < n; ++c) gpu_lc[size_t(l) * n + c] = gpu_c[c];
    if (fine >= 0) {  // a share of the (layer, chunk) FFNs on the GPU, spread evenly; a short tail chunk stays there
      const double sh = fine;
      const bool tail = tail_gpu && rows[n - 1] < C;
      const int nf = n - tail, U = L * nf, k = int(std::lround(sh * U));
      for (int l = 0; l < L; ++l) {  // the Neural Engine takes each layer's first chunks (ready first, needed first)
        const int a = int(int64_t(l + 1) * (U - k) / L - int64_t(l) * (U - k) / L);  // this layer's Neural Engine chunks
        for (int c = 0; c < nf; ++c) gpu_lc[size_t(l) * n + c] = c >= a;
      }
      gpu_used = k;
    }
    while (int(hc.size()) < n)
      hc.push_back(eng.alloc(size_t(R) * H * 4)), xc.push_back(eng.alloc(size_t(R) * H * 2)), oc.push_back(eng.alloc(size_t(R) * H * 2));
    auto val = [&](int l, int c) { return base + uint64_t(l) * n + c + 1; };
    ane_busy = ane_wait = gpu_busy = 0, calls = 0;
    std::thread npu([&] {
      for (int l = 0; l < L; ++l) {
        for (int c = 0; c < n; ++c) {
          if (!on_ane(l, c)) continue;
          const double t0 = now();
          while (ready.signaledValue < val(l, c)) {}  // spin: the GPU signals when x is ready
          const double t1 = now();
          @autoreleasepool {
            NSError* err = nil;
            MLMultiArray* in = [[MLMultiArray alloc] initWithDataPointer:xc[c].contents shape:@[@(C), @(H)]
                                                                dataType:MLMultiArrayDataTypeFloat16 strides:@[@(H), @1] deallocator:nil error:&err];
            id<MLFeatureProvider> f = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{in_name : in} error:&err];
            id<MLFeatureProvider> out = [ane[l] predictionFromFeatures:f error:&err];
            if (!out) die(std::string("Core ML predict: ") + err.localizedDescription.UTF8String);
            MLMultiArray* y = [out featureValueForName:out_name].multiArrayValue;
            [y getBytesWithHandler:^(const void* bytes, NSInteger size) { memcpy(oc[c].contents, bytes, std::min<size_t>(size, size_t(rows[c]) * H * 2)); }];
          }
          done.signaledValue = val(l, c);
          ane_wait += t1 - t0, ane_busy += now() - t1, ++calls;
        }
      }
    });
    id<MTLBuffer> h0 = eng.h, x0 = eng.x, o0 = eng.o;
    std::vector<id<MTLCommandBuffer>> cbs;
    // one command buffer per layer; the events between encoders
    for (int l = 0; l <= L; ++l) {
      id<MTLCommandBuffer> cb = nil;
      id<MTLComputeCommandEncoder> e = nil;
      for (int c = 0; c < n; ++c) {
        const int M = rows[c], pos0 = at[c];
        if (!cb) cb = [eng.q commandBuffer];
        if (l > 0 && on_ane(l - 1, c)) {
          if (e) [e endEncoding], e = nil;
          [cb encodeWaitForEvent:done value:val(l - 1, c)];
        }
        if (!e) e = [cb computeCommandEncoder];
        eng.h = hc[c], eng.x = xc[c], eng.o = oc[c];
        if (l > 0) eng.seg_next(e, l - 1, M, pos0, c == n - 1);
        if (l < L) eng.seg_mixer(e, l, M, pos0);
        if (l < L && !on_ane(l, c)) eng.seg_ffn(e, l, M);
        if (l < L && on_ane(l, c)) [e endEncoding], e = nil, [cb encodeSignalEvent:ready value:val(l, c)];
        if (c == n - 1) {
          if (e) [e endEncoding], e = nil;
          [cb commit];
          cbs.push_back(cb);
          cb = nil;
        }
      }
    }
    eng.h = h0, eng.x = x0, eng.o = o0;
    while (cbs.back().status < MTLCommandBufferStatusCompleted) {}
    for (id<MTLCommandBuffer> cb : cbs) check(cb), gpu_busy += cb.GPUEndTime - cb.GPUStartTime;
    npu.join();
    base = val(L, 0);
  }
};



// GPU ms of encode(e), run 20 times in one command buffer
template <typename F>
static double gpu_ms(Engine& eng, F&& encode) {
  id<MTLCommandBuffer> cb = [eng.q commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  for (int r = 0; r < 20; ++r) encode(e);
  [e endEncoding];
  [cb commit];
  check(cb);
  return (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / 20;
}

// --capture: from here, the queue's command buffers go to a .gputrace (Xcode), dispatches labeled by key
static void start_capture(Engine& eng, const char* path) {
  MTLCaptureManager* cm = [MTLCaptureManager sharedCaptureManager];
  if (![cm supportsDestination:MTLCaptureDestinationGPUTraceDocument]) die("GPU trace capture not supported (MTL_CAPTURE_ENABLED)");
  MTLCaptureDescriptor* cd = [MTLCaptureDescriptor new];
  cd.captureObject = eng.q, cd.destination = MTLCaptureDestinationGPUTraceDocument;
  cd.outputURL = [NSURL fileURLWithPath:@(path)];
  NSError* err = nil;
  if (![cm startCaptureWithDescriptor:cd error:&err]) die(std::string("capture: ") + err.localizedDescription.UTF8String);
  eng.labels = true;
}

template <typename F>
static void run_once(Engine& eng, F&& encode) {
  id<MTLCommandBuffer> cb = [eng.q commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  encode(e);
  [e endEncoding];
  [cb commit];
  check(cb);
}

// --profile: GPU time per key of encode, each key run alone
template <typename F>
static void profile(Engine& eng, const std::string& what, F&& encode) {
  std::map<std::string, Engine::Census> keys;
  eng.census = &keys, eng.only = "\1";  // collect the keys, run nothing
  gpu_ms(eng, encode);
  for (auto& [k, c] : keys) c.n /= 20, c.bytes /= 20;
  eng.census = nullptr, eng.only.clear();
  gpu_ms(eng, encode);  // warm
  const double full = gpu_ms(eng, encode);
  std::vector<std::pair<double, std::string>> rows;
  double sum = 0, mm_ms = 0, mm_bytes = 0;
  for (auto& [k, c] : keys) {
    eng.only = k;
    const double t = gpu_ms(eng, encode);
    rows.push_back({t, k}), sum += t;
    if (c.bytes) mm_ms += t, mm_bytes += c.bytes;
  }
  eng.only.clear();
  std::sort(rows.rbegin(), rows.rend());
  printf("%s: %.3f ms (sum of the parts run alone: %.3f ms)\n", what.c_str(), full, sum);
  printf("%-24s %6s %8s %6s %8s %7s %8s\n", "key", "calls", "ms", "%", "us/call", "MB", "GB/s");
  for (auto& [t, k] : rows) {
    const auto& c = keys[k];
    printf("%-24s %6d %8.3f %5.1f%% %8.1f", k.c_str(), c.n, t, 100 * t / full, 1e3 * t / std::max(c.n, 1));
    if (c.bytes) printf(" %7.1f %8.0f", c.bytes / 1e6, c.bytes / t / 1e6);
    printf("\n");
  }
  printf("%-24s %6s %8.3f %5.1f%% %8s %7.1f %8.0f\n", "all matmuls", "", mm_ms, 100 * mm_ms / full, "", mm_bytes / 1e6, mm_bytes / mm_ms / 1e6);
}

static FILE* g_tim = stderr;  // where the timing lines go (--serve: into the reply, after "end")
static int g_cached = 0;  // --serve: the request's prompt tokens taken from the prefix cache (not prefilled)
static void report(int P, double prefill_s, int done, double decode_s) {  // the timing lines lfm.py and the server read
  fprintf(g_tim, "prefill: %d tokens in %.1f ms (%.0f tok/s)\n", P - g_cached, prefill_s * 1e3, (P - g_cached) / prefill_s);
  if (g_cached) fprintf(g_tim, "cache: %d of %d prompt tokens reused\n", g_cached, P);
  if (done > 1) fprintf(g_tim, "decode:  %d tokens in %.1f ms (%.1f tok/s)\n", done - 1, decode_s * 1e3, (done - 1) / decode_s);
}

// --serve's input: lines from stdin, read with read() into our own buffer (so a check between steps sees
// everything that has arrived). block = false: only a line that is already there.
static std::string g_in;
static bool read_line(std::string& line, bool block) {
  for (;;) {
    const size_t nl = g_in.find('\n');
    if (nl != std::string::npos) {
      line = g_in.substr(0, nl), g_in.erase(0, nl + 1);
      return true;
    }
    pollfd pf = {0, POLLIN, 0};
    if (!block && poll(&pf, 1, 0) <= 0) return false;
    char buf[65536];
    const ssize_t r = read(0, buf, sizeof(buf));
    if (r <= 0) {  // end of input: what is left is the last line
      if (g_in.empty()) return false;
      line.swap(g_in), g_in.clear();
      return true;
    }
    g_in.append(buf, size_t(r));
  }
}
// --serve: a line on stdin while a request generates cancels it (the server's client went away).
static bool g_serving = false;
static bool cancel_requested() {
  std::string line;
  return g_serving && read_line(line, false);
}

int main(int argc, char** argv) {
  for (int a = 1; a < argc; ++a)
    if (std::string(argv[a]) == "--capabilities") {  // what this engine can do (ENGINE.md at the repository's root)
      printf("{\"runtime\": \"apple-m5-max/lfm3-vl\", \"protocol\": 1, \"vision\": true, \"serve\": true, \"cancel\": true, "
             "\"speculative\": true, \"tree\": true, \"sampling\": true, \"penalty\": true, \"grammar\": false, "
             "\"prefix_cache\": true, \"top_k_max\": 64, \"vmax\": 16, \"neural_engine_prefill\": true}\n");
      return 0;
    }
  @autoreleasepool {
    if (argc < 3) die("usage: lfm MODEL.bin (--tokens 1,2,3 | --bench P N) [-n N] [--eos ID] [--ctx N] [--warmup] [--draft D] ...");
    std::vector<int> prompt, bench_verify;
    int n = 128, ctx = 4096, eos = -1, verify_test = 0, nodes = 0;
    bool use_tree = false;
    bool bench = false, warmup = false, prof = false, prof_prefill = false, full_head = false, bench_cycle = false;
    const char* ane_ffn = nullptr;  // --ane-auto / --ane-ffn PATTERN: Core ML FFN models (Split)
    bool ane_auto = false, serve = false, no_ane = false;
    float temp = 0, top_p = 1, min_p = 0, rep_pen = 1;  // sampling (--temp T), the repetition penalty
    int top_k = 50, rep_n = 64;
    unsigned seed = 0;
    int chunk = 0, gpu_share = -1;
    const char *dump = nullptr, *draft = nullptr, *capture = nullptr;  // --capture FILE.gputrace: one real cycle (or decode step), for Xcode
    const char* embeds = nullptr;  // --embeds FILE: int32 n, int32 H, int32 rows[n], fp16 [n][H]
    const char* vision_path = nullptr;  // --vision FILE: the vision tower (lfm.py convert-vision); --image FILE,W,H,HB,WB: a picture
    std::vector<std::string> image_args;
    for (int a = 2; a < argc; ++a)  // a GPU capture needs this before the device exists
      if (std::string(argv[a]) == "--capture") setenv("MTL_CAPTURE_ENABLED", "1", 1);
    for (int a = 2; a < argc; ++a) {
      std::string s = argv[a];
      if (s == "--tokens" && a + 1 < argc) {
        std::stringstream ss(argv[++a]);
        for (std::string t; std::getline(ss, t, ',');) prompt.push_back(std::stoi(t));
      } else if (s == "--bench" && a + 2 < argc) {
        bench = true;
        prompt.resize(std::stoi(argv[++a]));
        n = std::stoi(argv[++a]);
      } else if (s == "-n" && a + 1 < argc) n = std::stoi(argv[++a]);
      else if (s == "--ctx" && a + 1 < argc) ctx = std::stoi(argv[++a]);
      else if (s == "--eos" && a + 1 < argc) eos = std::stoi(argv[++a]);
      else if (s == "--dump-logits" && a + 1 < argc) dump = argv[++a];
      else if (s == "--draft" && a + 1 < argc) draft = argv[++a];
      else if (s == "--embeds" && a + 1 < argc) embeds = argv[++a];
      else if (s == "--vision" && a + 1 < argc) vision_path = argv[++a];
      else if (s == "--image" && a + 1 < argc) image_args.push_back(argv[++a]);
      else if (s == "--capture" && a + 1 < argc) capture = argv[++a];
      else if (s == "--warmup") warmup = true;
      else if (s == "--serve") serve = true;
      else if (s == "--no-ane") no_ane = true;
      else if (s == "--temp" && a + 1 < argc) temp = std::stof(argv[++a]);
      else if (s == "--top-k" && a + 1 < argc) top_k = std::stoi(argv[++a]);
      else if (s == "--top-p" && a + 1 < argc) top_p = std::stof(argv[++a]);
      else if (s == "--min-p" && a + 1 < argc) min_p = std::stof(argv[++a]);
      else if (s == "--seed" && a + 1 < argc) seed = unsigned(std::stoul(argv[++a]));
      else if (s == "--repeat-penalty" && a + 1 < argc) rep_pen = std::stof(argv[++a]);
      else if (s == "--repeat-last-n" && a + 1 < argc) rep_n = std::stoi(argv[++a]);
      else if (s == "--ane-ffn" && a + 1 < argc) ane_ffn = argv[++a];
      else if (s == "--ane-auto" && a + 1 < argc) ane_ffn = argv[++a], ane_auto = true;
      else if (s == "--chunk" && a + 1 < argc) chunk = atoi(argv[++a]);
      else if (s == "--gpu-share" && a + 1 < argc) gpu_share = atoi(argv[++a]);
      else if (s == "--profile") prof = true;
      else if (s == "--profile-prefill") prof = prof_prefill = true;
      else if (s == "--full-head") full_head = true;
      else if (s == "--bench-cycle") bench_cycle = true;
      else if (s == "--tree") use_tree = true;
      else if (s == "--nodes" && a + 1 < argc) nodes = std::stoi(argv[++a]);
      else if (s == "--verify-test" && a + 1 < argc) verify_test = std::stoi(argv[++a]);
      else if (s == "--bench-verify" && a + 1 < argc) {
        std::stringstream ss(argv[++a]);
        for (std::string t; std::getline(ss, t, ',');) bench_verify.push_back(std::stoi(t));
      } else die("unknown argument " + s);
    }
    if (!ane_ffn && getenv("LFM_ANE_AUTO") && *getenv("LFM_ANE_AUTO"))  // (a caller that cannot pass flags: the server)
      ane_ffn = getenv("LFM_ANE_AUTO"), ane_auto = true;
    static std::string ane_default;  // --serve: the split by default, with the Neural Engine models next to the target
    if (serve && !ane_ffn && !no_ane) {
      const std::string dir = std::string(argv[1]).find('/') == std::string::npos ? "." : std::string(argv[1]).substr(0, std::string(argv[1]).rfind('/'));
      ane_default = dir + "/ane/L%d_lut4km_s%d.mlpackage";
      bool all = true;
      char path[4096];
      for (int rows : {256, 512}) {
        snprintf(path, sizeof(path), ane_default.c_str(), 0, rows);
        all &= [[NSFileManager defaultManager] fileExistsAtPath:@(path)];
      }
      if (all) ane_ffn = ane_default.c_str(), ane_auto = true;
    }
    if (no_ane) ane_ffn = nullptr, ane_auto = false;
    if (serve) prompt.assign(64, 1), warmup = true;  // (the warm-up prompt)
    if (prompt.empty()) die("no prompt");
    ctx = std::max(ctx, int(prompt.size()) + n + 64);
    Engine eng(argv[1], ctx, serve ? ctx : std::max(int(prompt.size()), 64), draft);  // --serve: a prompt can fill the context
    eng.screen &= !full_head && !dump;  // --dump-logits compares logits: the full fp16 head
    // Pictures (vision.h): the vision tower on the engine's queue; a request's pictures in prompt order, each taking the
    // next (hb / 32) (wb / 32) <|image|> rows of the prompt
    std::unique_ptr<vis::Vision> vision;
    double vision_ms = 0;
    if (vision_path) {
      char exe[4096];
      uint32_t en = sizeof(exe);
      _NSGetExecutablePath(exe, &en);
      std::string dir(exe);
      dir = dir.substr(0, dir.find_last_of('/'));
      try {
        vision = std::make_unique<vis::Vision>(eng.dev, eng.q, vision_path, dir);
      } catch (const std::exception& e) { die(e.what()); }
      if (vision->H != eng.m.H) die("--vision: the tower's features (" + std::to_string(vision->H) + ") are not the model's width");
    }
    if (!image_args.empty() && !vision) die("--image needs --vision");
    // the given rows of prompt p for pictures pics: features computed for the pictures with a row at or after `from`
    // (before it: a cached prefix). Returns an error, or "".
    auto give_pictures = [&](const std::vector<int>& p, const std::vector<vis::Pic>& pics, int from) -> std::string {
      eng.n_emb = 0, vision_ms = 0;
      std::vector<int32_t> rows;
      const int it = vision ? vision->image_token : -1;
      for (int i = 0; i < int(p.size()); ++i)
        if (p[i] == it) rows.push_back(i);
      size_t need = 0;
      for (auto& pc : pics) need += pc.rows();
      if (rows.size() != need)
        return std::to_string(rows.size()) + " <|image|> rows in the prompt for " + std::to_string(pics.size()) + " pictures of " +
               std::to_string(need) + " features";
      if (pics.empty()) return "";
      std::vector<const vis::Pic*> todo;
      std::vector<int32_t> given;
      size_t k = 0;
      for (auto& pc : pics) {
        const size_t n = pc.rows();
        if (rows[k + n - 1] >= from) todo.push_back(&pc), given.insert(given.end(), rows.begin() + k, rows.begin() + k + n);
        k += n;
      }
      if (todo.empty()) return "";
      try {
        vision_ms = vision->run(todo);
      } catch (const std::exception& e) { return e.what(); }
      eng.emb_rows = [eng.dev newBufferWithBytes:given.data() length:given.size() * 4 options:MTLResourceStorageModeShared];
      eng.emb_feat = vision->feats, eng.n_emb = int(given.size());
      return "";
    };
    auto parse_pic = [&](const std::string& spec, char sep) -> vis::Pic {  // FILE W H HB WB
      std::string s = spec;
      if (sep != ' ') std::replace(s.begin(), s.end(), sep, ' ');
      std::istringstream ss(s);
      std::string file;
      int W = 0, H = 0, hb = 0, wb = 0;
      if (!(ss >> file >> W >> H >> hb >> wb)) vis::fail("a picture is FILE W H HB WB");
      return vis::read_pic(file, W, H, hb, wb);
    };
    if (use_tree && !eng.spec) die("--tree needs --draft");
    eng.tree = use_tree, eng.nodes = nodes ? nodes : 15;  // the default measured best on M5 (b7 and b9 drafters)
    if (eng.df2 && (!eng.tree || !eng.dm.off.count("dvocab"))) die("DFlash2 drafters: --tree only (the selector's tree), with a draft vocabulary (--vocab)");
    if (temp < 0 || top_k < 1 || top_k > Engine::SK || !(top_p > 0 && top_p <= 1) || !(min_p >= 0 && min_p < 1) || rep_pen <= 0 || rep_n < 1 || rep_n > 256)
      die("--temp T >= 0, --top-k 1 .. 64, --top-p 0 < P <= 1, --min-p 0 <= P < 1, --repeat-penalty P > 0, --repeat-last-n 1 .. 256");
    const bool can_sample = !eng.spec || eng.vrows() <= 16;  // (sampling: up to 16 verify rows; spec_sample needs only the tree)
    if ((temp > 0 || rep_pen != 1) && !can_sample) die("sampling: a chain or a tree of at most 15 nodes");
    if ((temp > 0 || rep_pen != 1) && (dump || verify_test)) die("sampling: not with --dump-logits or --verify-test");
    if ((temp > 0 || rep_pen != 1) && !eng.screen) die("sampling needs the int4 head screen (not with --full-head)");
    eng.set_sampling(temp, top_k, seed, top_p, min_p, rep_pen, rep_n);
    if (eng.tree && (eng.nodes < 1 || eng.nodes > VMAX - 1)) die("--nodes N: 1 .. " + std::to_string(VMAX - 1));
    if (bench) {
      std::mt19937 rng(0);
      for (int& t : prompt) t = int(rng() % eng.m.V);
    }
    const int P = int(prompt.size());
    if (!image_args.empty()) {
      std::vector<vis::Pic> pics;
      try {
        for (auto& s : image_args) pics.push_back(parse_pic(s, ','));
      } catch (const std::exception& e) { die(e.what()); }
      const std::string err = give_pictures(prompt, pics, 0);
      if (!err.empty()) die(err);
      fprintf(stderr, "vision: %zu pictures, %d features in %.1f ms\n", pics.size(), eng.n_emb, vision_ms);
    }
    if (embeds) {
      FILE* f = fopen(embeds, "rb");
      if (!f) die(std::string("cannot open ") + embeds);
      int32_t hd[2];
      if (fread(hd, 4, 2, f) != 2 || hd[1] != eng.m.H || hd[0] < 1) die("--embeds: header (n, H) does not match the model");
      const int ne = hd[0];
      std::vector<int32_t> rows(ne);
      std::vector<uint16_t> feat(size_t(ne) * eng.m.H);
      if (fread(rows.data(), 4, ne, f) != size_t(ne) || fread(feat.data(), 2, feat.size(), f) != feat.size()) die("--embeds: truncated");
      fclose(f);
      for (int r : rows)
        if (r < 0 || r >= P) die("--embeds: a row outside the prompt");
      eng.emb_rows = [eng.dev newBufferWithBytes:rows.data() length:rows.size() * 4 options:MTLResourceStorageModeShared];
      eng.emb_feat = [eng.dev newBufferWithBytes:feat.data() length:feat.size() * 2 options:MTLResourceStorageModeShared];
      eng.n_emb = ne;
    }
    memcpy(eng.tokens.contents, prompt.data(), P * 4);
    int* tok = (int*)eng.tokens.contents;

    std::unique_ptr<Split> split;
    if (ane_ffn && !ane_auto && !chunk) die("--ane-ffn needs --chunk");
    if (chunk || ane_auto) {
      split = std::make_unique<Split>(eng, chunk, ane_ffn, ane_auto);
      if (gpu_share >= 0) split->gpu_share = gpu_share;
    }
    auto prefill = [&] {
      if (split && split->use(P)) eng.forward_prep(P, false), split->run(P);
      else check(eng.submit(P, 0));
    };
    if (bench || warmup) {  // warm-up: pipelines, page-in of the weights; then back to the empty conv states
      prefill();
      memset(eng.cstate.contents, 0, eng.cstate.length);
    }
    const double t0 = now();
    prefill();
    const double t1 = now();
    if (split && split->use(P))
      fprintf(stderr, "split prefill, %d chunks of %d (FFNs of %d on the GPU): GPU busy %.1f ms; Neural Engine %d calls, %.1f ms busy (%.2f ms a call), %.1f ms waiting\n",
              split->chunks, split->C, split->gpu_used, split->gpu_busy * 1e3, split->calls, split->ane_busy * 1e3, split->ane_busy * 1e3 / std::max(split->calls, 1),
              split->ane_wait * 1e3);
    if (dump) {
      FILE* f = fopen(dump, "wb");
      fwrite(eng.logits.contents, 4, eng.m.V, f);
      fclose(f);
    }
    if (verify_test) {  // an M-row verify at P against M decode steps: the greedy token after every row
      const int M = verify_test;
      std::vector<char> snap(eng.cstate.length);
      memcpy(snap.data(), eng.cstate.contents, snap.size());
      for (int i = 1; i < M; ++i) tok[P + i] = (tok[P + i - 1] * 7 + 13) % eng.m.V;  // some tokens after the greedy one
      std::vector<int> ins(tok + P, tok + P + M), ref(M);
      for (int i = 0; i < M; ++i) {
        check(eng.submit(1, P + i));
        ref[i] = tok[P + i + 1];
        if (i + 1 < M) tok[P + i + 1] = ins[i + 1];
      }
      memcpy(eng.cstate.contents, snap.data(), snap.size());
      for (int i = 0; i < M; ++i) tok[P + i] = ins[i];
      check(eng.submit(M, P, true));
      int agree = 0;
      for (int i = 0; i < M; ++i) agree += ((int*)eng.vout.contents)[i] == ref[i];
      printf("verify M=%d: greedy token after each row agrees with decode steps for %d of %d rows\n", M, agree, M);
      // commit k rows, then a decode step must give the decode steps' token after row k
      for (int kk : {1, M / 2, M}) {
        memcpy(eng.cstate.contents, snap.data(), snap.size());
        for (int i = 0; i < M; ++i) tok[P + i] = ins[i];
        check(eng.submit(M, P, true));
        run_once(eng, [&](auto e) { eng.commit(e, kk); eng.forward(e, 1, P + kk); });
        printf("  commit %d, decode at %d: %s\n", kk, P + kk, kk < M && tok[P + kk + 1] == ref[kk] ? "same token" : kk == M ? "(past the verify)" : "DIFFERS");
      }
      return 0;
    }
    if (!bench_verify.empty()) {
      if (prof) {
        const int M = bench_verify[0];
        profile(eng, "forward of " + std::to_string(M) + " rows at position " + std::to_string(P),
                [&](auto e) { eng.forward(e, M, P, M > 1 && M <= VMAX); });
        return 0;
      }
      for (int M : bench_verify)  // GPU time of one forward over M tokens at P (timing only: state is overwritten)
        fprintf(stderr, "forward M=%2d at position %d: %.3f ms\n", M, P, gpu_ms(eng, [&](auto e) { eng.forward(e, M, P, M > 1 && M <= VMAX); }));
      return 0;
    }
    if (prof && !bench_cycle) {
      if (prof_prefill) profile(eng, "prefill of " + std::to_string(P) + " tokens", [&](auto e) { eng.forward(e, P, 0); });
      else profile(eng, "decode step at position " + std::to_string(P), [&](auto e) { eng.forward(e, 1, P); });
      return 0;
    }
    // After the prefill of tokens[0 .. P) (prefill_s seconds; its token is tokens[P]): greedy decoding, or with a
    // drafter speculative, up to n tokens or eos. Token ids go to out (nullptr: nowhere) as they are produced, the
    // timing lines to g_tim. page_in: page in the drafter's block first. ctx0: the first position the prefill wrote
    // (a cached prefix's are in the drafter already; tap's rows from 0 are positions ctx0 ..). With --serve a line
    // on stdin cancels.
    auto generate = [&](int P, int n, int eos, double prefill_s, FILE* out, bool page_in, int ctx0) {
    if (out) fprintf(out, "%d\n", tok[P]), fflush(out);

    if (eng.spec) {  // speculative decoding, two cycles queued on the GPU (spec_accept decides acceptance)
      const int B = eng.block;
      eng.reset_block(tok[P]);
      run_once(eng, [&](auto e) { eng.draft(e, P - ctx0, ctx0, P, page_in ? Engine::CONTEXT | Engine::BLOCK : Engine::CONTEXT); });
      int* sw = (int*)eng.st.contents;
      memset(sw, 0, eng.st.length);
      eng.write_sampling();
      eng.head_mode_reset(eng.vrows());
      sw[ST_ANCHOR] = sw[ST_PREV] = P, sw[ST_DONE] = 1, sw[ST_STOP] = tok[P] == eos || n <= 1, sw[ST_LIMIT] = n, sw[ST_EOS] = eos;
      if (bench_cycle) {  // GPU time of a cycle's parts at the prompt's end (timing only)
        eng.cyc = true, eng.c_max = P;
        if (prof) {  // --profile: the parts of a whole cycle, each key run alone
          profile(eng, "cycle at position " + std::to_string(P), [&](auto e) { eng.encode_cycle(e); });
          exit(0);
        }
        auto t = [&](auto&& f) { return gpu_ms(eng, f); };
        const double tc = t([&](auto e) { eng.commit(e, 0); }), td = t([&](auto e) { eng.draft(e, 0, 0, 0); });
        const double tdc = t([&](auto e) { eng.draft(e, 0, 0, 0, Engine::CONTEXT); }), tv = t([&](auto e) { eng.forward(e, eng.vrows(), 0, true); });
        const double tall = t([&](auto e) { eng.encode_cycle(e); memset(sw, 0, 4); });
        fprintf(stderr, "cycle at %d: commit %.3f, draft %.3f (context %.3f), verify of %d rows %.3f; whole cycle %.3f ms\n", P, tc, td, tdc,
                eng.vrows(), tv, tall);
        exit(0);
      }
      std::deque<id<MTLCommandBuffer>> queued;
      int printed = 1, c_known = P;
      double gpu = 0;
      bool stop = sw[ST_STOP];
      const double t2 = now();
      const int cap_at = capture ? 20 : -1;  // --capture: cycle 20 of the real run, alone in the queue, dispatches labeled
      int pushed = 0;
      bool capturing = false;
      while (!stop) {
        while (queued.size() < (capture ? 1u : 2u)) {
          if (pushed == cap_at) start_capture(eng, capture), capturing = true;
          queued.push_back(eng.cycle(c_known + eng.vrows() * int(queued.size())));  // an anchor moves at most vrows()
          ++pushed;
          eng.labels = false;
        }
        id<MTLCommandBuffer> cb = queued.front();
        queued.pop_front();
        while (cb.status < MTLCommandBufferStatusCompleted) {}  // spin: a blocking wait wakes up late
        check(cb);
        gpu += cb.GPUEndTime - cb.GPUStartTime;
        if (capturing) {
          [[MTLCaptureManager sharedCaptureManager] stopCapture];
          capturing = false;
          fprintf(stderr, "captured cycle %d at position %d (verify of %d rows, %.3f ms GPU): %s\n", cap_at, c_known, eng.vrows(),
                  (cb.GPUEndTime - cb.GPUStartTime) * 1e3, capture);
        }
        for (; printed < sw[ST_DONE]; ++printed)
          if (out) fprintf(out, "%d\n", tok[P + printed]), fflush(out);
        stop = sw[ST_STOP] || cancel_requested(), c_known = sw[ST_ANCHOR];
      }
      if (capture && pushed <= cap_at) fprintf(stderr, "--capture: the run ended after %d cycles, before cycle %d\n", pushed, cap_at);
      const double t3 = now();
      for (id<MTLCommandBuffer> cb : queued) check(cb);  // cycles queued after the stop leave the state alone
      const int cycles = std::max(sw[ST_CYCLES], 1);
      report(P, prefill_s, sw[ST_DONE], t3 - t2);
      if (const uint32_t* hm = (const uint32_t*)eng.hmode.contents; eng.sampling && hm[Engine::HM_N])
        fprintf(g_tim, "sampled head: the full fp16 head in %u of %u verifies; %.0f rows a verify for the screen to rescore\n", hm[Engine::HM_NFULL],
                hm[Engine::HM_N], ((const float*)hm)[Engine::HM_ROWS] / hm[Engine::HM_N]);
      if (eng.tree) fprintf(g_tim, "tree: %d of %d cycles ended off the chain\n", sw[ST_OFFCHAIN], sw[ST_CYCLES]);
      fprintf(g_tim, "accepted drafts per cycle:");
      for (int i = 0; i <= B && ST_HIST + i < ST_TEMP; ++i) fprintf(g_tim, " %d:%d", i, sw[ST_HIST + i]);  // (16 bins before the sampling fields)
      fprintf(g_tim, "\n");
      fprintf(g_tim, "speculative: %d cycles, %.2f tokens per verify; per cycle %.3f ms wall, %.3f ms GPU\n", sw[ST_CYCLES],
              sw[ST_ACCEPTED] / double(cycles), (t3 - t2) * 1e3 / cycles, gpu * 1e3 / cycles);
      return;
    }

    // Decode: two steps queued ahead; step s turns token P + s into P + s + 1.
    int done = 1;
    std::vector<id<MTLCommandBuffer>> inflight;
    const double t2 = now();
    if (tok[P] != eos)
      for (int s = 0; s < n - 1 || !inflight.empty();) {
        bool cap = false;
        while (s < n - 1 && inflight.size() < (capture ? 1u : 2u)) {
          if (capture && s == 20) start_capture(eng, capture), cap = true;
          inflight.push_back(eng.submit(1, P + s++));
          eng.labels = false;
        }
        check(inflight.front());
        if (cap) [[MTLCaptureManager sharedCaptureManager] stopCapture], fprintf(stderr, "captured decode step at position %d: %s\n", P + s - 1, capture);
        inflight.erase(inflight.begin());
        const int t = tok[P + done];
        ++done;
        if (out) fprintf(out, "%d\n", t), fflush(out);
        if (t == eos || cancel_requested()) break;
      }
    const double t3 = now();
    for (auto& cb : inflight) check(cb);
    report(P, prefill_s, done, t3 - t2);
    };
    if (!serve) {
      generate(P, n, eos, t1 - t0, bench ? nullptr : stdout, warmup, 0);
      return 0;
    }

    // --serve: requests on stdin, one a line (ENGINE.md, protocol 1): "N EOS t1,t2,... [TEMP TOPK SEED [PENALTY
    // LAST_N [GRAMMAR THINK_END TOP_P MIN_P]]]". The reply: the token ids, an "end" line, the timing lines and
    // "done". A request this engine cannot do (a grammar, sampling with a drafter tree of more than 15 nodes, a prompt
    // and reply longer than the context) gets "error: ..." (lfm --capabilities).
    // A line on stdin while a request generates cancels it.
    g_tim = fopen("/dev/null", "w");
    eng.set_sampling(0, 50, 0, 1, 0);
    generate(P, 8, -1, t1 - t0, nullptr, true, 0);  // page in the drafter and the decode kernels
    fclose(g_tim);
    if (split)  // the Neural Engine's models: Core ML finishes loading each on its first prediction (both chunk sizes)
      for (int Pw : {1024, 2048})
        if (Pw + 64 <= ctx && split->use(Pw)) {
          for (int i = 0; i < Pw; ++i) tok[i] = 1 + i % 1000;
          memset(eng.cstate.contents, 0, eng.cstate.length);
          eng.forward_prep(Pw, false), split->run(Pw);
        }
    if (vision) {  // the vision tower's buffers and first dispatches
      vis::Pic w;
      w.W = w.H = w.hb = w.wb = 64, w.px.assign(64 * 64 * 3, 128);
      vision->run({&w});
    }
    g_serving = true;
    // Pictures: "image FILE W H HB WB" lines (raw uint8 RGB, W x H; the processor's grid HB x WB) before a request
    // line are that request's, in prompt order (each takes the next (HB / 32) (WB / 32) <|image|> rows).
    // The prefix cache, one slot: the last request's prompt and the short convs' state after it. A prompt that
    // starts with that whole prompt (a chat's next turn) keeps its KV caches, taps and drafter context (nothing
    // since has written below its end) and prefills only the rest, from the snapshot. More than VMAX rows are left
    // to prefill (the prefill kernels); a prompt that diverges earlier is prefilled whole.
    std::vector<int64_t> cache_keys;  // the prompt's tokens; a picture's rows: its pixels' hash and the row (pictures differ)
    std::vector<char> cache_conv;
    std::vector<vis::Pic> pics;
    std::string pic_err;
    auto row_keys = [&](const std::vector<int>& p) {
      std::vector<int64_t> keys(p.begin(), p.end());
      size_t j = 0, r = 0;
      for (size_t i = 0; i < p.size() && vision; ++i)
        if (p[i] == vision->image_token && j < pics.size()) {
          keys[i] = -1 - int64_t((pics[j].hash + 0x9E3779B97F4A7C15ull * r) >> 2);
          if (++r == size_t(pics[j].rows())) ++j, r = 0;
        }
      return keys;
    };
    for (std::string line; read_line(line, true);) {
      if (line.rfind("image ", 0) == 0) {
        if (!vision) pic_err = "this engine was started without --vision";
        else if (pic_err.empty()) try {
          pics.push_back(parse_pic(line.substr(6), ' '));
        } catch (const std::exception& e) { pic_err = e.what(); }
        continue;
      }
      std::istringstream ls(line);
      int rn = 0, reos = -1;
      std::string ids;
      if (!(ls >> rn >> reos >> ids)) continue;
      float rtemp = 0, pen = 1, rtop_p = 1, rmin_p = 0;
      int rtop_k = 0, last_n = 64, gram = 0, after = -1;
      unsigned rseed = 0;
      ls >> rtemp >> rtop_k >> rseed >> pen >> last_n >> gram >> after >> rtop_p >> rmin_p;
      std::vector<int> rp;
      std::stringstream ss(ids);
      for (std::string t; std::getline(ss, t, ',');) rp.push_back(std::stoi(t));
      std::string err;
      if (!pic_err.empty()) err = pic_err;
      else if (gram) err = "this engine has no grammar (lfm --capabilities)";
      else if (rtemp < 0 || !(rtop_p > 0 && rtop_p <= 1) || !(rmin_p >= 0 && rmin_p < 1) || last_n < 1)
        err = "sampling needs TEMP >= 0, 0 < TOP_P <= 1, 0 <= MIN_P < 1, LAST_N >= 1";
      else if ((rtemp > 0 || (pen > 0 && pen != 1)) && !can_sample)
        err = "sampling: a chain or a tree of at most 15 nodes (this engine's tree is larger)";
      else if ((rtemp > 0 || (pen > 0 && pen != 1)) && !eng.screen)
        err = "sampling needs the int4 head screen (not with --full-head)";
      else if (rp.empty() || int(rp.size()) + rn + 1 > ctx)
        err = "the prompt and reply need " + std::to_string(rp.size() + rn + 1) + " tokens of a " + std::to_string(ctx) + "-token context";
      const std::vector<int64_t> keys = err.empty() ? row_keys(rp) : std::vector<int64_t>();
      const int Pr = int(rp.size());
      const int Sc = err.empty() && !cache_keys.empty() && Pr > int(cache_keys.size()) + VMAX &&
                     std::equal(cache_keys.begin(), cache_keys.end(), keys.begin()) ? int(cache_keys.size()) : 0;
      if (err.empty()) err = give_pictures(rp, pics, Sc);
      pics.clear(), pic_err.clear();
      if (!err.empty()) {
        printf("error: %s\nend\ndone\n", err.c_str()), fflush(stdout);
        continue;
      }
      eng.set_sampling(rtemp, rtop_k <= 0 ? Engine::SK : rtop_k, rseed, rtop_p, rmin_p, pen > 0 ? pen : 1, std::min(last_n, 256));
      memcpy(tok, rp.data(), size_t(Pr) * 4);
      const double r0 = now();
      if (Sc) {
        memcpy(eng.cstate.contents, cache_conv.data(), cache_conv.size());
        check(eng.submit(Pr - Sc, Sc));
      } else {
        memset(eng.cstate.contents, 0, eng.cstate.length);  // (the KV caches are overwritten up to each position read)
        if (Pr == 1) check(eng.submit(1, 0));
        else if (split && split->use(Pr)) eng.forward_prep(Pr, false), split->run(Pr);
        else check(eng.submit(Pr, 0));
      }
      const double r1 = now();
      cache_keys = keys;
      cache_conv.assign((const char*)eng.cstate.contents, (const char*)eng.cstate.contents + eng.cstate.length);
      g_cached = Sc;
      char* timing = nullptr;
      size_t timing_n = 0;
      g_tim = open_memstream(&timing, &timing_n);
      if (vision_ms > 0) fprintf(g_tim, "vision: %d features in %.1f ms\n", eng.n_emb, vision_ms);
      generate(Pr, rn, reos, r1 - r0, stdout, false, Sc);
      fclose(g_tim);
      g_cached = 0;
      printf("end\n%sdone\n", timing), fflush(stdout);
      free(timing);
    }
    return 0;
  }
}
