// lfm.h: the engine as a library, for the iOS app (lfm.mm built with LFM_LIB). One call at a time per engine.
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lfm_engine lfm_engine;

typedef struct {
  int prompt_tokens;
  int tokens;  // generated, the prefill's included
  double prefill_ms, decode_ms;
  int cycles, accepted;  // speculative decoding: verify cycles and the tokens they accepted
  double gpu_ms;         // speculative decoding: the cycles' GPU time
} lfm_stats;

// MODEL and DRAFT (NULL: plain decoding) are lfm.py's files. A prompt of up to max_prompt tokens plus its
// generated tokens must fit ctx - 64. With a drafter the engine is sized for trees of up to nodes (1 .. 31) nodes.
// NULL on failure, with the reason in err.
lfm_engine* lfm_open(const char* model, const char* draft, int ctx, int max_prompt, int nodes, char* err, size_t err_len);

// Up to n tokens or eos; on_token gets each one as it is decoded. temp 0 and repeat_penalty 1 decode greedily.
// nodes: at most lfm_open's, and at most 15 when sampling. top_k: 1 .. 64. 0, or -1 with the reason in err.
int lfm_generate(lfm_engine* e, const int* prompt, int n_prompt, int n, int eos, int nodes, float temp, int top_k,
                 unsigned seed, float repeat_penalty, int warmup, void (*on_token)(int token, void* user), void* user,
                 lfm_stats* stats, char* err, size_t err_len);

void lfm_close(lfm_engine* e);

#ifdef __cplusplus
}
#endif
