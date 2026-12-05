#pragma once
#include <cstdint>
#include <string>

namespace strata::kernels {
// One immutable basis per 4096-token segment. Rows are token-major, jointly over
// two KV heads. All scales are FP16, including the basis-row scales.
struct SvdCache {
    int rank = 0;
    int segments = 0;
    int64_t coordinate_rows = 0;
    int sealed = 0;
    int* sealed_device = nullptr;
    float* attention_scratch = nullptr; // shared by serial QSA layers, fixed for graph capture
    int tail_rows = 0;
    int tail_start = 0;
    int* starts = nullptr; // immutable segment starts, followed by the exact-tail start
    int8_t *ak = nullptr, *av = nullptr, *bk = nullptr, *bv = nullptr;
    uint16_t *sak = nullptr, *sav = nullptr, *sbk = nullptr, *sbv = nullptr;
    uint16_t *tail_k = nullptr, *tail_v = nullptr;
};
void svd_set_budget(double fraction);
void svd_set_balance(bool enabled);
double svd_budget();
#ifndef STRATA_SVD_SEGMENT
#define STRATA_SVD_SEGMENT 4096
#endif
constexpr int kSvdChunk = STRATA_SVD_SEGMENT;
static_assert(kSvdChunk==4096||kSvdChunk==8192||kSvdChunk==16384);
constexpr int kSvdRankReferenceChunk = 4096;
constexpr int kSvdWidth = 512;
inline int svd_rank(double fraction) {
    return int((fraction * 2 * kSvdRankReferenceChunk * kSvdWidth - 2 * kSvdRankReferenceChunk) /
               (kSvdRankReferenceChunk + kSvdWidth + 2));
}
inline uint64_t svd_segment_bytes(int rank) {
    return 2ull * ((kSvdChunk + kSvdWidth) * rank + 2 * (kSvdChunk + rank));
}
inline uint64_t svd_capacity_bytes(const SvdCache& c) {
    const uint64_t rows=c.coordinate_rows,bases=uint64_t(c.segments)*c.rank;
    return 2*(rows*c.rank+bases*kSvdWidth+2*(rows+bases));
}
// Separate allocation permits a bounded exact tail without a full-width history.
bool svd_cache_init(SvdCache& cache, int64_t cells, double fraction, std::string& error);
void svd_cache_free(SvdCache& cache);
void svd_cache_reset(SvdCache& cache);
void svd_append_step(const SvdCache& cache, const float* k, const float* v, const int32_t* steps, void* stream);
// A call must not cross a segment boundary. Sealing is a separate, explicitly
// ordered call AFTER all queries in the chunk have attended to its exact tail.
// A document boundary may seal a partial tail; unused rows are zero-padded, and
// absolute segment starts keep subsequent question tokens in a separate tail.
bool svd_append(SvdCache& cache, const float* k, const float* v, int rows, void* stream, std::string& error);
bool svd_seal(SvdCache& cache, void* stream, std::string& error);
// Publish a group only after every layer has attended to the current exact tail.
bool svd_seal_many(SvdCache* const* caches, int count, void* stream, std::string& error);
// ids are QSA's original token IDs, steps use qsa.hpp's kStepCount/kStepWidth.
// Per-segment outputs are merged with a single global softmax; no full K/V reconstruction.
bool svd_attend(const SvdCache& cache, const float* q, const int32_t* ids,
                const int32_t* steps, int cap, int queries, float* out,
                void* stream, std::string& error);
}
