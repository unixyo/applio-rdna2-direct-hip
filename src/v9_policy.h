// Measured v9 routes. The master switch is off unless explicitly enabled.
#pragma once
#include <cstdint>
#include <cstdlib>
namespace v9_policy {
inline uint64_t mask(const char* name, uint64_t fallback) {
    const char* s = std::getenv(name);
    if (!s || !*s) return fallback;
    char* end = nullptr;
    const auto value = std::strtoull(s, &end, 0);
    return end && *end == '\0' ? value : 0;
}
inline int shape_bit(int64_t C, int64_t K, int64_t D) {
    const int ci = C == 256 ? 0 : C == 128 ? 1 : C == 64 ? 2 : C == 32 ? 3 : -1;
    const int ki = K == 3 ? 0 : K == 7 ? 1 : K == 11 ? 2 : -1;
    const int di = D == 1 ? 0 : D == 3 ? 1 : D == 5 ? 2 : -1;
    return ci < 0 || ki < 0 || di < 0 ? -1 : ci * 9 + ki * 3 + di;
}
}
#include "v10_policy.h"
inline bool v9_use_coset(int64_t B, int64_t CI, int64_t CO,
                         int64_t TI, int64_t TO, int64_t K,
                         int64_t S, int64_t D, int64_t P, bool dx) {
    if (v10_runtime::enabled())
        return v10_use_coset(B, CI, CO, TI, TO, K, S, D, P, dx);
    static const bool enabled = v7_flag("APPLIO_HIP_V9") &&
        v9_policy::mask("APPLIO_HIP_V9_COSET", 1);
    if (!enabled || CI != CO || S != 1 || TI != TO || 2 * P != D * (K - 1))
        return false;
    const int bit = v9_policy::shape_bit(CI, K, D);
    if (bit < 0) return false;
    static const uint64_t train_fwd = v9_policy::mask("APPLIO_HIP_V9_COSET_TRAIN_FWD_MASK", 261632);
    static const uint64_t train_dx = v9_policy::mask("APPLIO_HIP_V9_COSET_TRAIN_DX_MASK", 261957);
    static const uint64_t infer_fwd = v9_policy::mask("APPLIO_HIP_V9_COSET_INFER_FWD_MASK", 132382663);
    const int64_t train_t = CI == 256 ? 320 : CI == 128 ? 3200 : CI == 64 ? 6400 : 12800;
    const int64_t infer_t = CI == 256 ? 4000 : CI == 128 ? 40000 : CI == 64 ? 80000 : 160000;
    // Only measured batch/length families are eligible; arbitrary inputs use v8.
    const uint64_t selected = B == 8 && TI == train_t ? (dx ? train_dx : train_fwd)
                            : B == 1 && TI == infer_t && !dx ? infer_fwd : 0;
    return (selected & (uint64_t(1) << bit)) != 0;
}
