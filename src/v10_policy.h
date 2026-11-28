// v10 arbitrary-length coset selection. Kept separate from signed-off v9 masks.
#pragma once
#include <limits>
#include "v10_runtime.h"

namespace v10_policy {
// Only an explicitly marked eval/no-grad ResBlock activates this extra mask.
// Host dispatch is synchronous; RAII restores nested scopes and exceptions.
inline thread_local bool inference_active = false;
class InferenceScope {
    bool previous_;
public:
    explicit InferenceScope(bool active) noexcept : previous_(inference_active) {
        inference_active = active;
    }
    ~InferenceScope() noexcept { inference_active = previous_; }
    InferenceScope(const InferenceScope&) = delete;
    InferenceScope& operator=(const InferenceScope&) = delete;
};
inline uint64_t inference_fwd_mask() {
    // Full-model waveform gates select the family, independently of T or rate.
    static const uint64_t mask =
        v9_policy::mask("APPLIO_HIP_V10_INFER_COSET_FWD_MASK", 132153287);
    return mask;
}
} // namespace v10_policy

inline bool v10_use_coset(int64_t B, int64_t CI, int64_t CO,
                          int64_t TI, int64_t TO, int64_t K,
                          int64_t S, int64_t D, int64_t P, bool dx) {
    if (!v10_runtime::enabled() || B < 1 || B > 16 || CI != CO ||
        S != 1 || TI != TO || TI < 32 || 2 * P != D * (K - 1))
        return false;
    const int bit = v9_policy::shape_bit(CI, K, D);
    if (bit < 0 || TI + 32 * D > std::numeric_limits<int>::max()) return false;
    static const bool enabled = v9_policy::mask("APPLIO_HIP_V10_COSET", 1) != 0;
    if (!enabled) return false;
    // Start from the numerically validated v9 families. Length, batch and rate
    // are independent; these are whole-call crossover candidates, not 4-s tags.
    static const uint64_t fwd_mask = v9_policy::mask("APPLIO_HIP_V10_COSET_FWD_MASK", 132382663);
    static const uint64_t dx_mask = v9_policy::mask("APPLIO_HIP_V10_COSET_DX_MASK", 261957);
    const uint64_t mask = dx ? dx_mask : fwd_mask;
    if (!(mask & (uint64_t(1) << bit))) return false;
    if (!dx && v10_policy::inference_active &&
        !(v10_policy::inference_fwd_mask() & (uint64_t(1) << bit))) return false;
    const int64_t nt = B * ((TI + 4 * D - 1) / (4 * D)) * D;
    if (nt > std::numeric_limits<int>::max()) return false;
    const int64_t groups = (K + 2) / 3;
    const uint64_t scratch_bytes = uint64_t(12) * (groups * CI + CO) * nt;
    const auto& profile = v10_runtime::current_profile();
    if (!profile.rdna2 || scratch_bytes > profile.transform_budget) return false;
    // v10 whole-call screening found strong C256 fwd wins at B1/T1371 and
    // B4/T323, while B8/T320 retains the tuned legacy crossover. B*T alone
    // cannot describe those competing kernels. These bounds are conservative
    // routing heuristics, not claims that every unmeasured boundary is optimal.
    const int64_t work = B * TI;
    if (CI == 128) return work >= 1024;
    if (CI == 256) return work >= (dx || B <= 4 ? 1024 : 3072);
    if (CI == 64 && !dx) {
        // Fused one-pair ABBA confirms that the expanded V/M working set loses
        // at B1/T192601 (K11: 176 MiB), but wins at T80000 (73 MiB).
        // Keep the existing lower bound and apply a separate performance cap;
        // this is not the allocator safety limit or a measured cache boundary.
        const uint64_t performance_budget = uint64_t(profile.flagship ? 96 : 64) << 20;
        return work >= 65536 && scratch_bytes <= performance_budget;
    }
    return false;
}
