// Shared versioned transformed-weight cache. Included after StreamScratch.
#pragma once

inline int find_wino_u_slot(StreamScratch& sc, const at::Tensor& w,
                           int family, int dx_mode, int CI, int CO, bool& hit) {
    const int capacity = v10_runtime::cache_slots(w.device().index());
    const auto* storage = w.storage().unsafeGetStorageImpl();
    const int64_t offset = w.storage_offset();
    const uint32_t version = w._version();
    ++sc.cache_clock;
    int victim = 0, stale_identity = -1;
    hit = false;
    for (int i = 0; i < capacity; ++i) {
        auto& slot = sc.wino_u_cache[i];
        if (slot.U.defined() && slot.weak_storage.has_value()) {
            auto locked = slot.weak_storage->lock();
            if (!locked) {
                slot.U = at::Tensor();
                slot.weak_storage.reset();
                slot.last_use = 0;
            } else if (locked.get() == storage && slot.storage_offset == offset &&
                       slot.CI == CI && slot.CO == CO &&
                       slot.tile == family && slot.dx_mode == dx_mode) {
                if (slot.version == version) {
                    slot.last_use = sc.cache_clock;
                    ++sc.cache_hits;
                    hit = true;
                    return i;
                }
                stale_identity = i;
            }
        }
        if (!slot.U.defined() ||
            slot.last_use < sc.wino_u_cache[victim].last_use) victim = i;
    }
    // A mutated version refreshes its own entry instead of filling another slot.
    if (v10_runtime::enabled() && stale_identity >= 0) victim = stale_identity;
    ++sc.cache_misses;
    if (sc.wino_u_cache[victim].U.defined() && victim != stale_identity)
        ++sc.cache_evictions;
    return victim;
}

inline void trim_v10_weight_cache(StreamScratch& sc, int device, int keep) {
    if (!v10_runtime::enabled()) return;
    const auto& profile = v10_runtime::profile(device);
    uint64_t bytes = 0;
    for (int i = 0; i < profile.cache_slots; ++i)
        if (sc.wino_u_cache[i].U.defined())
            bytes += sc.wino_u_cache[i].U.nbytes();
    while (bytes > profile.weight_cache_budget) {
        int victim = -1;
        for (int i = 0; i < profile.cache_slots; ++i) {
            const auto& slot = sc.wino_u_cache[i];
            if (i == keep || !slot.U.defined()) continue;
            if (victim < 0 || slot.last_use < sc.wino_u_cache[victim].last_use)
                victim = i;
        }
        if (victim < 0) break;
        auto& slot = sc.wino_u_cache[victim];
        bytes -= slot.U.nbytes();
        slot.U = at::Tensor();
        slot.weak_storage.reset();
        slot.last_use = 0;
        ++sc.cache_evictions;
    }
}
