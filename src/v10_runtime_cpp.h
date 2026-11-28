// Python-visible runtime/profile and transformed-weight-cache evidence.
#pragma once
inline int v10_coset_fp32_m_mode() {
    static const int mode = [] {
        const uint64_t requested = v9_policy::mask("APPLIO_HIP_V10_COSET_FP32_M", 0);
        return requested <= 2 ? static_cast<int>(requested) : 0;
    }();
    return v10_runtime::enabled() ? mode : 0;
}
inline pybind11::dict v10_profile() {
    const auto& p = v10_runtime::current_profile();
    pybind11::dict d;
    d["enabled"] = v10_runtime::enabled();
    d["coset_fp32_m_mode"] = v10_coset_fp32_m_mode();
    d["infer_coset_fwd_mask"] = v10_policy::inference_fwd_mask();
    d["inference_scope_active"] = v10_policy::inference_active;
    d["shared_coset_input"] = v10_runtime::enabled() && v9_policy::mask("APPLIO_HIP_V10_SHARED_INPUT",1)!=0;
    d["device"] = p.device;
    d["arch"] = p.arch;
    d["compute_units"] = p.compute_units;
    d["reported_multiprocessors"] = p.reported_multiprocessors;
    d["cu_per_multiprocessor"] = p.cu_per_multiprocessor;
    d["reported_physical_multiprocessors"] = p.reported_physical_multiprocessors;
    d["physical_compute_units"] = p.physical_compute_units;
    d["cooperative_compute_units"] = p.cooperative_compute_units;
    d["cu_count_verified"] = p.cu_count_verified;
    d["shared_mem_per_block"] = p.shared_mem_per_block;
    d["shared_mem_per_multiprocessor"] = p.shared_mem_per_multiprocessor;
    d["total_bytes"] = p.total_bytes;
    d["rdna2"] = p.rdna2;
    d["flagship"] = p.flagship;
    d["gear"] = p.flagship ? "flagship" : "universal";
    d["cache_slots"] = v10_runtime::enabled() ? p.cache_slots : 16;
    d["transform_budget"] = p.transform_budget;
    d["weight_cache_budget"] = p.weight_cache_budget;
    d["split_t_target"] = p.split_t_target;
    return d;
}
inline pybind11::dict v10_cache_stats() {
    // Call after synchronizing for a quiescent diagnostic snapshot.
    std::lock_guard<std::mutex> lock(*g_ws_mu);
    uint64_t hits = 0, misses = 0, evictions = 0, entries = 0, bytes = 0;
    uint64_t fp32_m_calls = 0, fp32_m_budget_fallbacks = 0;
    for (const auto& pair : *g_ws_map) {
        const auto& sc = pair.second;
        hits += sc.cache_hits;
        misses += sc.cache_misses;
        evictions += sc.cache_evictions;
        fp32_m_calls += sc.v10_fp32_m_calls;
        fp32_m_budget_fallbacks += sc.v10_fp32_m_budget_fallbacks;
        for (const auto& slot : sc.wino_u_cache) {
            if (!slot.U.defined()) continue;
            ++entries;
            bytes += slot.U.nbytes();
        }
    }
    pybind11::dict d;
    d["streams"] = g_ws_map->size();
    d["hits"] = hits;
    d["misses"] = misses;
    d["evictions"] = evictions;
    d["entries"] = entries;
    d["bytes"] = bytes;
    d["coset_fp32_m_calls"] = fp32_m_calls;
    d["coset_fp32_m_budget_fallbacks"] = fp32_m_budget_fallbacks;
    return d;
}
inline bool v10_coset_selected(int64_t B, int64_t C, int64_t T,
                               int64_t K, int64_t D, bool dx, bool inference) {
    v10_policy::InferenceScope inference_scope(inference);
    return v9_use_coset(B, C, C, T, T, K, 1, D, D * (K - 1) / 2, dx);
}
inline void register_v10_runtime(pybind11::module_& m) {
    m.def("v10_profile", &v10_profile);
    m.def("v10_cache_stats", &v10_cache_stats);
    m.def("v10_coset_selected", &v10_coset_selected,
          pybind11::arg("B"), pybind11::arg("C"), pybind11::arg("T"),
          pybind11::arg("K"), pybind11::arg("D"), pybind11::arg("dx") = false,
          pybind11::arg("inference") = false);
}
