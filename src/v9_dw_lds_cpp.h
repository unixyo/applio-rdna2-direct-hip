// v9 exact dW LDS layout helper. Include after c1d_bwd.
// Production selection remains default OFF and requires both v9 flags + mask.
#pragma once
#include <limits>

extern "C" int rdna2_v9_conv1d_dw_lds_launch(
    const void*, const void*, void*, void*,
    int,int,int,int,int,int,int,int,int,int,int,hipStream_t);

bool v9_use_dw_lds(int64_t B, int64_t CI, int64_t CO, int64_t TI,
                   int64_t TO, int64_t K, int64_t S, int64_t D, int64_t P) {
    static const bool enabled = v7_flag("APPLIO_HIP_V9") && v9_policy::mask("APPLIO_HIP_V9_DW_LDS", 1);
    static const uint64_t mask = []() -> uint64_t {
        const char* text = std::getenv("APPLIO_HIP_V9_DW_LDS_MASK");
        if (!text || !*text) return 134185016; // measured C64 all, C128 K11, C256 K7
        char* end = nullptr;
        const auto value = std::strtoull(text, &end, 0);
        return end && *end == '\0' ? static_cast<uint64_t>(value) : 0;
    }();
    if (!enabled || B != 8 || CI != CO || S != 1 || TI != TO ||
        2 * P != D * (K - 1)) return false;
    const int c = CI == 256 && TI == 320 ? 0 :
                  CI == 128 && TI == 3200 ? 1 :
                  CI == 64 && TI == 6400 ? 2 : -1;
    const int k = K == 3 ? 0 : K == 7 ? 1 : K == 11 ? 2 : -1;
    const int d = D == 1 ? 0 : D == 3 ? 1 : D == 5 ? 2 : -1;
    // C256/K11 production uses BGEMM dW; keep that route intact.
    if (c < 0 || k < 0 || d < 0 || (c == 0 && k == 2)) return false;
    return (mask & (uint64_t(1) << (c * 9 + k * 3 + d))) != 0;
}

at::Tensor v9_c1d_dw_lds(const at::Tensor& x, const at::Tensor& w,
                        const at::Tensor& dy, int64_t D, int64_t split_t) {
    TORCH_CHECK(x.is_cuda(), "v9 dW input must be CUDA/HIP");
    const auto dev = x.device();
    c10::DeviceGuard guard(dev);
    at::NoGradGuard no_grad;
    check_fp16_cuda(x, 3, "x", dev);
    check_fp16_cuda(w, 3, "w", dev);
    check_fp16_cuda(dy, 3, "dy", dev);
    const int64_t B=x.size(0), CI=x.size(1), T=x.size(2), CO=w.size(0), K=w.size(2);
    TORCH_CHECK(CI == CO && (CI == 64 || CI == 128 || CI == 256) &&
                w.size(1) == CI && (K == 3 || K == 7 || K == 11),
                "v9 dW requires square C64/C128/C256 K3/K7/K11");
    TORCH_CHECK(dy.sizes() == x.sizes(), "v9 dW dy shape mismatch");
    TORCH_CHECK(B > 0 && T > 0 && D > 0 && split_t > 0 &&
                B <= std::numeric_limits<int>::max() && T <= std::numeric_limits<int>::max() &&
                D <= std::numeric_limits<int>::max() && split_t <= std::numeric_limits<int>::max() &&
                B * split_t <= 65535 && T + 2 * D * (K - 1) < std::numeric_limits<int>::max(),
                "v9 dW dimensions exceed launch range");
    const int64_t P = D * (K - 1) / 2;
    const auto stream = c10::hip::getCurrentHIPStream(dev.index()).stream();
    auto& sc = get_scratch(dev, stream);
    auto dw = at::empty_like(w);
    void* part = B == 1 && split_t == 1 && CI >= 128 ? nullptr
        : get_part_ptr(sc, B * split_t * CO * CI * K, dev);
    const int rc = rdna2_v9_conv1d_dw_lds_launch(x.data_ptr(), dy.data_ptr(), part, dw.data_ptr(),
        int(B), int(CI), int(CO), int(T), int(T), int(K), 1, int(D), int(P), 1, int(split_t), stream);
    TORCH_CHECK(rc == 0, "v9 exact dW LDS launch failed rc=", rc);
    return dw;
}

void register_v9_dw_lds(pybind11::module_& module) {
    module.def("v9_c1d_dw_lds", &v9_c1d_dw_lds,
        pybind11::arg("x"), pybind11::arg("w"), pybind11::arg("dy"),
        pybind11::arg("D"), pybind11::arg("split_t"));
}
