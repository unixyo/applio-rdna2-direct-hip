// v9 coset F(4,3) C++ wrappers. Include after c1d_bwd and before autograd.
// Raw helpers are deliberately callable for isolated benchmarks; production
// routing is separately gated by APPLIO_HIP_V9 and a measured shape mask.
#pragma once
#include <ATen/ops/bmm.h>
#include <limits>

extern "C" {
int v9_coset_input_launch(const void*, void*, int,int,int,int,int,hipStream_t);
int v9_coset_weight_launch(const void*, void*, int,int,int,int,hipStream_t);
int v9_coset_output_launch(const void*, const void*, void*, int,int,int,int,hipStream_t);
}

namespace v9_coset_cpp {
struct Shape {
    int B, CI, CO, T, D, K, groups;
    int64_t Nt;
};
static Shape shape(const at::Tensor& x, const at::Tensor& w,
                   const std::optional<at::Tensor>& bias, int64_t D, bool dx) {
    TORCH_CHECK(x.is_cuda(), "v9 coset input must be CUDA/HIP");
    check_fp16_cuda(x, 3, "v9 coset input", x.device());
    check_fp16_cuda(w, 3, "v9 coset weight", x.device());
    for (const int64_t n : {x.size(0), x.size(1), x.size(2), w.size(0), w.size(1), D})
        TORCH_CHECK(n > 0 && n <= std::numeric_limits<int>::max(),
                    "v9 coset dimensions must be positive int32 values");
    const int64_t K = w.size(2), groups = (K + 2) / 3;
    TORCH_CHECK(K == 3 || K == 7 || K == 11, "v9 coset requires K3/K7/K11");
    TORCH_CHECK(x.size(1) == (dx ? w.size(0) : w.size(1)), "v9 coset channels mismatch");
    TORCH_CHECK(x.size(2) + 32 * D <= std::numeric_limits<int>::max(),
                "v9 coset coordinate range exceeds int32");
    TORCH_CHECK(w.size(0) * w.size(1) * groups <= std::numeric_limits<int>::max(),
                "v9 coset transformed weight is too large");
    check_bias_opt(bias, dx ? w.size(1) : w.size(0), x.device());
    const int64_t L = (x.size(2) + D - 1) / D;
    const int64_t Nt = x.size(0) * ((L + 3) / 4) * D;
    TORCH_CHECK(Nt <= std::numeric_limits<int>::max(), "v9 coset tile count is too large");
    TORCH_CHECK(groups * x.size(1) <= 65535,
                "v9 coset transformed channel grid exceeds launch bounds");
    return {int(x.size(0)), int(w.size(1)), int(w.size(0)), int(x.size(2)),
            int(D), int(K), int(groups), Nt};
}
static void check_launch(int rc, const char* label) {
    TORCH_CHECK(rc == 0, label, " failed rc=", rc);
}

static at::Tensor transformed_weight(StreamScratch& sc, const at::Tensor& w,
                                      const Shape& s, bool dx, hipStream_t stream) {
    // The cache is shared with v7 K5. Distinct family tag makes overlap impossible.
    const int tag = 400 + s.K, dx_mode = dx ? 2 : 0;
    const int64_t rows = dx ? int64_t(s.groups) * s.CO : s.CO;
    const int64_t cols = dx ? s.CI : int64_t(s.groups) * s.CI;
    static const bool use_cache = v7_flag("APPLIO_HIP_WINOGRAD_UREUSE");
    // Inference-mode tensors have no version counter and cannot be safely cached.
    if (!use_cache || w.is_inference()) {
        auto u = get_fp16_buf(sc.wino_u_buf, 6 * rows * cols, w.device(), 1).view({6, rows, cols});
        check_launch(v9_coset_weight_launch(w.data_ptr(), u.data_ptr(),
            s.CI, s.CO, s.K, int(dx), stream), "v9 coset weight transform");
        return u;
    }
    const auto weak_storage = w.storage().getWeakStorageImpl();
    const auto version = w._version();
    const auto offset = w.storage_offset();
    bool hit = false;
    const int victim = find_wino_u_slot(sc, w, tag, dx_mode, s.CI, s.CO, hit);
    if (hit) return sc.wino_u_cache[victim].U;
    auto& slot = sc.wino_u_cache[victim];
    if (!slot.U.defined() || slot.U.device() != w.device() ||
        slot.U.sizes() != at::IntArrayRef({6, rows, cols}))
        slot.U = at::empty({6, rows, cols}, w.options());
    check_launch(v9_coset_weight_launch(w.data_ptr(), slot.U.data_ptr(),
        s.CI, s.CO, s.K, int(dx), stream), "v9 coset cached weight transform");
    slot.weak_storage = weak_storage;
    slot.storage_offset = offset;
    slot.version = version;
    slot.CI = s.CI;
    slot.CO = s.CO;
    slot.tile = tag;
    slot.dx_mode = dx_mode;
    slot.last_use = sc.cache_clock;
    trim_v10_weight_cache(sc, w.device().index(), victim);
    return slot.U;
}

static at::Tensor run(const at::Tensor& source, const at::Tensor& w,
                      const std::optional<at::Tensor>& bias,
                      const Shape& s, bool dx, hipStream_t stream) {
    const int in_channels = dx ? s.CO : s.CI, out_channels = dx ? s.CI : s.CO;
    const int64_t reduction = int64_t(s.groups) * in_channels;
    auto& sc = get_scratch(source.device(), stream);
    auto V = get_fp16_buf(sc.wino_v_buf, 6 * reduction * s.Nt, source.device(), 1)
                 .view({6, reduction, s.Nt});
    check_launch(v9_coset_input_launch(source.data_ptr(), V.data_ptr(),
        s.B, in_channels, s.T, s.D, s.K, stream), "v9 coset fused gather/input transform");
    auto U = transformed_weight(sc, w, s, dx, stream);
    auto M = get_fp16_buf(sc.wino_m_buf, 6LL * out_channels * s.Nt, source.device(), 1)
                 .view({6, out_channels, s.Nt});
    at::bmm_out(M, dx ? U.transpose(1, 2) : U, V);
    auto y = at::empty({s.B, out_channels, s.T}, source.options());
    const void* b = bias.has_value() && bias->defined() ? bias->data_ptr() : nullptr;
    check_launch(v9_coset_output_launch(M.data_ptr(), b, y.data_ptr(),
        s.B, out_channels, s.T, s.D, stream), "v9 coset fused inverse/scatter");
    return y;
}
} // namespace v9_coset_cpp

at::Tensor v9_c1d_fwd_coset(
    const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias,
    int64_t S, int64_t D, int64_t P) {
    const auto s = v9_coset_cpp::shape(x, w, bias, D, false);
    TORCH_CHECK(S == 1 && P == D * ((s.K - 1) / 2),
                "v9 coset requires stride 1 with symmetric same padding");
    c10::DeviceGuard guard(x.device());
    at::NoGradGuard no_grad;
    const auto stream = c10::hip::getCurrentHIPStream(x.device().index()).stream();
    return v9_coset_cpp::run(x, w, bias, s, false, stream);
}

at::Tensor v9_c1d_dx_coset(const at::Tensor& dy, const at::Tensor& w, int64_t D) {
    const auto s = v9_coset_cpp::shape(dy, w, std::nullopt, D, true);
    c10::DeviceGuard guard(dy.device());
    at::NoGradGuard no_grad;
    const auto stream = c10::hip::getCurrentHIPStream(dy.device().index()).stream();
    return v9_coset_cpp::run(dy, w, std::nullopt, s, true, stream);
}

void register_v9_coset(pybind11::module_& module) {
    module.def("v9_c1d_fwd_coset", &v9_c1d_fwd_coset,
        pybind11::arg("x"), pybind11::arg("w"), pybind11::arg("bias"),
        pybind11::arg("S"), pybind11::arg("D"), pybind11::arg("P"));
    module.def("v9_c1d_dx_coset", &v9_c1d_dx_coset,
        pybind11::arg("dy"), pybind11::arg("w"), pybind11::arg("D"));
}
