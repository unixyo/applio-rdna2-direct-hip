// First-order Winograd F(m,5) wrappers. Include after c2d_bwd in the main shim.
// The main shim owns the opt-in production shape/direction dispatch.
#pragma once
#include <ATen/ops/bmm.h>
#include <limits>

extern "C" {
int v7_wino_input_launch(const void*, void*, int, int, int, int, int, hipStream_t);
int v7_wino_weight_launch(const void*, void*, int, int, int, int, hipStream_t);
int v7_wino_output_launch(const void*, const void*, void*, int, int, int, int, int, hipStream_t);
int v7_wino_dy_launch(const void*, void*, int, int, int, int, int, hipStream_t);
int v7_wino_dw_launch(const void*, void*, int, int, int, hipStream_t);
}

namespace v7_wino_detail {
struct Shape {
    int B, CI, CO, H, Q, tile, alpha;
    int64_t Nt;
};

static void check_tensor(const at::Tensor& t, const c10::Device& dev, const char* name) {
    TORCH_CHECK(t.defined() && t.is_cuda() && t.device() == dev &&
                t.scalar_type() == at::kHalf && t.is_contiguous(),
                name, " must be a contiguous Half tensor on the input HIP device");
}

static Shape check_shape(const at::Tensor& x, const at::Tensor& w,
                         const std::optional<at::Tensor>& bias,
                         int64_t stride, int64_t padding, int64_t tile) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 4 && w.dim() == 4,
                "Winograd expects CUDA/HIP [B,C,H,Q] and [CO,CI,5,1] tensors");
    check_tensor(x, x.device(), "x");
    check_tensor(w, x.device(), "w");
    TORCH_CHECK(stride == 1 && padding == 2 && (tile == 2 || tile == 4),
                "Winograd supports K5/S1/P2 with m=2 or m=4 only");
    TORCH_CHECK(w.size(1) == x.size(1) && w.size(2) == 5 && w.size(3) == 1,
                "Winograd weight shape mismatch");
    for (const auto n : {x.size(0), x.size(1), x.size(2), x.size(3), w.size(0)})
        TORCH_CHECK(n > 0 && n <= std::numeric_limits<int>::max(),
                    "Winograd dimensions must be positive int32 values");
    if (bias.has_value() && bias->defined()) {
        check_tensor(*bias, x.device(), "bias");
        TORCH_CHECK(bias->dim() == 1 && bias->numel() == w.size(0), "Winograd bias shape mismatch");
    }
    const int64_t Nt = x.size(0) * ((x.size(2) + tile - 1) / tile) * x.size(3);
    TORCH_CHECK(Nt <= std::numeric_limits<int>::max(), "Winograd tile count is too large");
    return {int(x.size(0)), int(x.size(1)), int(w.size(0)), int(x.size(2)),
            int(x.size(3)), int(tile), int(tile+4), Nt};
}

static void check_launch(int rc, const char* name) {
    TORCH_CHECK(rc == 0, name, " failed rc=", rc);
}

// Preserve e6932c0's legacy exception and 16-slot victim behavior verbatim.
static at::Tensor get_or_compute_wino_u_legacy(StreamScratch& sc, const at::Tensor& w,
                                        const Shape& s, bool dx, hipStream_t stream) {
    const int dx_mode = dx ? 2 : 0;
    const auto weak_st = w.storage().getWeakStorageImpl();
    const int64_t st_off = w.storage_offset();
    const uint32_t ver = w._version();
    ++sc.cache_clock;

    int lru_idx = 0;
    for (int i = 0; i < 16; ++i) {
        auto& slot = sc.wino_u_cache[i];
        if (slot.U.defined() && slot.weak_storage.has_value()) {
            auto locked = slot.weak_storage->lock();
            if (!locked) {
                slot.U = at::Tensor();
                slot.weak_storage.reset();
                lru_idx = i;
            } else if (locked.get() == w.storage().unsafeGetStorageImpl() &&
                       slot.storage_offset == st_off &&
                       slot.version == ver &&
                       slot.CI == s.CI && slot.CO == s.CO &&
                       slot.tile == s.tile && slot.dx_mode == dx_mode) {
                slot.last_use = sc.cache_clock;
                return slot.U;
            }
        } else {
            lru_idx = i;
        }
        if (sc.wino_u_cache[i].last_use < sc.wino_u_cache[lru_idx].last_use) {
            lru_idx = i;
        }
    }

    auto& victim = sc.wino_u_cache[lru_idx];
    if (!victim.U.defined() || victim.U.device() != w.device() ||
        victim.U.sizes() != at::IntArrayRef({s.alpha, s.CO, s.CI})) {
        victim.U = at::empty({s.alpha, s.CO, s.CI}, w.options());
    }
    check_launch(v7_wino_weight_launch(w.data_ptr(), victim.U.data_ptr(),
                 s.CI, s.CO, s.tile, dx_mode, stream), "Winograd weight transform");
    victim.weak_storage = weak_st;
    victim.storage_offset = st_off;
    victim.version = ver;
    victim.CI = s.CI;
    victim.CO = s.CO;
    victim.tile = s.tile;
    victim.dx_mode = dx_mode;
    victim.last_use = sc.cache_clock;
    return victim.U;
}

static at::Tensor get_or_compute_wino_u(StreamScratch& sc, const at::Tensor& w,
                                        const Shape& s, bool dx, hipStream_t stream) {
    if (!v10_runtime::enabled())
        return get_or_compute_wino_u_legacy(sc, w, s, dx, stream);
    const int dx_mode = dx ? 2 : 0;
    // Versionless inference tensors stay uncached. The v10 module hook converts
    // immutable inference weights to ordinary versioned frozen tensors once.
    if (w.is_inference()) {
        auto U = get_fp16_buf(sc.wino_u_buf, int64_t(s.alpha) * s.CO * s.CI,
                             w.device(), 1).view({s.alpha, s.CO, s.CI});
        check_launch(v7_wino_weight_launch(w.data_ptr(), U.data_ptr(),
            s.CI, s.CO, s.tile, dx_mode, stream), "Winograd uncached inference weight");
        return U;
    }
    const auto weak_st = w.storage().getWeakStorageImpl();
    const int64_t st_off = w.storage_offset();
    const uint32_t ver = w._version();
    bool hit = false;
    const int lru_idx = find_wino_u_slot(sc, w, s.tile, dx_mode, s.CI, s.CO, hit);
    if (hit) return sc.wino_u_cache[lru_idx].U;
    auto& victim = sc.wino_u_cache[lru_idx];
    if (!victim.U.defined() || victim.U.device() != w.device() ||
        victim.U.sizes() != at::IntArrayRef({s.alpha, s.CO, s.CI})) {
        victim.U = at::empty({s.alpha, s.CO, s.CI}, w.options());
    }
    check_launch(v7_wino_weight_launch(w.data_ptr(), victim.U.data_ptr(),
                 s.CI, s.CO, s.tile, dx_mode, stream), "Winograd weight transform");
    victim.weak_storage = weak_st;
    victim.storage_offset = st_off;
    victim.version = ver;
    victim.CI = s.CI;
    victim.CO = s.CO;
    victim.tile = s.tile;
    victim.dx_mode = dx_mode;
    victim.last_use = sc.cache_clock;
    trim_v10_weight_cache(sc, w.device().index(), lru_idx);
    return victim.U;
}

// dx=true swaps CI/CO and reverses the original five taps in the weight
// transform; source then has the original forward output's shape.
static at::Tensor run_forward(const at::Tensor& source, const at::Tensor& w,
                              const std::optional<at::Tensor>& bias,
                              const Shape& s, bool dx, hipStream_t stream) {
    const int input_channels = dx ? s.CO : s.CI;
    const int output_channels = dx ? s.CI : s.CO;
    static const bool use_ureuse = v7_flag("APPLIO_HIP_WINOGRAD_UREUSE");
    if (use_ureuse) {
        const auto dev = source.device();
        auto& sc = get_scratch(dev, stream);
        auto V = get_fp16_buf(sc.wino_v_buf, int64_t(s.alpha) * input_channels * s.Nt, dev, 8 * 1024 * 1024)
                     .view({s.alpha, input_channels, s.Nt});
        check_launch(v7_wino_input_launch(source.data_ptr(), V.data_ptr(),
                     s.B, input_channels, s.H, s.Q, s.tile, stream), "Winograd input transform");
        auto U = get_or_compute_wino_u(sc, w, s, dx, stream);
        auto M = get_fp16_buf(sc.wino_m_buf, int64_t(s.alpha) * output_channels * s.Nt, dev, 8 * 1024 * 1024)
                     .view({s.alpha, output_channels, s.Nt});
        at::bmm_out(M, dx ? U.transpose(1, 2) : U, V);
        TORCH_CHECK(M.scalar_type() == at::kHalf, "Winograd transformed product must remain Half");
        auto y = at::empty({s.B, output_channels, s.H, s.Q}, source.options());
        const void* bp = bias.has_value() && bias->defined() ? bias->data_ptr() : nullptr;
        check_launch(v7_wino_output_launch(M.data_ptr(), bp, y.data_ptr(),
                     s.B, output_channels, s.H, s.Q, s.tile, stream), "Winograd output transform");
        return y;
    }
    auto V = at::empty({s.alpha, input_channels, s.Nt}, source.options());
    // Keep original [CO,CI] order for coalesced weight reads/stores. The dX
    // path reverses taps, then lets GEMM consume the transposed channel view.
    auto U = at::empty({s.alpha, s.CO, s.CI}, source.options());
    check_launch(v7_wino_input_launch(source.data_ptr(), V.data_ptr(),
                 s.B, input_channels, s.H, s.Q, s.tile, stream), "Winograd input transform");
    check_launch(v7_wino_weight_launch(w.data_ptr(), U.data_ptr(),
                 s.CI, s.CO, s.tile, dx ? 2 : 0, stream), "Winograd weight transform");
    // Half operands/output, FP32 accumulation inside the GEMM implementation.
    // All transforms, GEMM allocations, and output allocation are per call.
    auto M = at::bmm(dx ? U.transpose(1, 2) : U, V);
    TORCH_CHECK(M.scalar_type() == at::kHalf, "Winograd transformed product must remain Half");
    auto y = at::empty({s.B, output_channels, s.H, s.Q}, source.options());
    const void* bp = bias.has_value() && bias->defined() ? bias->data_ptr() : nullptr;
    check_launch(v7_wino_output_launch(M.data_ptr(), bp, y.data_ptr(),
                 s.B, output_channels, s.H, s.Q, s.tile, stream), "Winograd output transform");
    return y;
}
} // namespace v7_wino_detail

at::Tensor v7_c2d_fwd_winograd(
        const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias,
        int64_t S, int64_t P, int64_t m) {
    const auto s = v7_wino_detail::check_shape(x, w, bias, S, P, m);
    c10::DeviceGuard guard(x.device());
    at::NoGradGuard no_grad; // Raw first-order helper; autograd is owned by the caller.
    const auto stream = c10::hip::getCurrentHIPStream(x.device().index()).stream();
    return v7_wino_detail::run_forward(x, w, bias, s, false, stream);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> v7_c2d_bwd_winograd(
        const at::Tensor& x, const at::Tensor& w, const at::Tensor& dy,
        int64_t S, int64_t P, bool nx, bool nw, bool nb, int64_t m) {
    const auto s = v7_wino_detail::check_shape(x, w, std::nullopt, S, P, m);
    v7_wino_detail::check_tensor(dy, x.device(), "dy");
    TORCH_CHECK(dy.dim() == 4 && dy.size(0) == s.B && dy.size(1) == s.CO &&
                dy.size(2) == s.H && dy.size(3) == s.Q, "Winograd dy shape mismatch");
    c10::DeviceGuard guard(x.device());
    at::NoGradGuard no_grad;
    const auto stream = c10::hip::getCurrentHIPStream(x.device().index()).stream();
    at::Tensor dx, dw, db;
    if (nx)
        dx = v7_wino_detail::run_forward(dy, w, std::nullopt, s, true, stream);
    if (nw) {
        static const bool use_ureuse = v7_flag("APPLIO_HIP_WINOGRAD_UREUSE");
        if (use_ureuse) {
            const auto dev = x.device();
            auto& sc = get_scratch(dev, stream);
            auto V  = get_fp16_buf(sc.wino_v_buf, int64_t(s.alpha) * s.CI * s.Nt, dev, 8 * 1024 * 1024)
                          .view({s.alpha, s.CI, s.Nt});
            auto Z  = get_fp16_buf(sc.wino_z_buf, int64_t(s.alpha) * s.CO * s.Nt, dev, 8 * 1024 * 1024)
                          .view({s.alpha, s.CO, s.Nt});
            auto dU = get_fp16_buf(sc.wino_u_buf, int64_t(s.alpha) * s.CO * s.CI, dev, 16 * 1024 * 1024)
                          .view({s.alpha, s.CO, s.CI});
            v7_wino_detail::check_launch(v7_wino_input_launch(x.data_ptr(), V.data_ptr(),
                s.B, s.CI, s.H, s.Q, s.tile, stream), "Winograd dW input transform");
            v7_wino_detail::check_launch(v7_wino_dy_launch(dy.data_ptr(), Z.data_ptr(),
                s.B, s.CO, s.H, s.Q, s.tile, stream), "Winograd dY transform");
            at::bmm_out(dU, Z, V.transpose(1, 2));
            TORCH_CHECK(dU.scalar_type() == at::kHalf, "Winograd dU must remain Half");
            dw = at::empty_like(w);
            v7_wino_detail::check_launch(v7_wino_dw_launch(dU.data_ptr(), dw.data_ptr(),
                s.CI, s.CO, s.tile, stream), "Winograd dW inverse transform");
        } else {
            auto V = at::empty({s.alpha, s.CI, s.Nt}, x.options());
            auto Z = at::empty({s.alpha, s.CO, s.Nt}, dy.options());
            v7_wino_detail::check_launch(v7_wino_input_launch(x.data_ptr(), V.data_ptr(),
                s.B, s.CI, s.H, s.Q, s.tile, stream), "Winograd dW input transform");
            v7_wino_detail::check_launch(v7_wino_dy_launch(dy.data_ptr(), Z.data_ptr(),
                s.B, s.CO, s.H, s.Q, s.tile, stream), "Winograd dY transform");
            // Reduce every batch/tile/period sample in one GEMM per transform point.
            // No per-batch Half dW partials or Half accumulation across batches.
            auto dU = at::bmm(Z, V.transpose(1, 2));
            TORCH_CHECK(dU.scalar_type() == at::kHalf, "Winograd dU must remain Half");
            dw = at::empty_like(w);
            v7_wino_detail::check_launch(v7_wino_dw_launch(dU.data_ptr(), dw.data_ptr(),
                s.CI, s.CO, s.tile, stream), "Winograd dW inverse transform");
        }
    }
    if (nb) {
        // Match the original BGEMM CN reduction tree exactly. BCL would regroup
        // terms by batch and can change the final Half value (observed at Q=5).
        // This allocation and transpose are deliberately inside the timed call.
        const int64_t L = int64_t(s.H) * s.Q;
        const int64_t N = int64_t(s.B) * L;
        TORCH_CHECK(L <= std::numeric_limits<int>::max() &&
                    N <= std::numeric_limits<int>::max(), "Winograd bias reduction is too large");
        auto dymat = at::empty({int64_t(s.CO), N}, dy.options());
        db = at::empty({s.CO}, dy.options());
        v7_wino_detail::check_launch(rdna2_transpose_bcn_to_cbn_launch(
            dy.data_ptr(), dymat.data_ptr(), s.B, s.CO, int(L), stream),
            "Winograd bias dY transpose");
        v7_wino_detail::check_launch(rdna2_bias_grad_cn_launch(
            dymat.data_ptr(), db.data_ptr(), s.CO, int(N), stream),
            "Winograd bias CN reduction");
    }
    return {dx, dw, db};
}

void register_v7_winograd(pybind11::module_& module) {
    module.def("v7_c2d_fwd_winograd", &v7_c2d_fwd_winograd,
               pybind11::arg("x"), pybind11::arg("w"), pybind11::arg("bias"),
               pybind11::arg("S"), pybind11::arg("P"), pybind11::arg("m"));
    module.def("v7_c2d_bwd_winograd", &v7_c2d_bwd_winograd,
               pybind11::arg("x"), pybind11::arg("w"), pybind11::arg("dy"),
               pybind11::arg("S"), pybind11::arg("P"),
               pybind11::arg("nx"), pybind11::arg("nw"), pybind11::arg("nb"),
               pybind11::arg("m"));
}
