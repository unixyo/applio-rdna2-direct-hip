// Include after applio_hip_cpp.cpp shared validation/scratch helpers.
#pragma once
#include <limits>

extern "C" {
int v7_nc_to_bcn_launch(const void*, const void*, void*, int,int,int,int, hipStream_t);
int v7_col2im_nc_launch(const void*, void*, int,int,int,int,int,int,int,int,int, hipStream_t);
}

namespace v7_gemm_layout {

struct ExtraScratch { at::Tensor transposed_dw; };
static std::mutex* extra_mu = new std::mutex();
static std::unordered_map<WsKey, ExtraScratch, WsKeyHash>* extra_map =
    new std::unordered_map<WsKey, ExtraScratch, WsKeyHash>();

inline at::Tensor dw_scratch(int64_t Kt, int64_t CO, const at::Device& dev, hipStream_t st) {
    std::lock_guard<std::mutex> lock(*extra_mu);
    auto& cache = (*extra_map)[WsKey{static_cast<int>(dev.index()), reinterpret_cast<uintptr_t>(st)}];
    return get_fp16_buf(cache.transposed_dw, Kt * CO, dev, 1).view({Kt, CO});
}

inline void check_geometry(int64_t B, int64_t CI, int64_t CO, int64_t H,
                           int64_t Q, int64_t R, int64_t S, int64_t D, int64_t P) {
    TORCH_CHECK(B > 0 && CI > 0 && CO > 0 && H > 0 && Q > 0 &&
                R > 0 && S > 0 && D > 0 && P >= 0, "invalid GEMM-layout geometry");
    TORCH_CHECK(B * H * Q < 2147483616LL && CI * R < 2147483616LL &&
                CO < 2147483616LL, "GEMM-layout geometry exceeds indexing bounds");
}

// Shared implementation handles Conv1d as Q=1 and period Conv2d as Q>1.
inline at::Tensor forward_impl(
    const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias,
    int64_t S, int64_t D, int64_t P, int64_t ndim
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA/HIP");
    const auto dev = x.device();
    c10::DeviceGuard guard(dev);
    check_fp16_cuda(x, ndim, "x", dev);
    check_fp16_cuda(w, ndim, "w", dev);
    const int64_t B = x.size(0), CI = x.size(1), H = x.size(2);
    const int64_t Q = ndim == 4 ? x.size(3) : 1;
    const int64_t CO = w.size(0), R = w.size(2);
    TORCH_CHECK(w.size(1) == CI && (ndim == 3 || w.size(3) == 1), "weight shape mismatch");
    check_geometry(B, CI, CO, H, Q, R, S, D, P);
    check_bias_opt(bias, CO, dev);
    const int64_t HO = (H + 2 * P - D * (R - 1) - 1) / S + 1;
    TORCH_CHECK(HO > 0 && B * HO * Q < 2147483616LL, "invalid output extent");
    const int64_t Kt = CI * R, L = HO * Q, Nt = B * L;
    auto y = ndim == 4 ? at::empty({B, CO, HO, Q}, x.options())
                       : at::empty({B, CO, HO}, x.options());
    const void* bp = (bias.has_value() && bias->defined()) ? bias->data_ptr() : nullptr;
    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();
    auto& sc = get_scratch(dev, st);
    auto col = get_fp16_buf(sc.col_buf, Kt * Nt, dev, 48 * 1024 * 1024).view({Kt, Nt});
    auto mat_nc = get_fp16_buf(sc.mat_buf, CO * Nt, dev, 16 * 1024 * 1024).view({Nt, CO});
    int rc = rdna2_batched_im2col_launch(x.data_ptr(), col.data_ptr(),
                                         B, CI, H, Q, R, S, D, P, HO, st);
    TORCH_CHECK(rc == 0, "v7 layout im2col failed rc=", rc);
    // Swap both operands and transpose the output orientation.
    at::mm_out(mat_nc, col.t(), w.view({CO, Kt}).t());
    rc = v7_nc_to_bcn_launch(mat_nc.data_ptr(), bp, y.data_ptr(), B, CO, L, bp ? 1 : 0, st);
    TORCH_CHECK(rc == 0, "v7 layout output transpose failed rc=", rc);
    return y;
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> backward_impl(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& dy,
    int64_t S, int64_t D, int64_t P, bool need_x, bool need_w, bool need_b, int64_t ndim
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA/HIP");
    const auto dev = x.device();
    c10::DeviceGuard guard(dev);
    check_fp16_cuda(x, ndim, "x", dev);
    check_fp16_cuda(w, ndim, "w", dev);
    check_fp16_cuda(dy, ndim, "dy", dev);
    const int64_t B = x.size(0), CI = x.size(1), H = x.size(2);
    const int64_t Q = ndim == 4 ? x.size(3) : 1;
    const int64_t CO = w.size(0), R = w.size(2), HO = dy.size(2);
    check_geometry(B, CI, CO, H, Q, R, S, D, P);
    TORCH_CHECK(w.size(1) == CI && dy.size(0) == B && dy.size(1) == CO &&
                (ndim == 3 || (w.size(3) == 1 && dy.size(3) == Q)), "backward shape mismatch");
    TORCH_CHECK(HO == (H + 2 * P - D * (R - 1) - 1) / S + 1 &&
                HO > 0 && B * HO * Q < 2147483616LL, "backward output extent mismatch");
    const int64_t Kt = CI * R, L = HO * Q, Nt = B * L;
    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();
    auto& sc = get_scratch(dev, st);
    at::Tensor dx, dw, db, dymat;
    if (need_x || need_w) {
        dymat = get_fp16_buf(sc.mat_buf, CO * Nt, dev, 16 * 1024 * 1024).view({CO, Nt});
        int rc = rdna2_transpose_bcn_to_cbn_launch(dy.data_ptr(), dymat.data_ptr(), B, CO, L, st);
        TORCH_CHECK(rc == 0, "v7 layout dY transpose failed rc=", rc);
    }
    if (need_x) {
        auto dcol_nc = get_fp16_buf(sc.col_buf, Kt * Nt, dev, 48 * 1024 * 1024).view({Nt, Kt});
        at::mm_out(dcol_nc, dymat.t(), w.view({CO, Kt}));
        dx = at::empty_like(x);
        int rc = v7_col2im_nc_launch(dcol_nc.data_ptr(), dx.data_ptr(),
                                     B, CI, H, Q, R, S, D, P, HO, st);
        TORCH_CHECK(rc == 0, "v7 layout col2im failed rc=", rc);
    }
    if (need_w) {
        auto col = get_fp16_buf(sc.col_buf, Kt * Nt, dev, 48 * 1024 * 1024).view({Kt, Nt});
        int rc = rdna2_batched_im2col_launch(x.data_ptr(), col.data_ptr(),
                                            B, CI, H, Q, R, S, D, P, HO, st);
        TORCH_CHECK(rc == 0, "v7 layout dW im2col failed rc=", rc);
        auto dw_t = dw_scratch(Kt, CO, dev, st);
        at::mm_out(dw_t, col, dymat.t());
        dw = at::empty_like(w);
        // B=1 treats [Kt,CO] as [N,C], transposing exactly to [CO,Kt].
        rc = v7_nc_to_bcn_launch(dw_t.data_ptr(), nullptr, dw.data_ptr(), 1, CO, Kt, 0, st);
        TORCH_CHECK(rc == 0, "v7 layout dW transpose failed rc=", rc);
    }
    if (need_b) {
        db = at::empty({CO}, dy.options());
        int rc = dymat.defined()
            ? rdna2_bias_grad_cn_launch(dymat.data_ptr(), db.data_ptr(), CO, Nt, st)
            : rdna2_bias_grad_bcl_launch(dy.data_ptr(), db.data_ptr(), B, CO, L, st);
        TORCH_CHECK(rc == 0, "v7 layout bias gradient failed rc=", rc);
    }
    return {dx, dw, db};
}

inline at::Tensor c1d_fwd(const at::Tensor& x, const at::Tensor& w,
                         const std::optional<at::Tensor>& b, int64_t S, int64_t D, int64_t P) {
    return forward_impl(x, w, b, S, D, P, 3);
}
inline at::Tensor c2d_fwd(const at::Tensor& x, const at::Tensor& w,
                         const std::optional<at::Tensor>& b, int64_t S, int64_t P) {
    return forward_impl(x, w, b, S, 1, P, 4);
}
inline std::tuple<at::Tensor, at::Tensor, at::Tensor> c1d_bwd(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& dy,
    int64_t S, int64_t D, int64_t P, bool nx, bool nw, bool nb) {
    return backward_impl(x, w, dy, S, D, P, nx, nw, nb, 3);
}
inline std::tuple<at::Tensor, at::Tensor, at::Tensor> c2d_bwd(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& dy,
    int64_t S, int64_t P, bool nx, bool nw, bool nb) {
    return backward_impl(x, w, dy, S, 1, P, nx, nw, nb, 4);
}

} // namespace v7_gemm_layout

inline void register_v7_gemm_layout(pybind11::module_& m) {
    m.def("v7_c1d_fwd_layout", &v7_gemm_layout::c1d_fwd);
    m.def("v7_c2d_fwd_layout", &v7_gemm_layout::c2d_fwd);
    m.def("v7_c1d_bwd_layout", &v7_gemm_layout::c1d_bwd);
    m.def("v7_c2d_bwd_layout", &v7_gemm_layout::c2d_bwd);
}
