// Include after applio_hip_cpp.cpp shared validation/scratch helpers.
#pragma once

extern "C" {
int v7_im2col_padded_launch(const void*, void*, int,int,int,int,int,int,int,int,int,int, hipStream_t);
int v7_col2im_padded_launch(const void*, void*, int,int,int,int,int,int,int,int,int,int, hipStream_t);
int v7_cbn_padded_to_bcn_launch(const void*, const void*, void*, int,int,int,int,int, hipStream_t);
int v7_bcn_to_cbn_padded_launch(const void*, void*, int,int,int,int, hipStream_t);
int v7_bias_grad_cn_padded_launch(const void*, void*, int,int,int, hipStream_t);
}

namespace v7_gemm_padded {

inline int64_t padded_extent(int64_t N, int64_t align) {
    TORCH_CHECK(align > 0 && align <= 65536, "padded GEMM alignment must be in [1,65536]");
    TORCH_CHECK(N > 0 && N < 2147483000LL, "padded GEMM logical N exceeds indexing bounds");
    const int64_t NP = ((N + align - 1) / align) * align;
    TORCH_CHECK(NP < 2147483000LL, "padded GEMM N exceeds indexing bounds");
    return NP;
}

inline void check_geometry(int64_t B, int64_t CI, int64_t CO, int64_t H,
                           int64_t Q, int64_t R, int64_t S, int64_t D, int64_t P) {
    TORCH_CHECK(B > 0 && CI > 0 && CO > 0 && H > 0 && Q > 0
                && R > 0 && S > 0 && D > 0 && P >= 0, "invalid padded GEMM geometry");
    TORCH_CHECK(B < 2147483000LL && CI <= 65535 && CO <= 65535
                && H < 2147483000LL && Q < 2147483000LL
                && R < 2147483000LL && S < 2147483000LL
                && D < 2147483000LL && P < 2147483000LL,
                "padded GEMM geometry exceeds scalar/grid bounds");
    TORCH_CHECK(H * Q < 2147483000LL && B * (H * Q) < 2147483000LL
                && CI * R < 2147483000LL
                && D * (R - 1) < 2147483000LL,
                "padded GEMM geometry exceeds indexing bounds");
}

inline int im2col(const at::Tensor& x, at::Tensor& col,
                 int B, int CI, int H, int Q, int R, int S, int D, int P,
                 int HO, int NP, hipStream_t st) {
    if (NP == B * HO * Q)
        return rdna2_batched_im2col_launch(x.data_ptr(), col.data_ptr(), B, CI, H, Q, R, S, D, P, HO, st);
    return v7_im2col_padded_launch(x.data_ptr(), col.data_ptr(), B, CI, H, Q, R, S, D, P, HO, NP, st);
}

inline at::Tensor forward_impl(
    const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias,
    int64_t S, int64_t D, int64_t P, int64_t align, int64_t ndim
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
    const int64_t extent = H + 2 * P - D * (R - 1) - 1;
    TORCH_CHECK(extent >= 0 && extent < 2147483000LL, "invalid output extent");
    const int64_t HO = extent / S + 1, Kt = CI * R, L = HO * Q;
    TORCH_CHECK(L > 0 && L < 2147483000LL && B * L < 2147483000LL, "output extent exceeds indexing bounds");
    const int64_t Nt = B * L, NP = padded_extent(Nt, align);
    auto y = ndim == 4 ? at::empty({B, CO, HO, Q}, x.options())
                       : at::empty({B, CO, HO}, x.options());
    const void* bp = (bias.has_value() && bias->defined()) ? bias->data_ptr() : nullptr;
    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();
    auto& sc = get_scratch(dev, st);
    auto col = get_fp16_buf(sc.col_buf, Kt * NP, dev, 48 * 1024 * 1024).view({Kt, NP});
    auto mat = get_fp16_buf(sc.mat_buf, CO * NP, dev, 16 * 1024 * 1024).view({CO, NP});
    int rc = im2col(x, col, B, CI, H, Q, R, S, D, P, HO, NP, st);
    TORCH_CHECK(rc == 0, "padded im2col failed rc=", rc);
    // Keep the production orientation; only N and its leading dimension change.
    at::mm_out(mat, w.view({CO, Kt}), col);
    rc = NP == Nt
        ? rdna2_transpose_cbn_to_bcn_launch(mat.data_ptr(), bp, y.data_ptr(), B, CO, L, bp ? 1 : 0, st)
        : v7_cbn_padded_to_bcn_launch(mat.data_ptr(), bp, y.data_ptr(), B, CO, L, NP, bp ? 1 : 0, st);
    TORCH_CHECK(rc == 0, "padded output transpose failed rc=", rc);
    return y;
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> backward_impl(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& dy,
    int64_t S, int64_t D, int64_t P, bool need_x, bool need_w, bool need_b,
    int64_t align, int64_t ndim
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
    TORCH_CHECK(w.size(1) == CI && dy.size(0) == B && dy.size(1) == CO
                && (ndim == 3 || (w.size(3) == 1 && dy.size(3) == Q)), "backward shape mismatch");
    check_geometry(B, CI, CO, H, Q, R, S, D, P);
    const int64_t extent = H + 2 * P - D * (R - 1) - 1;
    TORCH_CHECK(extent >= 0 && extent < 2147483000LL && HO == extent / S + 1, "backward output extent mismatch");
    const int64_t Kt = CI * R, L = HO * Q;
    TORCH_CHECK(L > 0 && L < 2147483000LL && B * L < 2147483000LL, "backward extent exceeds indexing bounds");
    const int64_t Nt = B * L, NP = padded_extent(Nt, align);
    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();
    auto& sc = get_scratch(dev, st);
    at::Tensor dx, dw, db, dymat;
    if (need_x || need_w) {
        dymat = get_fp16_buf(sc.mat_buf, CO * NP, dev, 16 * 1024 * 1024).view({CO, NP});
        const int rc = NP == Nt
            ? rdna2_transpose_bcn_to_cbn_launch(dy.data_ptr(), dymat.data_ptr(), B, CO, L, st)
            : v7_bcn_to_cbn_padded_launch(dy.data_ptr(), dymat.data_ptr(), B, CO, L, NP, st);
        TORCH_CHECK(rc == 0, "padded dY transpose failed rc=", rc);
    }
    if (need_x) {
        auto dcol = get_fp16_buf(sc.col_buf, Kt * NP, dev, 48 * 1024 * 1024).view({Kt, NP});
        at::mm_out(dcol, w.view({CO, Kt}).t(), dymat);
        dx = at::empty_like(x);
        const int rc = NP == Nt
            ? rdna2_batched_col2im_launch(dcol.data_ptr(), dx.data_ptr(), B, CI, H, Q, R, S, D, P, HO, st)
            : v7_col2im_padded_launch(dcol.data_ptr(), dx.data_ptr(), B, CI, H, Q, R, S, D, P, HO, NP, st);
        TORCH_CHECK(rc == 0, "padded col2im failed rc=", rc);
    }
    if (need_w) {
        auto col = get_fp16_buf(sc.col_buf, Kt * NP, dev, 48 * 1024 * 1024).view({Kt, NP});
        const int rc = im2col(x, col, B, CI, H, Q, R, S, D, P, HO, NP, st);
        TORCH_CHECK(rc == 0, "padded dW im2col failed rc=", rc);
        dw = at::empty_like(w);
        auto dw_mat = dw.view({CO, Kt});
        at::mm_out(dw_mat, dymat, col.t());
    }
    if (need_b) {
        db = at::empty({CO}, dy.options());
        int rc;
        if (dymat.defined()) {
            rc = NP == Nt
                ? rdna2_bias_grad_cn_launch(dymat.data_ptr(), db.data_ptr(), CO, Nt, st)
                : v7_bias_grad_cn_padded_launch(dymat.data_ptr(), db.data_ptr(), CO, Nt, NP, st);
        } else {
            rc = rdna2_bias_grad_bcl_launch(dy.data_ptr(), db.data_ptr(), B, CO, L, st);
        }
        TORCH_CHECK(rc == 0, "padded bias gradient failed rc=", rc);
    }
    return {dx, dw, db};
}

inline at::Tensor c2d_fwd(const at::Tensor& x, const at::Tensor& w,
                         const std::optional<at::Tensor>& b, int64_t S, int64_t P, int64_t align) {
    return forward_impl(x, w, b, S, 1, P, align, 4);
}
inline std::tuple<at::Tensor, at::Tensor, at::Tensor> c2d_bwd(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& dy,
    int64_t S, int64_t P, bool nx, bool nw, bool nb, int64_t align) {
    return backward_impl(x, w, dy, S, 1, P, nx, nw, nb, align, 4);
}
inline at::Tensor c1d_fwd(const at::Tensor& x, const at::Tensor& w,
                         const std::optional<at::Tensor>& b, int64_t S, int64_t D, int64_t P, int64_t align) {
    return forward_impl(x, w, b, S, D, P, align, 3);
}
inline std::tuple<at::Tensor, at::Tensor, at::Tensor> c1d_bwd(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& dy,
    int64_t S, int64_t D, int64_t P, bool nx, bool nw, bool nb, int64_t align) {
    return backward_impl(x, w, dy, S, D, P, nx, nw, nb, align, 3);
}

} // namespace v7_gemm_padded

inline void register_v7_gemm_padded(pybind11::module_& m) {
    m.def("v7_c2d_fwd_padded", &v7_gemm_padded::c2d_fwd);
    m.def("v7_c2d_bwd_padded", &v7_gemm_padded::c2d_bwd);
    m.def("v7_c1d_fwd_padded", &v7_gemm_padded::c1d_fwd);
    m.def("v7_c1d_bwd_padded", &v7_gemm_padded::c1d_bwd);
}
