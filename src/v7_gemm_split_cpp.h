// Split the existing GEMM N dimension without changing row pitch or transforms.
// Include after applio_hip_cpp.cpp validation, scratch helpers, and C ABI declarations.
#pragma once

namespace v7_gemm_split {

inline void check_geometry(int64_t B, int64_t CI, int64_t CO, int64_t H,
                           int64_t Q, int64_t R, int64_t S, int64_t P, int64_t cut) {
    TORCH_CHECK(B > 0 && CI > 0 && CO > 0 && H > 0 && Q > 0 && R > 0
                && S > 0 && P >= 0 && cut > 0, "invalid split GEMM geometry");
    TORCH_CHECK(B < 2147483000LL && CI <= 65535 && CO <= 65535
                && H < 2147483000LL && Q < 2147483000LL
                && R < 2147483000LL && S < 2147483000LL
                && P < 2147483000LL && cut < 2147483000LL,
                "split GEMM geometry exceeds scalar/grid bounds");
    TORCH_CHECK(H * Q < 2147483000LL && B * (H * Q) < 2147483000LL
                && CI * R < 2147483000LL, "split GEMM geometry exceeds indexing bounds");
}

// narrow() creates views: [M,Npart] has physical row stride Nt and inner stride 1.
// No contiguous()/clone()/padding is introduced. at::mm_out receives the original
// destination storage and writes each disjoint column range before its epilogue.
inline void mm_split_n(at::Tensor& out, const at::Tensor& lhs,
                       const at::Tensor& rhs, int64_t cut) {
    const int64_t Nt = rhs.size(1);
    if (cut >= Nt) {
        at::mm_out(out, lhs, rhs);
        return;
    }
    auto rhs_main = rhs.narrow(1, 0, cut);
    auto out_main = out.narrow(1, 0, cut);
    at::mm_out(out_main, lhs, rhs_main);
    auto rhs_tail = rhs.narrow(1, cut, Nt - cut);
    auto out_tail = out.narrow(1, cut, Nt - cut);
    at::mm_out(out_tail, lhs, rhs_tail);
}

inline at::Tensor c2d_fwd(
    const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias,
    int64_t S, int64_t P, int64_t cut
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA/HIP");
    const auto dev = x.device();
    c10::DeviceGuard guard(dev);
    check_fp16_cuda(x, 4, "x", dev);
    check_fp16_cuda(w, 4, "w", dev);
    const int64_t B = x.size(0), CI = x.size(1), H = x.size(2), Q = x.size(3);
    const int64_t CO = w.size(0), R = w.size(2);
    TORCH_CHECK(w.size(1) == CI && w.size(3) == 1, "split c2d weight shape mismatch");
    check_geometry(B, CI, CO, H, Q, R, S, P, cut);
    check_bias_opt(bias, CO, dev);
    const int64_t extent = H + 2 * P - R;
    TORCH_CHECK(extent >= 0 && extent < 2147483000LL, "invalid split c2d output extent");
    const int64_t HO = extent / S + 1, L = HO * Q, Kt = CI * R;
    TORCH_CHECK(L > 0 && L < 2147483000LL && B * L < 2147483000LL, "split c2d output too large");
    const int64_t Nt = B * L;
    auto y = at::empty({B, CO, HO, Q}, x.options());
    const void* bp = (bias.has_value() && bias->defined()) ? bias->data_ptr() : nullptr;
    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();
    auto& sc = get_scratch(dev, st);
    auto col = get_fp16_buf(sc.col_buf, Kt * Nt, dev, 48 * 1024 * 1024).view({Kt, Nt});
    auto mat = get_fp16_buf(sc.mat_buf, CO * Nt, dev, 16 * 1024 * 1024).view({CO, Nt});
    int rc = rdna2_batched_im2col_launch(x.data_ptr(), col.data_ptr(), B, CI, H, Q, R, S, 1, P, HO, st);
    TORCH_CHECK(rc == 0, "split c2d im2col failed rc=", rc);
    mm_split_n(mat, w.view({CO, Kt}), col, cut);
    // Both GEMMs write FP16 convolution values; the original bias boundary follows.
    rc = rdna2_transpose_cbn_to_bcn_launch(mat.data_ptr(), bp, y.data_ptr(), B, CO, L, bp ? 1 : 0, st);
    TORCH_CHECK(rc == 0, "split c2d output transpose failed rc=", rc);
    return y;
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> c2d_bwd(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& dy,
    int64_t S, int64_t P, bool need_x, bool need_w, bool need_b, int64_t cut
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA/HIP");
    const auto dev = x.device();
    c10::DeviceGuard guard(dev);
    check_fp16_cuda(x, 4, "x", dev);
    check_fp16_cuda(w, 4, "w", dev);
    check_fp16_cuda(dy, 4, "dy", dev);
    const int64_t B = x.size(0), CI = x.size(1), H = x.size(2), Q = x.size(3);
    const int64_t CO = w.size(0), R = w.size(2), HO = dy.size(2);
    TORCH_CHECK(w.size(1) == CI && w.size(3) == 1 && dy.size(0) == B
                && dy.size(1) == CO && dy.size(3) == Q, "split c2d backward shape mismatch");
    check_geometry(B, CI, CO, H, Q, R, S, P, cut);
    const int64_t extent = H + 2 * P - R;
    TORCH_CHECK(extent >= 0 && extent < 2147483000LL && HO == extent / S + 1,
                "split c2d backward output extent mismatch");
    const int64_t L = HO * Q, Kt = CI * R;
    TORCH_CHECK(L > 0 && L < 2147483000LL && B * L < 2147483000LL, "split c2d backward too large");
    const int64_t Nt = B * L;
    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();
    auto& sc = get_scratch(dev, st);
    at::Tensor dx, dw, db, dymat;
    if (need_x || need_w) {
        dymat = get_fp16_buf(sc.mat_buf, CO * Nt, dev, 16 * 1024 * 1024).view({CO, Nt});
        const int rc = rdna2_transpose_bcn_to_cbn_launch(dy.data_ptr(), dymat.data_ptr(), B, CO, L, st);
        TORCH_CHECK(rc == 0, "split c2d dY transpose failed rc=", rc);
    }
    if (need_x) {
        auto dcol = get_fp16_buf(sc.col_buf, Kt * Nt, dev, 48 * 1024 * 1024).view({Kt, Nt});
        mm_split_n(dcol, w.view({CO, Kt}).t(), dymat, cut);
        dx = at::empty_like(x);
        const int rc = rdna2_batched_col2im_launch(dcol.data_ptr(), dx.data_ptr(),
            B, CI, H, Q, R, S, 1, P, HO, st);
        TORCH_CHECK(rc == 0, "split c2d col2im failed rc=", rc);
    }
    if (need_w) {
        auto col = get_fp16_buf(sc.col_buf, Kt * Nt, dev, 48 * 1024 * 1024).view({Kt, Nt});
        const int rc = rdna2_batched_im2col_launch(x.data_ptr(), col.data_ptr(),
            B, CI, H, Q, R, S, 1, P, HO, st);
        TORCH_CHECK(rc == 0, "split c2d dW im2col failed rc=", rc);
        dw = at::empty_like(w);
        auto dw_mat = dw.view({CO, Kt});
        // Keep the complete, original FP32 accumulation. Never sum FP16 partial dW.
        at::mm_out(dw_mat, dymat, col.t());
    }
    if (need_b) {
        db = at::empty({CO}, dy.options());
        const int rc = dymat.defined()
            ? rdna2_bias_grad_cn_launch(dymat.data_ptr(), db.data_ptr(), CO, Nt, st)
            : rdna2_bias_grad_bcl_launch(dy.data_ptr(), db.data_ptr(), B, CO, L, st);
        TORCH_CHECK(rc == 0, "split c2d bias gradient failed rc=", rc);
    }
    return {dx, dw, db};
}

} // namespace v7_gemm_split

inline void register_v7_gemm_split(pybind11::module_& m) {
    m.def("v7_c2d_fwd_split", &v7_gemm_split::c2d_fwd);
    m.def("v7_c2d_bwd_split", &v7_gemm_split::c2d_bwd);
}
