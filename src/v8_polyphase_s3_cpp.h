// Opt-In Stride-3 K5 MPD Polyphase F(4,2) + Direct Tap C++ Wrappers (v8).
// Included after v7_winograd_cpp.h in applio_hip_cpp.cpp.
// Strictly gated behind APPLIO_HIP_WINOGRAD_S3=1 (default OFF).
#pragma once
#include <ATen/ops/bmm.h>
#include <ATen/ops/mm.h>
#include <limits>

extern "C" {
int v8_poly_s3_weight_fwd_launch(const void*, void*, void*, int, int, hipStream_t);
int v8_poly_s3_weight_dx_launch(const void*, void*, void*, int, int, hipStream_t);
int v8_poly_s3_input_pack_launch(const void*, void*, void*, int, int, int, int, hipStream_t);
int v8_poly_s3_output_fwd_launch(const void*, const void*, const void*, void*, int, int, int, int, hipStream_t);
int v8_poly_s3_dy_dx_launch(const void*, void*, int, int, int, int, hipStream_t);
int v8_poly_s3_output_dx_launch(const void*, const void*, void*, int, int, int, int, hipStream_t);
int v8_poly_s3_dy_dw_launch(const void*, void*, int, int, int, int, hipStream_t);
int v8_poly_s3_dw_out_launch(const void*, const void*, void*, int, int, hipStream_t);
}

namespace v8_poly_s3_detail {

struct Shape {
    int B, CI, CO, H, HO, Q;
    int64_t Nt, Nfull;
};

static void check_half(const at::Tensor& t, const c10::Device& dev, const char* name) {
    TORCH_CHECK(t.defined() && t.is_cuda() && t.device() == dev &&
                t.scalar_type() == at::kHalf && t.is_contiguous(),
                name, " must be a contiguous Half tensor on the input HIP device");
}

static Shape check_shape(const at::Tensor& x, const at::Tensor& w,
                         const std::optional<at::Tensor>& bias,
                         int64_t S, int64_t P) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 4 && w.dim() == 4,
                "Polyphase S3 expects CUDA/HIP [B,CI,H,Q] and [CO,CI,5,1] tensors");
    check_half(x, x.device(), "x");
    check_half(w, x.device(), "w");
    TORCH_CHECK(S == 3 && P == 2 && w.size(1) == x.size(1) && w.size(2) == 5 && w.size(3) == 1,
                "Polyphase S3 supports K5/S3/P2 only");
    const int64_t B = x.size(0), CI = x.size(1), H = x.size(2), Q = x.size(3), CO = w.size(0);
    TORCH_CHECK(B > 0 && CI > 0 && CO > 0 && H > 0 && Q > 0 &&
                CI * CO <= 0x3fffffffLL, "Polyphase S3 invalid dimensions");
    if (bias.has_value() && bias->defined()) {
        check_half(*bias, x.device(), "bias");
        TORCH_CHECK(bias->dim() == 1 && bias->numel() == CO, "Polyphase S3 bias shape mismatch");
    }
    const int64_t HO = (H + 2 * P - 5) / 3 + 1;
    const int64_t Nt = B * ((HO + 3) / 4) * Q;
    const int64_t Nfull = B * HO * Q;
    TORCH_CHECK(Nt <= std::numeric_limits<int>::max() && Nfull <= std::numeric_limits<int>::max(),
                "Polyphase S3 spatial count overflow");
    return {int(B), int(CI), int(CO), int(H), int(HO), int(Q), Nt, Nfull};
}

} // namespace v8_poly_s3_detail

at::Tensor v8_c2d_fwd_poly_s3(
    const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias,
    int64_t S, int64_t P
) {
    const auto s = v8_poly_s3_detail::check_shape(x, w, bias, S, P);
    c10::DeviceGuard guard(x.device());
    at::NoGradGuard no_grad;
    const auto dev = x.device();
    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();
    auto& sc = get_scratch(dev, st);

    auto U   = get_fp16_buf(sc.wino_u_buf, 5LL * s.CO * (2LL * s.CI), dev, 16 * 1024 * 1024).view({5, s.CO, 2 * s.CI});
    auto W2  = get_fp16_buf(sc.wino_w2_buf, int64_t(s.CO) * s.CI, dev, 2 * 1024 * 1024).view({s.CO, s.CI});
    auto V   = get_fp16_buf(sc.wino_v_buf, 5LL * (2LL * s.CI) * s.Nt, dev, 16 * 1024 * 1024).view({5, 2 * s.CI, s.Nt});
    auto Xp0 = get_fp16_buf(sc.col_buf, int64_t(s.CI) * s.Nfull, dev, 48 * 1024 * 1024).view({s.CI, s.Nfull});
    auto M   = get_fp16_buf(sc.wino_m_buf, 5LL * s.CO * s.Nt, dev, 16 * 1024 * 1024).view({5, s.CO, s.Nt});
    auto D2  = get_fp16_buf(sc.mat_buf, int64_t(s.CO) * s.Nfull, dev, 16 * 1024 * 1024).view({s.CO, s.Nfull});

    TORCH_CHECK(v8_poly_s3_weight_fwd_launch(w.data_ptr(), U.data_ptr(), W2.data_ptr(), s.CI, s.CO, st) == 0,
                "v8_poly_s3_weight_fwd_launch failed");
    TORCH_CHECK(v8_poly_s3_input_pack_launch(x.data_ptr(), V.data_ptr(), Xp0.data_ptr(), s.B, s.CI, s.H, s.Q, st) == 0,
                "v8_poly_s3_input_pack_launch failed");

    at::bmm_out(M, U, V);
    at::mm_out(D2, W2, Xp0);

    auto y = at::empty({s.B, s.CO, s.HO, s.Q}, x.options());
    const void* bp = (bias.has_value() && bias->defined()) ? bias->data_ptr() : nullptr;
    TORCH_CHECK(v8_poly_s3_output_fwd_launch(M.data_ptr(), D2.data_ptr(), bp, y.data_ptr(),
                                             s.B, s.CO, s.H, s.Q, st) == 0,
                "v8_poly_s3_output_fwd_launch failed");
    return y;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> v8_c2d_bwd_poly_s3(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& dy,
    int64_t S, int64_t P, bool nx, bool nw, bool nb
) {
    const auto s = v8_poly_s3_detail::check_shape(x, w, std::nullopt, S, P);
    v8_poly_s3_detail::check_half(dy, x.device(), "dy");
    TORCH_CHECK(dy.dim() == 4 && dy.size(0) == s.B && dy.size(1) == s.CO &&
                dy.size(2) == s.HO && dy.size(3) == s.Q, "Polyphase S3 dy shape mismatch");
    c10::DeviceGuard guard(x.device());
    at::NoGradGuard no_grad;
    const auto dev = x.device();
    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();
    auto& sc = get_scratch(dev, st);

    at::Tensor dx, dw, db;
    at::Tensor dymat;
    if (nx || nw || nb) {
        dymat = get_fp16_buf(sc.mat_buf, int64_t(s.CO) * s.Nfull, dev, 16 * 1024 * 1024).view({s.CO, s.Nfull});
        TORCH_CHECK(rdna2_transpose_bcn_to_cbn_launch(dy.data_ptr(), dymat.data_ptr(),
                                                      s.B, s.CO, s.HO * s.Q, st) == 0,
                    "Polyphase S3 dY transpose failed");
    }

    if (nx) {
        auto U_dx  = get_fp16_buf(sc.wino_u_buf, 5LL * (2LL * s.CI) * s.CO, dev, 16 * 1024 * 1024).view({5, 2 * s.CI, s.CO});
        auto W2    = get_fp16_buf(sc.wino_w2_buf, int64_t(s.CO) * s.CI, dev, 2 * 1024 * 1024).view({s.CO, s.CI});
        auto V_dy  = get_fp16_buf(sc.wino_v_buf, 5LL * s.CO * s.Nt, dev, 16 * 1024 * 1024).view({5, s.CO, s.Nt});
        auto M_dx  = get_fp16_buf(sc.wino_m_buf, 5LL * (2LL * s.CI) * s.Nt, dev, 16 * 1024 * 1024).view({5, 2 * s.CI, s.Nt});
        auto D2_dx = get_fp16_buf(sc.col_buf, int64_t(s.CI) * s.Nfull, dev, 48 * 1024 * 1024).view({s.CI, s.Nfull});

        TORCH_CHECK(v8_poly_s3_weight_dx_launch(w.data_ptr(), U_dx.data_ptr(), W2.data_ptr(), s.CI, s.CO, st) == 0,
                    "v8_poly_s3_weight_dx_launch failed");
        TORCH_CHECK(v8_poly_s3_dy_dx_launch(dy.data_ptr(), V_dy.data_ptr(), s.B, s.CO, s.H, s.Q, st) == 0,
                    "v8_poly_s3_dy_dx_launch failed");

        at::bmm_out(M_dx, U_dx, V_dy);
        at::mm_out(D2_dx, W2.t(), dymat);

        dx = at::empty({s.B, s.CI, s.H, s.Q}, x.options());
        TORCH_CHECK(v8_poly_s3_output_dx_launch(M_dx.data_ptr(), D2_dx.data_ptr(), dx.data_ptr(),
                                                s.B, s.CI, s.H, s.Q, st) == 0,
                    "v8_poly_s3_output_dx_launch failed");
    }

    if (nw) {
        auto V   = get_fp16_buf(sc.wino_v_buf, 5LL * (2LL * s.CI) * s.Nt, dev, 16 * 1024 * 1024).view({5, 2 * s.CI, s.Nt});
        auto Xp0 = get_fp16_buf(sc.col_buf, int64_t(s.CI) * s.Nfull, dev, 48 * 1024 * 1024).view({s.CI, s.Nfull});
        auto Z   = get_fp16_buf(sc.wino_m_buf, 5LL * s.CO * s.Nt, dev, 16 * 1024 * 1024).view({5, s.CO, s.Nt});
        auto dU  = get_fp16_buf(sc.wino_u_buf, 5LL * s.CO * (2LL * s.CI), dev, 16 * 1024 * 1024).view({5, s.CO, 2 * s.CI});
        auto dW2 = get_fp16_buf(sc.wino_w2_buf, int64_t(s.CO) * s.CI, dev, 2 * 1024 * 1024).view({s.CO, s.CI});

        TORCH_CHECK(v8_poly_s3_input_pack_launch(x.data_ptr(), V.data_ptr(), Xp0.data_ptr(),
                                                 s.B, s.CI, s.H, s.Q, st) == 0,
                    "v8_poly_s3_input_pack_launch dW failed");
        TORCH_CHECK(v8_poly_s3_dy_dw_launch(dy.data_ptr(), Z.data_ptr(), s.B, s.CO, s.H, s.Q, st) == 0,
                    "v8_poly_s3_dy_dw_launch failed");

        at::bmm_out(dU, Z, V.transpose(1, 2));
        at::mm_out(dW2, dymat, Xp0.t());

        dw = at::empty_like(w);
        TORCH_CHECK(v8_poly_s3_dw_out_launch(dU.data_ptr(), dW2.data_ptr(), dw.data_ptr(), s.CI, s.CO, st) == 0,
                    "v8_poly_s3_dw_out_launch failed");
    }

    if (nb) {
        db = at::empty({s.CO}, dy.options());
        TORCH_CHECK(rdna2_bias_grad_cn_launch(dymat.data_ptr(), db.data_ptr(), s.CO, int(s.Nfull), st) == 0,
                    "Polyphase S3 bias CN reduction failed");
    }
    return {dx, dw, db};
}

void register_v8_polyphase_s3(pybind11::module_& module) {
    module.def("v8_c2d_fwd_poly_s3", &v8_c2d_fwd_poly_s3,
               pybind11::arg("x"), pybind11::arg("w"), pybind11::arg("bias"),
               pybind11::arg("S"), pybind11::arg("P"));
    module.def("v8_c2d_bwd_poly_s3", &v8_c2d_bwd_poly_s3,
               pybind11::arg("x"), pybind11::arg("w"), pybind11::arg("dy"),
               pybind11::arg("S"), pybind11::arg("P"),
               pybind11::arg("nx"), pybind11::arg("nw"), pybind11::arg("nb"));
}
