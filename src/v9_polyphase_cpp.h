// v9: forward-only stride-3 polyphase with the existing exact v8 adjoints.
// Include after v8_polyphase_s3_cpp.h. No nonlinear operations or autograd changes.
#pragma once

extern "C" int v9_poly_s3_input_pack_launch(
    const void*, void*, void*, int, int, int, int, hipStream_t);

namespace v9_poly_s3_detail {

static int period_mask(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (!value || !value[0]) return fallback;
    char* end = nullptr;
    const long mask = std::strtol(value, &end, 0);
    return end && *end == '\0' && mask >= 0 && mask <= 255 ? static_cast<int>(mask) : 0;
}

} // namespace v9_poly_s3_detail

bool v9_use_poly_s3_fwd(int64_t B, int64_t CI, int64_t CO, int64_t H,
                       int64_t Q, int64_t R, int64_t S, int64_t P) {
    static const bool enabled = v7_flag("APPLIO_HIP_V9");
    static const int stage3_mask = v9_poly_s3_detail::period_mask("APPLIO_HIP_V9_POLY_S3_MASK", 80);
    static const int stage4_mask = v9_poly_s3_detail::period_mask("APPLIO_HIP_V9_POLY_S4_MASK", 88);
    if (!enabled || B != 8 || R != 5 || S != 3 || P != 2) return false;
    int bit = -1;
    switch (Q) {
        case 2: bit = 0; break;
        case 3: bit = 1; break;
        case 5: bit = 2; break;
        case 7: bit = 3; break;
        case 11: bit = 4; break;
        case 17: bit = 5; break;
        case 23: bit = 6; break;
        case 37: bit = 7; break;
        default: return false;
    }
    if (CI == 128 && CO == 512)
        return (stage3_mask & (1 << bit)) && H == (12800 + 9 * Q - 1) / (9 * Q);
    if (CI == 512 && CO == 1024)
        return (stage4_mask & (1 << bit)) && H == (12800 + 27 * Q - 1) / (27 * Q);
    return false;
}

at::Tensor v9_c2d_fwd_poly_s3(
    const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias,
    int64_t S, int64_t P
) {
    const auto s = v8_poly_s3_detail::check_shape(x, w, bias, S, P);
    c10::DeviceGuard guard(x.device());
    at::NoGradGuard no_grad;
    const auto dev = x.device();
    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();
    auto& sc = get_scratch(dev, st);

    auto U = get_fp16_buf(sc.wino_u_buf, 10LL * s.CO * s.CI, dev, 16 * 1024 * 1024)
        .view({5, s.CO, 2 * s.CI});
    auto W2 = get_fp16_buf(sc.wino_w2_buf, int64_t(s.CO) * s.CI, dev, 2 * 1024 * 1024)
        .view({s.CO, s.CI});
    auto V = get_fp16_buf(sc.wino_v_buf, 10LL * s.CI * s.Nt, dev, 16 * 1024 * 1024)
        .view({5, 2 * s.CI, s.Nt});
    auto Xp0 = get_fp16_buf(sc.col_buf, int64_t(s.CI) * s.Nfull, dev, 48 * 1024 * 1024)
        .view({s.CI, s.Nfull});
    auto M = get_fp16_buf(sc.wino_m_buf, 5LL * s.CO * s.Nt, dev, 16 * 1024 * 1024)
        .view({5, s.CO, s.Nt});
    auto D2 = get_fp16_buf(sc.mat_buf, int64_t(s.CO) * s.Nfull, dev, 16 * 1024 * 1024)
        .view({s.CO, s.Nfull});

    TORCH_CHECK(v8_poly_s3_weight_fwd_launch(w.data_ptr(), U.data_ptr(), W2.data_ptr(),
                                           s.CI, s.CO, st) == 0,
                "v9 polyphase weight transform failed");
    TORCH_CHECK(v9_poly_s3_input_pack_launch(x.data_ptr(), V.data_ptr(), Xp0.data_ptr(),
                                           s.B, s.CI, s.H, s.Q, st) == 0,
                "v9 fused polyphase input pack failed");
    at::bmm_out(M, U, V);
    at::mm_out(D2, W2, Xp0);

    auto y = at::empty({s.B, s.CO, s.HO, s.Q}, x.options());
    const void* bp = bias.has_value() && bias->defined() ? bias->data_ptr() : nullptr;
    TORCH_CHECK(v8_poly_s3_output_fwd_launch(M.data_ptr(), D2.data_ptr(), bp, y.data_ptr(),
                                           s.B, s.CO, s.H, s.Q, st) == 0,
                "v9 polyphase output transform failed");
    return y;
}

void register_v9_polyphase(pybind11::module_& m) {
    m.def("v9_c2d_fwd_poly_s3", &v9_c2d_fwd_poly_s3,
          pybind11::arg("x"), pybind11::arg("w"), pybind11::arg("bias"),
          pybind11::arg("S"), pybind11::arg("P"));
    m.def("v9_use_poly_s3_fwd", &v9_use_poly_s3_fwd,
          pybind11::arg("B"), pybind11::arg("CI"), pybind11::arg("CO"),
          pybind11::arg("H"), pybind11::arg("Q"), pybind11::arg("R"),
          pybind11::arg("S"), pybind11::arg("P"));
}
