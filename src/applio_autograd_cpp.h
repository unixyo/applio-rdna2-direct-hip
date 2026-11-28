// C++ autograd wrapper for the existing first-order Conv kernels.
// Include after c1d/c2d/gconv1d/K1 implementations and applio_cast_fusion_cpp.h.
#pragma once
#include <torch/csrc/autograd/custom_function.h>
#include <ATen/ops/conv1d.h>
#include <ATen/ops/conv2d.h>
#include <ATen/ops/conv_transpose1d.h>
#include <ATen/ops/convolution_backward.h>
#include <ATen/ops/_weight_norm_interface_backward.h>
#include <pybind11/stl.h>
#include <array>
#include <vector>

namespace applio_v7 {
using Tensor = at::Tensor;
using OptionalTensor = std::optional<Tensor>;
using GradTuple = std::tuple<Tensor, Tensor, Tensor>;
// kind, stride, dilation, padding, groups, fwd, dx, dw, split.
// kinds: 0=K1, 1=Conv1d, 2=Conv2d(Kx1), 3=grouped Conv1d, 4=ConvTranspose1d.
// modes: 1=bgemm, 2=HIP, 3=native. v08/v10 stay in Python.
using ConvConfig = std::array<int64_t, 9>;

static OptionalTensor optional_tensor(const Tensor& t) {
    return t.defined() ? OptionalTensor(t) : std::nullopt;
}

class ConvAutograd : public torch::autograd::Function<ConvAutograd> {
public:
    static Tensor forward(torch::autograd::AutogradContext* ctx,
                          const Tensor& source_x, const Tensor& source_w,
                          const OptionalTensor& optional_b, const OptionalTensor& optional_shadow,
                          ConvConfig cfg, bool fused_cast) {
        // Optional inputs must stay optional through Function::apply: undefined
        // Tensor inputs have no device for its InputMetadata constructor.
        const Tensor source_b = optional_b.value_or(Tensor());
        const Tensor shadow_w = optional_shadow.value_or(Tensor());
        TORCH_CHECK(cfg[0] >= 0 && cfg[0] <= 4, "v7 Conv kind is invalid");
        TORCH_CHECK(cfg[1] > 0 && cfg[2] > 0 && cfg[3] >= 0 &&
                    cfg[4] > 0 && cfg[8] > 0, "v7 Conv parameters are invalid");
        for (int i = 5; i <= 7; ++i)
            TORCH_CHECK(cfg[i] >= 1 && cfg[i] <= 3, "v7 Conv mode is invalid");
        if (cfg[0] == 3)
            TORCH_CHECK(cfg[2] == 1 && cfg[5] != 1 && cfg[6] != 1 && cfg[7] != 1,
                        "grouped Conv1d requires dilation=1 and HIP/native modes");
        if (cfg[0] == 4)
            TORCH_CHECK(cfg[2] == 1 && cfg[4] == 1,
                        "ConvTranspose1d requires dilation=1 and groups=1");
        TORCH_CHECK(source_x.is_cuda() && source_w.is_cuda() &&
                    source_x.device() == source_w.device(), "v7 Conv requires one HIP device");
        TORCH_CHECK(source_x.scalar_type() == at::kHalf || source_x.scalar_type() == at::kFloat,
                    "v7 Conv input must be float16/float32");
        TORCH_CHECK(source_w.scalar_type() == at::kHalf || source_w.scalar_type() == at::kFloat,
                    "v7 Conv weight must be float16/float32");
        TORCH_CHECK(!source_b.defined() ||
                    (source_b.device() == source_x.device() &&
                     (source_b.scalar_type() == at::kHalf || source_b.scalar_type() == at::kFloat)),
                    "v7 Conv bias must be float16/float32 on the input device");
        c10::DeviceGuard guard(source_x.device());
        const int float_mask = (source_x.scalar_type() == at::kFloat ? 1 : 0) |
                               (source_w.scalar_type() == at::kFloat ? 2 : 0) |
                               (source_b.defined() && source_b.scalar_type() == at::kFloat ? 4 : 0);
        Tensor x = source_x.contiguous(), w = source_w.contiguous();
        Tensor b = source_b.defined() ? source_b.contiguous() : Tensor();
        if (shadow_w.defined()) {
            TORCH_CHECK(fused_cast && source_w.scalar_type() == at::kFloat &&
                        !shadow_w.requires_grad() && shadow_w.is_contiguous() &&
                        shadow_w.scalar_type() == at::kHalf &&
                        shadow_w.device() == source_w.device() &&
                        shadow_w.sizes() == source_w.sizes(), "v7 Conv has an invalid detached Half shadow");
        }
        if (fused_cast) {
            if (float_mask != 0) {
                auto cast = v7_cast3(x, shadow_w.defined() ? std::nullopt : optional_tensor(w),
                                    optional_tensor(b), true);
                x = std::get<0>(cast);
                w = shadow_w.defined() ? shadow_w : std::get<1>(cast);
                b = std::get<2>(cast);
            }
        } else {
            TORCH_CHECK(float_mask == 0 && !shadow_w.defined(),
                        "v7 Conv without fused casts expects externally cast Half inputs");
        }

        // Save exactly the Half values used by the original Python Functions.
        // The original FP32 inputs remain the autograd edges; detached shadows
        // only avoid recomputing the FP32 -> Half data conversion.
        ctx->save_for_backward({x, w});
        std::vector<int64_t> saved(cfg.begin(), cfg.end());
        saved.push_back(float_mask);
        saved.push_back(source_b.defined() ? 1 : 0);
        ctx->saved_data["cfg"] = std::move(saved);
        ctx->set_materialize_grads(false);
        const auto bias = optional_tensor(b);
        const int kind = cfg[0], S = cfg[1], D = cfg[2], P = cfg[3], G = cfg[4];
        const int fwd = cfg[5];
        if (kind == 0) return c1d_k1_fwd(x, w, bias);
        if (fwd == 3) {
            if (kind == 2) return at::conv2d(x, w, bias, {S, 1}, {P, 0}, {1, 1}, 1);
            if (kind == 4) return at::conv_transpose1d(x, w, bias, {S}, {P}, {0}, 1, {1});
            return at::conv1d(x, w, bias, {S}, {P}, {D}, G);
        }
        if (kind == 1) return c1d_fwd(x, w, bias, S, D, P, fwd);
        if (kind == 2) return c2d_fwd(x, w, bias, S, P, fwd);
        if (kind == 4) return c1d_transpose_fwd(x, w, bias, S, P, fwd);
        return gconv1d_fwd(x, w, bias, S, P, G);
    }

    static torch::autograd::variable_list backward(
            torch::autograd::AutogradContext* ctx,
            torch::autograd::variable_list grad_outputs) {
        // The Python implementations are @once_differentiable as well.
        TORCH_CHECK(!at::GradMode::is_enabled(), "v7 Conv supports first-order gradients only");
        if (!grad_outputs[0].defined()) return {Tensor(), Tensor(), Tensor(), Tensor(), Tensor(), Tensor()};
        const auto saved = ctx->get_saved_variables();
        const Tensor& x = saved[0];
        const Tensor& w = saved[1];
        c10::DeviceGuard guard(x.device());
        const auto cfg = ctx->saved_data["cfg"].toIntVector();
        const int kind = cfg[0], S = cfg[1], D = cfg[2], P = cfg[3], G = cfg[4];
        const int split = cfg[8], float_mask = cfg[9];
        const bool need_x = ctx->needs_input_grad(0);
        const bool need_w = ctx->needs_input_grad(1);
        // Optional absent inputs are omitted from C++ next_edges. x/w remain
        // indices 0/1; index 2 is bias only when that optional input exists.
        const bool need_b = cfg[10] != 0 && ctx->needs_input_grad(2);
        const auto dy = grad_outputs[0].contiguous();
        Tensor dx, dw, db;
        if (kind == 0) {
            std::tie(dx, dw, db) = c1d_k1_bwd(x, w, dy, need_x, need_w, need_b);
        } else {
            const bool nat_x = need_x && cfg[6] == 3;
            const bool nat_w = need_w && cfg[7] == 3;
            // Preserve native-first dispatch and the existing custom bias reduction.
            if (nat_x || nat_w) {
                GradTuple native;
                if (kind == 2) {
                    native = at::convolution_backward(dy, x, w, std::nullopt,
                        {S, 1}, {P, 0}, {1, 1}, false, {0, 0}, 1,
                        {nat_x, nat_w, false});
                } else if (kind == 4) {
                    native = at::convolution_backward(dy, x, w, std::nullopt,
                        {S}, {P}, {1}, true, {0}, 1, {nat_x, nat_w, false});
                } else {
                    native = at::convolution_backward(dy, x, w, std::nullopt,
                        {S}, {P}, {D}, false, {0}, G, {nat_x, nat_w, false});
                }
                if (nat_x) dx = std::get<0>(native);
                if (nat_w) dw = std::get<1>(native);
            }
            const int dx_mode = need_x && !nat_x ? cfg[6] : 0;
            const int dw_mode = need_w && !nat_w ? cfg[7] : 0;
            if (dx_mode || dw_mode || need_b) {
                GradTuple custom;
                if (kind == 1) {
                    custom = c1d_bwd(x, w, dy, S, D, P, dx_mode, dw_mode, need_b, split);
                } else if (kind == 2) {
                    custom = c2d_bwd(x, w, dy, S, P, dx_mode, dw_mode, need_b, split);
                } else if (kind == 4) {
                    custom = c1d_transpose_bwd(x, w, dy, S, P, dx_mode, dw_mode, need_b, split);
                } else {
                    custom = gconv1d_bwd(x, w, dy, S, P, G, dx_mode != 0, dw_mode != 0, need_b, split);
                }
                if (dx_mode) dx = std::get<0>(custom);
                if (dw_mode) dw = std::get<1>(custom);
                if (need_b) db = std::get<2>(custom);
            }
        }
        // Each real/fake call widens its own rounded Half gradients BEFORE the
        // two FP32 weight edges accumulate into a shared normalized-weight node.
        // Never expose a shared Half cast autograd edge for trainable weights.
        if (float_mask != 0) {
            const auto f32 = v7_cast3(
                (float_mask & 1) && dx.defined() ? optional_tensor(dx.contiguous()) : std::nullopt,
                (float_mask & 2) && dw.defined() ? optional_tensor(dw.contiguous()) : std::nullopt,
                (float_mask & 4) && db.defined() ? optional_tensor(db.contiguous()) : std::nullopt, false);
            if (float_mask & 1) dx = std::get<0>(f32);
            if (float_mask & 2) dw = std::get<1>(f32);
            if (float_mask & 4) db = std::get<2>(f32);
        }
        return {dx, dw, db, Tensor(), Tensor(), Tensor()};
    }
};

static Tensor conv_forward_nograd(const Tensor& source_x, const Tensor& source_w,
                                  const OptionalTensor& optional_b, const OptionalTensor& optional_shadow,
                                  const ConvConfig& cfg, bool fused_cast) {
    const Tensor source_b = optional_b.value_or(Tensor());
    const Tensor shadow_w = optional_shadow.value_or(Tensor());
    TORCH_CHECK(cfg[0] >= 0 && cfg[0] <= 4, "v7 Conv kind is invalid");
    TORCH_CHECK(cfg[1] > 0 && cfg[2] > 0 && cfg[3] >= 0 &&
                cfg[4] > 0 && cfg[8] > 0, "v7 Conv parameters are invalid");
    for (int i = 5; i <= 7; ++i)
        TORCH_CHECK(cfg[i] >= 1 && cfg[i] <= 3, "v7 Conv mode is invalid");
    if (cfg[0] == 3)
        TORCH_CHECK(cfg[5] != 1 && cfg[6] != 1 && cfg[7] != 1,
                    "grouped Conv1d supports HIP/native modes");
    if (cfg[0] == 4)
        TORCH_CHECK(cfg[2] == 1 && cfg[4] == 1,
                    "ConvTranspose1d requires dilation=1 and groups=1");
    TORCH_CHECK(source_x.is_cuda() && source_w.is_cuda() &&
                source_x.device() == source_w.device(), "v7 Conv requires one HIP device");
    TORCH_CHECK(source_x.scalar_type() == at::kHalf || source_x.scalar_type() == at::kFloat,
                "v7 Conv input must be float16/float32");
    TORCH_CHECK(source_w.scalar_type() == at::kHalf || source_w.scalar_type() == at::kFloat,
                "v7 Conv weight must be float16/float32");
    TORCH_CHECK(!source_b.defined() ||
                (source_b.device() == source_x.device() &&
                 (source_b.scalar_type() == at::kHalf || source_b.scalar_type() == at::kFloat)),
                "v7 Conv bias must be float16/float32 on the input device");
    c10::DeviceGuard guard(source_x.device());
    const int float_mask = (source_x.scalar_type() == at::kFloat ? 1 : 0) |
                           (source_w.scalar_type() == at::kFloat ? 2 : 0) |
                           (source_b.defined() && source_b.scalar_type() == at::kFloat ? 4 : 0);
    Tensor x = source_x.contiguous(), w = source_w.contiguous();
    Tensor b = source_b.defined() ? source_b.contiguous() : Tensor();
    if (shadow_w.defined()) {
        TORCH_CHECK(fused_cast && source_w.scalar_type() == at::kFloat &&
                    !shadow_w.requires_grad() && shadow_w.is_contiguous() &&
                    shadow_w.scalar_type() == at::kHalf &&
                    shadow_w.device() == source_w.device() &&
                    shadow_w.sizes() == source_w.sizes(), "v7 Conv has an invalid detached Half shadow");
    }
    if (fused_cast) {
        if (float_mask != 0) {
            auto cast = v7_cast3(x, shadow_w.defined() ? std::nullopt : optional_tensor(w),
                                optional_tensor(b), true);
            x = std::get<0>(cast);
            w = shadow_w.defined() ? shadow_w : std::get<1>(cast);
            b = std::get<2>(cast);
        }
    } else {
        TORCH_CHECK(float_mask == 0 && !shadow_w.defined(),
                    "v7 Conv without fused casts expects externally cast Half inputs");
    }
    const auto bias = optional_tensor(b);
    const int kind = cfg[0], S = cfg[1], D = cfg[2], P = cfg[3], G = cfg[4], fwd = cfg[5];
    if (kind == 0) return c1d_k1_fwd(x, w, bias);
    if (fwd == 3) {
        if (kind == 2) return at::conv2d(x, w, bias, {S, 1}, {P, 0}, {1, 1}, 1);
        if (kind == 4) return at::conv_transpose1d(x, w, bias, {S}, {P}, {0}, 1, {1});
        return at::conv1d(x, w, bias, {S}, {P}, {D}, G);
    }
    if (kind == 1) return c1d_fwd(x, w, bias, S, D, P, fwd);
    if (kind == 2) return c2d_fwd(x, w, bias, S, P, fwd);
    if (kind == 4) return c1d_transpose_fwd(x, w, bias, S, P, fwd);
    return gconv1d_fwd(x, w, bias, S, P, G);
}

static Tensor conv_autograd(const Tensor& x, const Tensor& w,
                            const OptionalTensor& bias, const OptionalTensor& shadow_w,
                            ConvConfig config, bool fused_cast) {
    const bool any_req_grad = x.requires_grad() || w.requires_grad() ||
                              (bias.has_value() && bias->defined() && bias->requires_grad());
    if (!at::GradMode::is_enabled() || !any_req_grad) {
        return conv_forward_nograd(x, w, bias, shadow_w, config, fused_cast);
    }
    return ConvAutograd::apply(x, w, bias, shadow_w, config, fused_cast);
}
class WeightNormAutograd : public torch::autograd::Function<WeightNormAutograd> {
public:
    static torch::autograd::variable_list forward(
            torch::autograd::AutogradContext* ctx,
            const Tensor& v, const Tensor& g, bool use_v8) {
        auto out = use_v8 ? v8_weight_norm_shadow(v, g) : v7_weight_norm_shadow(v, g);
        Tensor w = std::get<0>(out);
        Tensor wh = std::get<1>(out);
        Tensor norms = std::get<2>(out);
        ctx->save_for_backward({v, g, norms});
        ctx->saved_data["use_v8"] = use_v8;
        ctx->set_materialize_grads(false);
        ctx->mark_non_differentiable({wh});
        return {w, wh};
    }

    static torch::autograd::variable_list backward(
            torch::autograd::AutogradContext* ctx,
            torch::autograd::variable_list grad_outputs) {
        TORCH_CHECK(!at::GradMode::is_enabled(), "v8 WeightNorm supports first-order gradients only");
        if (!grad_outputs[0].defined()) return {Tensor(), Tensor(), Tensor()};
        const bool need_v = ctx->needs_input_grad(0);
        const bool need_g = ctx->needs_input_grad(1);
        if (!need_v && !need_g) return {Tensor(), Tensor(), Tensor()};
        const auto saved = ctx->get_saved_variables();
        const Tensor& v = saved[0];
        const Tensor& g = saved[1];
        const Tensor& norms = saved[2];
        const bool use_v8 = ctx->saved_data["use_v8"].toBool();
        const Tensor gw = grad_outputs[0].contiguous();
        if (use_v8) {
            auto grads = v8_weight_norm_bwd(gw, v, g, norms, need_v, need_g);
            return {need_v ? std::get<0>(grads) : Tensor(),
                    need_g ? std::get<1>(grads) : Tensor(),
                    Tensor()};
        }
        auto grads = at::_weight_norm_interface_backward(gw, v, g, norms, 0);
        return {need_v ? std::get<0>(grads) : Tensor(),
                need_g ? std::get<1>(grads) : Tensor(),
                Tensor()};
    }
};

static std::tuple<Tensor, Tensor> weight_norm_autograd(
        const Tensor& v, const Tensor& g, bool use_v8, bool allow_only_half) {
    if (!at::GradMode::is_enabled() || (!v.requires_grad() && !g.requires_grad())) {
        return v8_weight_norm_shadow_nograd(v, g, use_v8, allow_only_half);
    }
    auto res = WeightNormAutograd::apply(v, g, use_v8);
    return {res[0], res[1]};
}

} // namespace applio_v7

void register_applio_autograd(pybind11::module_& m) {
    m.def("v7_conv_autograd", &applio_v7::conv_autograd,
          pybind11::arg("x"), pybind11::arg("w"), pybind11::arg("bias"),
          pybind11::arg("shadow_w"), pybind11::arg("config"), pybind11::arg("fused_cast"));
    m.def("v8_weight_norm_autograd", &applio_v7::weight_norm_autograd,
          pybind11::arg("v"), pybind11::arg("g"), pybind11::arg("use_v8"),
          pybind11::arg("allow_only_half") = false);
}
