// v9 WeightNorm: by-value descriptor batches; no device-pointer H2D staging.
#pragma once
#include "v9_weightnorm_descriptor.h"
#include <vector>
#include <optional>
#include <limits>
#include <pybind11/stl.h>

extern "C" int v9_weightnorm_fwd_batch_launch(const ApplioV9WnBatch*, hipStream_t);
extern "C" int v9_weightnorm_bwd_batch_launch(const ApplioV9WnBatch*, hipStream_t);

namespace v9_wn_detail {
using Tensors = std::vector<at::Tensor>;

static uint64_t ptr(const at::Tensor& t) {
    return t.defined() ? reinterpret_cast<uint64_t>(t.data_ptr()) : 0;
}
static void check_vg(const at::Tensor& v, const at::Tensor& g, const at::Device& dev) {
    TORCH_CHECK(v.defined() && g.defined() && v.is_cuda() && g.is_cuda() &&
                v.device() == dev && g.device() == dev &&
                v.scalar_type() == at::kFloat && g.scalar_type() == at::kFloat &&
                v.is_contiguous() && g.is_contiguous(), "v9 WN needs contiguous FP32 tensors on one HIP device");
    TORCH_CHECK(v.dim() >= 2 && v.size(0) > 0 && v.size(0) <= 65535 &&
                g.dim() == v.dim() && g.size(0) == v.size(0) &&
                g.numel() == v.size(0) && v.numel() / v.size(0) > 0 &&
                v.numel() / v.size(0) <= std::numeric_limits<int>::max(), "v9 WN invalid dim=0 shapes");
}
static int kind(int cols, bool aligned) {
    if (cols <= 256) return 0;
    if (aligned && cols <= 2048) return 1;
    if (aligned && cols <= 5120) return 2;
    return 3;
}
static void push(ApplioV9WnBatch& batch, ApplioV9WnDesc d,
                 hipStream_t stream, bool backward) {
    if (batch.count == 32 || (batch.count && batch.blocks + d.blocks > 65535)) {
        const int rc = backward ? v9_weightnorm_bwd_batch_launch(&batch, stream)
                                : v9_weightnorm_fwd_batch_launch(&batch, stream);
        TORCH_CHECK(rc == 0, "v9 WN batch launch failed: ", rc);
        batch = {};
    }
    d.first_block = batch.blocks;
    batch.desc[batch.count++] = d;
    batch.blocks += d.blocks;
}
static void flush(ApplioV9WnBatch& batch, hipStream_t stream, bool backward) {
    if (!batch.count) return;
    const int rc = backward ? v9_weightnorm_bwd_batch_launch(&batch, stream)
                            : v9_weightnorm_fwd_batch_launch(&batch, stream);
    TORCH_CHECK(rc == 0, "v9 WN final batch launch failed: ", rc);
}
} // namespace v9_wn_detail

std::tuple<v9_wn_detail::Tensors, v9_wn_detail::Tensors, v9_wn_detail::Tensors>
v9_weightnorm_forward(const v9_wn_detail::Tensors& vs, const v9_wn_detail::Tensors& gs,
                     const std::vector<bool>& only_half, bool keep_norms) {
    using namespace v9_wn_detail;
    const size_t count = vs.size();
    TORCH_CHECK(count > 0 && count == gs.size() && count == only_half.size(),
                "v9 WN input list lengths differ or are empty");
    TORCH_CHECK(vs[0].defined() && vs[0].is_cuda(), "v9 WN requires HIP inputs");
    const auto dev = vs[0].device();
    c10::DeviceGuard guard(dev);
    at::NoGradGuard no_grad;
    const auto stream = c10::hip::getCurrentHIPStream(dev.index()).stream();
    Tensors ws(count), hs(count), ns(count);
    ApplioV9WnBatch batch{};
    for (size_t i = 0; i < count; ++i) {
        check_vg(vs[i], gs[i], dev);
        ApplioV9WnDesc d{};
        d.rows = static_cast<int>(vs[i].size(0));
        d.cols = static_cast<int>(vs[i].numel() / d.rows);
        hs[i] = at::empty_like(vs[i], vs[i].options().dtype(at::kHalf));
        const bool aligned = (d.cols & 3) == 0 && (ptr(vs[i]) & 15u) == 0 &&
                             (ptr(hs[i]) & 7u) == 0;
        const bool skip_w = only_half[i] && !vs[i].requires_grad() && !gs[i].requires_grad() &&
                            aligned && d.cols > 256 && d.cols <= 5120;
        ws[i] = skip_w ? hs[i] : at::empty_like(vs[i]);
        if (keep_norms) ns[i] = at::empty_like(gs[i]);
        d.v = ptr(vs[i]); d.g = ptr(gs[i]); d.w = skip_w ? 0 : ptr(ws[i]);
        d.wh = ptr(hs[i]); d.norms = ptr(ns[i]);
        d.kind = kind(d.cols, aligned);
        d.blocks = d.kind == 0 ? (d.rows + 7) / 8 : d.rows;
        push(batch, d, stream, false);
    }
    flush(batch, stream, false);
    return {ws, hs, ns};
}

std::tuple<v9_wn_detail::Tensors, v9_wn_detail::Tensors>
v9_weightnorm_backward(const std::vector<std::optional<at::Tensor>>& grad_ws,
                      const v9_wn_detail::Tensors& vs, const v9_wn_detail::Tensors& gs,
                      const v9_wn_detail::Tensors& ns,
                      const std::vector<bool>& need_v, const std::vector<bool>& need_g) {
    using namespace v9_wn_detail;
    const size_t count = vs.size();
    TORCH_CHECK(count > 0 && gs.size() == count && ns.size() == count &&
                grad_ws.size() == count && need_v.size() == count && need_g.size() == count,
                "v9 WN backward list lengths differ or are empty");
    TORCH_CHECK(vs[0].defined() && vs[0].is_cuda(), "v9 WN requires HIP inputs");
    const auto dev = vs[0].device();
    c10::DeviceGuard guard(dev);
    at::NoGradGuard no_grad;
    const auto stream = c10::hip::getCurrentHIPStream(dev.index()).stream();
    Tensors gvs(count), ggs(count);
    ApplioV9WnBatch batch{};
    for (size_t i = 0; i < count; ++i) {
        if ((!need_v[i] && !need_g[i]) || !grad_ws[i].has_value() || !grad_ws[i]->defined())
            continue;
        check_vg(vs[i], gs[i], dev);
        const auto& gw = *grad_ws[i];
        TORCH_CHECK(gw.is_cuda() && gw.device() == dev && gw.scalar_type() == at::kFloat &&
                    gw.is_contiguous() && gw.sizes() == vs[i].sizes() &&
                    ns[i].defined() && ns[i].device() == dev && ns[i].scalar_type() == at::kFloat &&
                    ns[i].is_contiguous() && ns[i].sizes() == gs[i].sizes(),
                    "v9 WN backward gradient/norm mismatch");
        ApplioV9WnDesc d{};
        d.rows = static_cast<int>(vs[i].size(0));
        d.cols = static_cast<int>(vs[i].numel() / d.rows);
        if (need_v[i]) gvs[i] = at::empty_like(vs[i]);
        if (need_g[i]) ggs[i] = at::empty_like(gs[i]);
        d.v = ptr(vs[i]); d.g = ptr(gs[i]); d.norms = ptr(ns[i]);
        d.gw = ptr(gw); d.gv = ptr(gvs[i]); d.gg = ptr(ggs[i]);
        const bool aligned = (d.cols & 3) == 0 && (d.v & 15u) == 0 &&
                             (d.gw & 15u) == 0 && (!d.gv || (d.gv & 15u) == 0);
        d.kind = kind(d.cols, aligned);
        d.blocks = d.kind == 0 ? (d.rows + 7) / 8 : d.rows;
        push(batch, d, stream, true);
    }
    flush(batch, stream, true);
    return {gvs, ggs};
}

void register_v9_weightnorm(pybind11::module_& m) {
    m.def("v9_weightnorm_forward", &v9_weightnorm_forward,
          pybind11::arg("vs"), pybind11::arg("gs"), pybind11::arg("only_half"),
          pybind11::arg("keep_norms") = true);
    m.def("v9_weightnorm_backward", &v9_weightnorm_backward,
          pybind11::arg("grad_ws"), pybind11::arg("vs"), pybind11::arg("gs"),
          pybind11::arg("norms"), pybind11::arg("need_v"), pybind11::arg("need_g"));
}
