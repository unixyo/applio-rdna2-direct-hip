// Include after the main extension includes, before PYBIND11_MODULE.
#pragma once
#include <array>
#include <limits>

extern "C" int rdna2_v7_cast3_launch(
    const void*, const void*, const void*, void*, void*, void*,
    int64_t, int64_t, int64_t, int, hipStream_t);
extern "C" int rdna2_v7_weight_norm_shadow_launch(
    const void*, const void*, void*, void*, void*, int, int, hipStream_t);

std::tuple<at::Tensor, at::Tensor, at::Tensor> v7_cast3(
    const std::optional<at::Tensor>& t0,
    const std::optional<at::Tensor>& t1,
    const std::optional<at::Tensor>& t2, bool to_half) {
    const std::optional<at::Tensor>* args[3] = {&t0, &t1, &t2};
    const at::Tensor* first = nullptr;
    for (int i = 0; i < 3; ++i)
        if (args[i]->has_value() && args[i]->value().defined()) {
            first = &args[i]->value(); break;
        }
    if (!first) return {at::Tensor(), at::Tensor(), at::Tensor()};
    TORCH_CHECK(first->is_cuda(), "v7_cast3 requires CUDA/HIP tensors");
    const auto dev = first->device();
    c10::DeviceGuard guard(dev);
    const auto target = to_half ? at::kHalf : at::kFloat;
    const auto source = to_half ? at::kFloat : at::kHalf;
    std::array<at::Tensor, 3> result;
    const void* ip[3] = {nullptr, nullptr, nullptr};
    void* op[3] = {nullptr, nullptr, nullptr};
    int64_t count[3] = {0, 0, 0};
    for (int i = 0; i < 3; ++i) {
        if (!args[i]->has_value() || !args[i]->value().defined()) continue;
        const auto& t = args[i]->value();
        TORCH_CHECK(t.is_cuda() && t.device() == dev && t.is_contiguous(),
                    "v7_cast3 tensors must be contiguous and share a CUDA/HIP device");
        TORCH_CHECK(t.scalar_type() == source || t.scalar_type() == target,
                    "v7_cast3 supports float32/float16 only");
        if (t.scalar_type() == target) result[i] = t;
        else {
            result[i] = at::empty_like(t, t.options().dtype(target));
            ip[i] = t.data_ptr(); op[i] = result[i].data_ptr(); count[i] = t.numel();
            TORCH_CHECK((count[i]+1023)/1024 <= std::numeric_limits<int>::max()/3,
                        "v7_cast3 tensor is too large");
        }
    }
    const auto stream = c10::hip::getCurrentHIPStream(dev.index()).stream();
    int rc = rdna2_v7_cast3_launch(ip[0],ip[1],ip[2],op[0],op[1],op[2],
                                 count[0],count[1],count[2],to_half ? 1 : 0,stream);
    TORCH_CHECK(rc == 0, "v7_cast3 launch failed: ", rc);
    return {result[0], result[1], result[2]};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> v7_weight_norm_shadow(
    const at::Tensor& v, const at::Tensor& g) {
    TORCH_CHECK(v.is_cuda() && g.is_cuda() && v.device() == g.device(),
                "v7 WN requires tensors on one CUDA/HIP device");
    TORCH_CHECK(v.scalar_type() == at::kFloat && g.scalar_type() == at::kFloat &&
                v.is_contiguous() && g.is_contiguous(), "v7 WN requires contiguous float32");
    TORCH_CHECK(v.dim() >= 2 && v.size(0) > 0 && g.dim() == v.dim() &&
                g.size(0) == v.size(0) && g.numel() == v.size(0),
                "v7 WN supports dim=0 normalization only");
    const int64_t rows = v.size(0), cols = v.numel()/rows;
    TORCH_CHECK(cols > 0 && cols%4 == 0 &&
                rows <= std::numeric_limits<int>::max() && cols <= std::numeric_limits<int>::max() &&
                reinterpret_cast<uintptr_t>(v.data_ptr())%16 == 0,
                "v7 WN requires vector-aligned rows");
    c10::DeviceGuard guard(v.device());
    auto w = at::empty_like(v);
    auto wh = at::empty_like(v, v.options().dtype(at::kHalf));
    auto norms = at::empty_like(g);
    const auto stream = c10::hip::getCurrentHIPStream(v.device().index()).stream();
    int rc = rdna2_v7_weight_norm_shadow_launch(v.data_ptr(),g.data_ptr(),w.data_ptr(),
                                              wh.data_ptr(),norms.data_ptr(),rows,cols,stream);
    TORCH_CHECK(rc == 0, "v7 WN launch failed: ", rc);
    return {w,wh,norms};
}

void register_applio_cast_fusion(pybind11::module_& m) {
    m.def("v7_cast3", &v7_cast3);
    m.def("v7_weight_norm_shadow", &v7_weight_norm_shadow);
}
