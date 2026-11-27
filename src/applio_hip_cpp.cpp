// Hardened C++ PyTorch Extension Shim for Applio RDNA2 Direct HIP Kernels (v6.2).
// - HIPGuard device binding + full TORCH_CHECK validation (CUDA/FP16/contiguous/ndim)
// - Per-(device, stream) mutex-protected scratch workspaces (multi-stream/multi-GPU safe, no teardown UB)
// - Single-source-of-truth DIRECT_FP16 selection inside HIP launchers (always valid PART buffer)
// - Per-tensor AdamW step_dev / bc_buf support
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>

extern "C" {
int v7_c1d_implicit_launch(const void*, const void*, const void*, void*, void*, int,int,int,int,int,int,int,int,int, hipStream_t);
int rdna2_conv1d_dw_multir_launch(const void*, const void*, void*, void*, int,int,int,int,int,int,int,int,int,int,int,int, hipStream_t);
int rdna2_conv1d_fwd_launch(const void*, const void*, const void*, void*, int,int,int,int,int,int,int,int,int,int,int, hipStream_t);
int rdna2_conv1d_dx_launch(const void*, const void*, void*, int,int,int,int,int,int,int,int,int,int, hipStream_t);
int rdna2_conv1d_dw_launch(const void*, const void*, void*, void*, int,int,int,int,int,int,int,int,int,int,int, hipStream_t);
int rdna2_conv2d_kx1_fwd_launch(const void*, const void*, const void*, void*, int,int,int,int,int,int,int,int,int,int,int, hipStream_t);
int rdna2_conv2d_kx1_dx_launch(const void*, const void*, void*, int,int,int,int,int,int,int,int,int, hipStream_t);
int rdna2_conv2d_kx1_dw_launch(const void*, const void*, void*, void*, int,int,int,int,int,int,int,int,int,int, hipStream_t);
int rdna2_gconv1d_ci4_fwd_launch(const void*, const void*, const void*, void*, int,int,int,int,int,int,int,int,int,int, hipStream_t);
int rdna2_gconv1d_ci4_dx_launch(const void*, const void*, void*, int,int,int,int,int,int,int,int,int, hipStream_t);
int rdna2_gconv1d_ci4_dw_launch(const void*, const void*, void*, void*, int,int,int,int,int,int,int,int,int,int, hipStream_t);
int rdna2_batched_im2col_launch(const void*, void*, int,int,int,int,int,int,int,int,int, hipStream_t);
int rdna2_batched_col2im_launch(const void*, void*, int,int,int,int,int,int,int,int,int, hipStream_t);
int rdna2_transpose_cbn_to_bcn_launch(const void*, const void*, void*, int,int,int,int, hipStream_t);
int rdna2_transpose_bcn_to_cbn_launch(const void*, void*, int,int,int, hipStream_t);
int rdna2_bias_grad_cn_launch(const void*, void*, int,int, hipStream_t);
int rdna2_bias_grad_bcl_launch(const void*, void*, int,int,int, hipStream_t);
int rdna2_exact_adamw_chunked_launch(void*, const void*, void*, void*, const void*, const void*, const void*, const void*, void*, void*, int, int, double,double,double,double,double, hipStream_t);
int rdna2_fast_adamw_chunked_launch(void*, const void*, void*, void*, const void*, const void*, const void*, const void*, void*, void*, int, int, double,double,double,double,double, hipStream_t);
}

namespace {

struct StreamScratch {
    at::Tensor col_buf;
    at::Tensor mat_buf;
    at::Tensor part_buf;
};

struct WsKey {
    int dev;
    uintptr_t stream;
    bool operator==(const WsKey& o) const noexcept { return dev == o.dev && stream == o.stream; }
};

struct WsKeyHash {
    size_t operator()(const WsKey& k) const noexcept {
        return std::hash<uint64_t>{}((static_cast<uint64_t>(static_cast<uint32_t>(k.dev)) << 32) ^ k.stream);
    }
};

// Intentionally heap-allocated without static destructor to avoid HIP context teardown crashes at process exit.
static std::mutex* g_ws_mu = new std::mutex();
static std::unordered_map<WsKey, StreamScratch, WsKeyHash>* g_ws_map =
    new std::unordered_map<WsKey, StreamScratch, WsKeyHash>();

inline StreamScratch& get_scratch(const at::Device& dev, hipStream_t st) {
    WsKey key{static_cast<int>(dev.index()), reinterpret_cast<uintptr_t>(st)};
    std::lock_guard<std::mutex> lk(*g_ws_mu);
    return (*g_ws_map)[key];
}

inline at::Tensor get_fp16_buf(at::Tensor& buf, int64_t numel, const at::Device& dev, int64_t min_elems) {
    if (!buf.defined() || buf.device() != dev || buf.numel() < numel) {
        int64_t alloc = std::max(numel, min_elems);
        buf = at::empty({alloc}, at::TensorOptions().device(dev).dtype(at::kHalf));
    }
    return buf.narrow(0, 0, numel);
}

inline void* get_part_ptr(StreamScratch& sc, int64_t numel, const at::Device& dev) {
    if (!sc.part_buf.defined() || sc.part_buf.device() != dev || sc.part_buf.numel() < numel) {
        int64_t alloc = std::max<int64_t>(numel, 16 * 1024 * 1024);
        sc.part_buf = at::empty({alloc}, at::TensorOptions().device(dev).dtype(at::kFloat));
    }
    return sc.part_buf.data_ptr();
}

inline void check_fp16_cuda(const at::Tensor& t, int64_t ndim, const char* name, const at::Device& dev) {
    TORCH_CHECK(t.is_cuda() && t.device() == dev, name, " must be on device ", dev);
    TORCH_CHECK(t.scalar_type() == at::kHalf, name, " must be float16");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.dim() == ndim, name, " must have ndim=", ndim);
}

inline void check_bias_opt(const std::optional<at::Tensor>& bias, int64_t CO, const at::Device& dev) {
    if (bias.has_value() && bias->defined()) {
        check_fp16_cuda(*bias, 1, "bias", dev);
        TORCH_CHECK(bias->size(0) == CO, "bias length must match CO");
    }
}

// Flags are process-static so no getenv work occurs in the training hot path.
inline bool v7_flag(const char* name) {
    const char* value = std::getenv(name);
    return value && value[0] == '1' && value[1] == '\0';
}
inline bool v7_use_implicit(int64_t B, int64_t CI, int64_t CO, int64_t TI,
                            int64_t TO, int64_t K, int64_t S, int64_t D, int64_t P) {
    static const bool enabled = v7_flag("APPLIO_HIP_IMPLICIT");
    return enabled && B == 8 && CI == CO && S == 1 && TI == TO &&
        (D == 1 || D == 3 || D == 5) && 2 * P == D * (K - 1) &&
        ((((CI == 32 && TI == 12800) || (CI == 64 && TI == 6400)) &&
              (K == 3 || K == 7 || K == 11)) ||
         (CI == 128 && TI == 3200 && K == 3));
}
inline bool v7_use_multir(int64_t B, int64_t CI, int64_t CO, int64_t TI,
                         int64_t TO, int64_t K, int64_t S, int64_t D, int64_t P) {
    static const bool enabled = v7_flag("APPLIO_HIP_DW_MULTIR");
    return enabled && B == 8 && CI == 32 && CO == 32 && TI == 12800 &&
        TO == TI && S == 1 && (K == 7 || K == 11) &&
        (D == 1 || D == 3 || D == 5) && 2 * P == D * (K - 1);
}

inline bool v7_use_winograd(int64_t B, int64_t CI, int64_t CO, int64_t H,
                            int64_t Q, int64_t R, int64_t S, int64_t P) {
    static const bool enabled = v7_flag("APPLIO_HIP_WINOGRAD");
    if (!enabled || B != 8 || CI != 1024 || CO != 1024 || R != 5 || S != 1 || P != 2)
        return false;
    // Only the measured RVC40k/B8 final MPD shapes are eligible.
    switch (Q) {
        case 2: return H == 80;
        case 3: return H == 53;
        case 5: return H == 32;
        case 7: return H == 23;
        case 11: return H == 15;
        case 17: return H == 10;
        case 23: return H == 7;
        case 37: return H == 5;
        default: return false;
    }
}

} // namespace

at::Tensor v7_c2d_fwd_winograd(
    const at::Tensor&, const at::Tensor&, const std::optional<at::Tensor>&,
    int64_t, int64_t, int64_t);
std::tuple<at::Tensor, at::Tensor, at::Tensor> v7_c2d_bwd_winograd(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    int64_t, int64_t, bool, bool, bool, int64_t);

void release_scratch() {
    std::lock_guard<std::mutex> lk(*g_ws_mu);
    g_ws_map->clear();
}

// mode: 1 = bgemm, 2 = hip
at::Tensor c1d_fwd(
    const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias,
    int64_t S, int64_t D, int64_t P, int64_t mode
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA/HIP");
    const auto dev = x.device();
    c10::DeviceGuard guard(dev);
    check_fp16_cuda(x, 3, "x", dev);
    check_fp16_cuda(w, 3, "w", dev);
    const int64_t B = x.size(0), CI = x.size(1), TI = x.size(2);
    const int64_t CO = w.size(0), K = w.size(2);
    TORCH_CHECK(w.size(1) == CI, "w.size(1) != CI");
    check_bias_opt(bias, CO, dev);

    const int64_t TO = (TI + 2 * P - D * (K - 1) - 1) / S + 1;
    auto y = at::empty({B, CO, TO}, x.options());
    const void* b_ptr = (bias.has_value() && bias->defined()) ? bias->data_ptr() : nullptr;
    const int has_b = b_ptr ? 1 : 0;
    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();

    if (mode == 1) {
        auto& sc = get_scratch(dev, st);
        const int64_t Kt = CI * K, Nt = B * TO;
        auto col = get_fp16_buf(sc.col_buf, Kt * Nt, dev, 48 * 1024 * 1024).view({Kt, Nt});
        auto mat = get_fp16_buf(sc.mat_buf, CO * Nt, dev, 16 * 1024 * 1024).view({CO, Nt});
        int rc = rdna2_batched_im2col_launch(x.data_ptr(), col.data_ptr(), B, CI, TI, 1, K, S, D, P, TO, st);
        TORCH_CHECK(rc == 0, "im2col c1d failed rc=", rc);
        at::mm_out(mat, w.view({CO, Kt}), col);
        rc = rdna2_transpose_cbn_to_bcn_launch(mat.data_ptr(), b_ptr, y.data_ptr(), B, CO, TO, has_b, st);
        TORCH_CHECK(rc == 0, "transpose_cbn c1d failed rc=", rc);
    } else {
        int rc;
        if (mode == 2 && v7_use_implicit(B, CI, CO, TI, TO, K, S, D, P)) {
            auto& sc = get_scratch(dev, st);
            auto packed = get_fp16_buf(sc.col_buf, CO * CI * K, dev, 1);
            rc = v7_c1d_implicit_launch(x.data_ptr(), w.data_ptr(), b_ptr, y.data_ptr(),
                    packed.data_ptr(), B, CI, CO, TI, K, D, P, 0, CI == 128 ? 1 : 3, st);
        } else {
            rc = rdna2_conv1d_fwd_launch(x.data_ptr(), w.data_ptr(), b_ptr, y.data_ptr(),
                                         B, CI, CO, TI, TO, K, S, D, P, 1, has_b, st);
        }
        TORCH_CHECK(rc == 0, "hip c1d fwd failed rc=", rc);
    }
    return y;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> c1d_bwd(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& dy,
    int64_t S, int64_t D, int64_t P,
    int64_t dx_mode, int64_t dw_mode, bool need_b, int64_t split_t
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA/HIP");
    const auto dev = x.device();
    c10::DeviceGuard guard(dev);
    check_fp16_cuda(x, 3, "x", dev);
    check_fp16_cuda(w, 3, "w", dev);
    check_fp16_cuda(dy, 3, "dy", dev);
    const int64_t B = x.size(0), CI = x.size(1), TI = x.size(2);
    const int64_t CO = w.size(0), K = w.size(2);
    const int64_t TO = dy.size(2);
    TORCH_CHECK(w.size(1) == CI && dy.size(0) == B && dy.size(1) == CO, "c1d_bwd shape mismatch");

    const int64_t Kt = CI * K, Nt = B * TO;
    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();
    auto& sc = get_scratch(dev, st);

    at::Tensor dx, dw, db;
    at::Tensor dymat;
    if (dx_mode == 1 || dw_mode == 1) {
        dymat = get_fp16_buf(sc.mat_buf, CO * Nt, dev, 16 * 1024 * 1024).view({CO, Nt});
        int rc = rdna2_transpose_bcn_to_cbn_launch(dy.data_ptr(), dymat.data_ptr(), B, CO, TO, st);
        TORCH_CHECK(rc == 0, "transpose_bcn c1d failed rc=", rc);
    }
    if (dx_mode == 1) {
        auto dcol = get_fp16_buf(sc.col_buf, Kt * Nt, dev, 48 * 1024 * 1024).view({Kt, Nt});
        at::mm_out(dcol, w.view({CO, Kt}).t(), dymat);
        dx = at::empty({B, CI, TI}, x.options());
        int rc = rdna2_batched_col2im_launch(dcol.data_ptr(), dx.data_ptr(), B, CI, TI, 1, K, S, D, P, TO, st);
        TORCH_CHECK(rc == 0, "col2im c1d failed rc=", rc);
    } else if (dx_mode == 2) {
        dx = at::empty({B, CI, TI}, x.options());
        int rc;
        if (v7_use_implicit(B, CI, CO, TI, TO, K, S, D, P)) {
            auto packed = get_fp16_buf(sc.col_buf, CO * CI * K, dev, 1);
            rc = v7_c1d_implicit_launch(dy.data_ptr(), w.data_ptr(), nullptr, dx.data_ptr(),
                    packed.data_ptr(), B, CI, CO, TI, K, D, P, 1, CI == 128 ? 1 : 3, st);
        } else {
            rc = rdna2_conv1d_dx_launch(dy.data_ptr(), w.data_ptr(), dx.data_ptr(),
                                        B, CI, CO, TI, TO, K, S, D, P, 1, st);
        }
        TORCH_CHECK(rc == 0, "hip c1d dx failed rc=", rc);
    }
    if (dw_mode == 1) {
        auto col = get_fp16_buf(sc.col_buf, Kt * Nt, dev, 48 * 1024 * 1024).view({Kt, Nt});
        int rc = rdna2_batched_im2col_launch(x.data_ptr(), col.data_ptr(), B, CI, TI, 1, K, S, D, P, TO, st);
        TORCH_CHECK(rc == 0, "im2col c1d dw failed rc=", rc);
        dw = at::empty({CO, CI, K}, w.options());
        auto dw_v = dw.view({CO, Kt});
        at::mm_out(dw_v, dymat, col.t());
    } else if (dw_mode == 2) {
        dw = at::empty({CO, CI, K}, w.options());
        // The multi-r winner uses split=8; scratch and launch use the same value.
        // Existing paths still delegate DIRECT_FP16 selection to their launcher.
        const bool multir = v7_use_multir(B, CI, CO, TI, TO, K, S, D, P);
        const int64_t effective_split = multir ? 8 : split_t;
        void* p_ptr = get_part_ptr(sc, B * effective_split * CO * CI * K, dev);
        int rc = multir
            ? rdna2_conv1d_dw_multir_launch(x.data_ptr(), dy.data_ptr(), p_ptr, dw.data_ptr(),
                    B, CI, CO, TI, TO, K, S, D, P, 1, effective_split, 2, st)
            : rdna2_conv1d_dw_launch(x.data_ptr(), dy.data_ptr(), p_ptr, dw.data_ptr(),
                    B, CI, CO, TI, TO, K, S, D, P, 1, effective_split, st);
        TORCH_CHECK(rc == 0, "hip c1d dw failed rc=", rc);
    }
    if (need_b) {
        db = at::empty({CO}, dy.options());
        int rc = dymat.defined()
            ? rdna2_bias_grad_cn_launch(dymat.data_ptr(), db.data_ptr(), CO, Nt, st)
            : rdna2_bias_grad_bcl_launch(dy.data_ptr(), db.data_ptr(), B, CO, TO, st);
        TORCH_CHECK(rc == 0, "bias_grad c1d failed rc=", rc);
    }
    return {dx, dw, db};
}

at::Tensor c2d_fwd(
    const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias,
    int64_t S, int64_t P, int64_t mode
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA/HIP");
    const auto dev = x.device();
    c10::DeviceGuard guard(dev);
    check_fp16_cuda(x, 4, "x", dev);
    check_fp16_cuda(w, 4, "w", dev);
    const int64_t B = x.size(0), CI = x.size(1), H = x.size(2), Q = x.size(3);
    const int64_t CO = w.size(0), R = w.size(2);
    TORCH_CHECK(w.size(1) == CI && w.size(3) == 1, "c2d_fwd w shape mismatch");
    check_bias_opt(bias, CO, dev);

    const int64_t HO = (H + 2 * P - R) / S + 1;
    if (mode == 1 && v7_use_winograd(B, CI, CO, H, Q, R, S, P))
        return v7_c2d_fwd_winograd(x, w, bias, S, P, 4);
    auto y = at::empty({B, CO, HO, Q}, x.options());
    const void* b_ptr = (bias.has_value() && bias->defined()) ? bias->data_ptr() : nullptr;
    const int has_b = b_ptr ? 1 : 0;
    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();

    if (mode == 1) {
        auto& sc = get_scratch(dev, st);
        const int64_t Kt = CI * R, HOQ = HO * Q, Nt = B * HOQ;
        auto col = get_fp16_buf(sc.col_buf, Kt * Nt, dev, 48 * 1024 * 1024).view({Kt, Nt});
        auto mat = get_fp16_buf(sc.mat_buf, CO * Nt, dev, 16 * 1024 * 1024).view({CO, Nt});
        int rc = rdna2_batched_im2col_launch(x.data_ptr(), col.data_ptr(), B, CI, H, Q, R, S, 1, P, HO, st);
        TORCH_CHECK(rc == 0, "im2col c2d failed rc=", rc);
        at::mm_out(mat, w.view({CO, Kt}), col);
        rc = rdna2_transpose_cbn_to_bcn_launch(mat.data_ptr(), b_ptr, y.data_ptr(), B, CO, HOQ, has_b, st);
        TORCH_CHECK(rc == 0, "transpose_cbn c2d failed rc=", rc);
    } else {
        int rc = rdna2_conv2d_kx1_fwd_launch(x.data_ptr(), w.data_ptr(), b_ptr, y.data_ptr(),
                                             B, CI, CO, H, Q, R, S, 1, P, HO, has_b, st);
        TORCH_CHECK(rc == 0, "hip c2d fwd failed rc=", rc);
    }
    return y;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> c2d_bwd(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& dy,
    int64_t S, int64_t P,
    int64_t dx_mode, int64_t dw_mode, bool need_b, int64_t split_n
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA/HIP");
    const auto dev = x.device();
    c10::DeviceGuard guard(dev);
    check_fp16_cuda(x, 4, "x", dev);
    check_fp16_cuda(w, 4, "w", dev);
    check_fp16_cuda(dy, 4, "dy", dev);
    const int64_t B = x.size(0), CI = x.size(1), H = x.size(2), Q = x.size(3);
    const int64_t CO = w.size(0), R = w.size(2);
    const int64_t HO = dy.size(2);
    TORCH_CHECK(w.size(1) == CI && w.size(3) == 1 && dy.size(0) == B && dy.size(1) == CO && dy.size(3) == Q, "c2d_bwd shape mismatch");

    const int64_t HOQ = HO * Q, Kt = CI * R, Nt = B * HOQ;
    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();
    auto& sc = get_scratch(dev, st);

    at::Tensor dx, dw, db;
    const bool wino = HO == H && v7_use_winograd(B, CI, CO, H, Q, R, S, P);
    // F(4,5) winners measured with the selected gfx1030 Winograd tuning table.
    // Native/HIP modes remain untouched; the flag is an explicit opt-in.
    const bool wino_x = wino && dx_mode == 1;
    const bool wino_w = wino && dw_mode == 1;
    if (wino_x || wino_w) {
        auto grads = v7_c2d_bwd_winograd(x, w, dy, S, P, wino_x, wino_w, false, 4);
        if (wino_x) { dx = std::get<0>(grads); dx_mode = 0; }
        if (wino_w) { dw = std::get<1>(grads); dw_mode = 0; }
    }
    at::Tensor dymat;
    // Keep the original CN summation tree for bias even when both GEMMs moved.
    if (dx_mode == 1 || dw_mode == 1 || ((wino_x || wino_w) && need_b)) {
        dymat = get_fp16_buf(sc.mat_buf, CO * Nt, dev, 16 * 1024 * 1024).view({CO, Nt});
        int rc = rdna2_transpose_bcn_to_cbn_launch(dy.data_ptr(), dymat.data_ptr(), B, CO, HOQ, st);
        TORCH_CHECK(rc == 0, "transpose_bcn c2d failed rc=", rc);
    }
    if (dx_mode == 1) {
        auto dcol = get_fp16_buf(sc.col_buf, Kt * Nt, dev, 48 * 1024 * 1024).view({Kt, Nt});
        at::mm_out(dcol, w.view({CO, Kt}).t(), dymat);
        dx = at::empty({B, CI, H, Q}, x.options());
        int rc = rdna2_batched_col2im_launch(dcol.data_ptr(), dx.data_ptr(), B, CI, H, Q, R, S, 1, P, HO, st);
        TORCH_CHECK(rc == 0, "col2im c2d failed rc=", rc);
    } else if (dx_mode == 2) {
        dx = at::empty({B, CI, H, Q}, x.options());
        int rc = rdna2_conv2d_kx1_dx_launch(dy.data_ptr(), w.data_ptr(), dx.data_ptr(),
                                            B, CI, CO, H, Q, R, S, P, HO, st);
        TORCH_CHECK(rc == 0, "hip c2d dx failed rc=", rc);
    }
    if (dw_mode == 1) {
        auto col = get_fp16_buf(sc.col_buf, Kt * Nt, dev, 48 * 1024 * 1024).view({Kt, Nt});
        int rc = rdna2_batched_im2col_launch(x.data_ptr(), col.data_ptr(), B, CI, H, Q, R, S, 1, P, HO, st);
        TORCH_CHECK(rc == 0, "im2col c2d dw failed rc=", rc);
        dw = at::empty({CO, CI, R, 1}, w.options());
        auto dw_v = dw.view({CO, Kt});
        at::mm_out(dw_v, dymat, col.t());
    } else if (dw_mode == 2) {
        dw = at::empty({CO, CI, R, 1}, w.options());
        void* p_ptr = get_part_ptr(sc, split_n * CO * CI * R, dev);
        int rc = rdna2_conv2d_kx1_dw_launch(x.data_ptr(), dy.data_ptr(), p_ptr, dw.data_ptr(),
                                            B, CI, CO, H, Q, R, S, P, HO, split_n, st);
        TORCH_CHECK(rc == 0, "hip c2d dw failed rc=", rc);
    }
    if (need_b) {
        db = at::empty({CO}, dy.options());
        int rc = dymat.defined()
            ? rdna2_bias_grad_cn_launch(dymat.data_ptr(), db.data_ptr(), CO, Nt, st)
            : rdna2_bias_grad_bcl_launch(dy.data_ptr(), db.data_ptr(), B, CO, HOQ, st);
        TORCH_CHECK(rc == 0, "bias_grad c2d failed rc=", rc);
    }
    return {dx, dw, db};
}

at::Tensor gconv1d_fwd(
    const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias,
    int64_t S, int64_t P, int64_t G
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA/HIP");
    const auto dev = x.device();
    c10::DeviceGuard guard(dev);
    check_fp16_cuda(x, 3, "x", dev);
    check_fp16_cuda(w, 3, "w", dev);
    const int64_t B = x.size(0), CI = x.size(1), TI = x.size(2);
    const int64_t CO = w.size(0), K = w.size(2);
    TORCH_CHECK(G > 0 && CI % G == 0 && w.size(1) == CI / G, "gconv1d_fwd shape mismatch");
    check_bias_opt(bias, CO, dev);

    const int64_t TO = (TI + 2 * P - K) / S + 1;
    auto y = at::empty({B, CO, TO}, x.options());
    const void* b_ptr = (bias.has_value() && bias->defined()) ? bias->data_ptr() : nullptr;
    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();
    int rc = rdna2_gconv1d_ci4_fwd_launch(x.data_ptr(), w.data_ptr(), b_ptr, y.data_ptr(),
                                          B, CI, CO, TI, TO, K, S, P, G, b_ptr ? 1 : 0, st);
    TORCH_CHECK(rc == 0, "gconv1d fwd failed rc=", rc);
    return y;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> gconv1d_bwd(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& dy,
    int64_t S, int64_t P, int64_t G,
    bool do_dx, bool do_dw, bool need_b, int64_t split_t
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA/HIP");
    const auto dev = x.device();
    c10::DeviceGuard guard(dev);
    check_fp16_cuda(x, 3, "x", dev);
    check_fp16_cuda(w, 3, "w", dev);
    check_fp16_cuda(dy, 3, "dy", dev);
    const int64_t B = x.size(0), CI = x.size(1), TI = x.size(2);
    const int64_t CO = w.size(0), ci_g = w.size(1), K = w.size(2);
    const int64_t TO = dy.size(2);
    TORCH_CHECK(G > 0 && CI % G == 0 && ci_g == CI / G && dy.size(0) == B && dy.size(1) == CO, "gconv1d_bwd mismatch");

    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();
    auto& sc = get_scratch(dev, st);
    at::Tensor dx, dw, db;
    if (do_dx) {
        dx = at::empty({B, CI, TI}, x.options());
        int rc = rdna2_gconv1d_ci4_dx_launch(dy.data_ptr(), w.data_ptr(), dx.data_ptr(),
                                             B, CI, CO, TI, TO, K, S, P, G, st);
        TORCH_CHECK(rc == 0, "gconv1d dx failed rc=", rc);
    }
    if (do_dw) {
        dw = at::empty({CO, ci_g, K}, w.options());
        void* p_ptr = get_part_ptr(sc, B * split_t * CO * ci_g * K, dev);
        int rc = rdna2_gconv1d_ci4_dw_launch(x.data_ptr(), dy.data_ptr(), p_ptr, dw.data_ptr(),
                                             B, CI, CO, TI, TO, K, S, P, G, split_t, st);
        TORCH_CHECK(rc == 0, "gconv1d dw failed rc=", rc);
    }
    if (need_b) {
        db = at::empty({CO}, dy.options());
        int rc = rdna2_bias_grad_bcl_launch(dy.data_ptr(), db.data_ptr(), B, CO, TO, st);
        TORCH_CHECK(rc == 0, "gconv1d db failed rc=", rc);
    }
    return {dx, dw, db};
}

// Fast K=1, S=1, P=0, G=1 Conv1d via direct batched matmul (0 im2col, 0 transpose!)
at::Tensor c1d_k1_fwd(const at::Tensor& x, const at::Tensor& w, const std::optional<at::Tensor>& bias) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA/HIP");
    const auto dev = x.device();
    c10::DeviceGuard guard(dev);
    check_fp16_cuda(x, 3, "x", dev);
    check_fp16_cuda(w, 3, "w", dev);
    const int64_t CO = w.size(0), CI = w.size(1);
    TORCH_CHECK(w.size(2) == 1 && x.size(1) == CI, "c1d_k1_fwd shape mismatch");
    check_bias_opt(bias, CO, dev);

    auto y = at::matmul(w.view({CO, CI}), x);
    if (bias.has_value() && bias->defined()) {
        y.add_(bias->view({1, CO, 1}));
    }
    return y;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> c1d_k1_bwd(
    const at::Tensor& x, const at::Tensor& w, const at::Tensor& dy,
    bool need_x, bool need_w, bool need_b
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA/HIP");
    const auto dev = x.device();
    c10::DeviceGuard guard(dev);
    check_fp16_cuda(x, 3, "x", dev);
    check_fp16_cuda(w, 3, "w", dev);
    check_fp16_cuda(dy, 3, "dy", dev);
    const int64_t B = x.size(0), CI = x.size(1), T = x.size(2);
    const int64_t CO = w.size(0);
    TORCH_CHECK(w.size(1) == CI && w.size(2) == 1 && dy.size(0) == B && dy.size(1) == CO && dy.size(2) == T, "c1d_k1_bwd mismatch");

    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();
    at::Tensor dx, dw, db;
    if (need_x) {
        dx = at::matmul(w.view({CO, CI}).t(), dy);
    }
    if (need_w) {
        // Single full-batch GEMM [CO, B*T] @ [B*T, CI] avoids per-batch FP16 intermediate rounding/overflow!
        auto& sc = get_scratch(dev, st);
        const int64_t Nt = B * T;
        auto dymat = get_fp16_buf(sc.mat_buf, CO * Nt, dev, 16 * 1024 * 1024).view({CO, Nt});
        auto xmat  = get_fp16_buf(sc.col_buf, CI * Nt, dev, 48 * 1024 * 1024).view({CI, Nt});
        int rc1 = rdna2_transpose_bcn_to_cbn_launch(dy.data_ptr(), dymat.data_ptr(), B, CO, T, st);
        int rc2 = rdna2_transpose_bcn_to_cbn_launch(x.data_ptr(), xmat.data_ptr(), B, CI, T, st);
        TORCH_CHECK(rc1 == 0 && rc2 == 0, "c1d_k1_bwd transpose failed rc=", rc1, ",", rc2);
        dw = at::empty({CO, CI, 1}, w.options());
        auto dw_v = dw.view({CO, CI});
        at::mm_out(dw_v, dymat, xmat.t());
        if (need_b) {
            db = at::empty({CO}, dy.options());
            int rc3 = rdna2_bias_grad_cn_launch(dymat.data_ptr(), db.data_ptr(), CO, Nt, st);
            TORCH_CHECK(rc3 == 0, "k1 db_cn failed rc=", rc3);
            need_b = false;
        }
    }
    if (need_b) {
        db = at::empty({CO}, dy.options());
        int rc = rdna2_bias_grad_bcl_launch(dy.data_ptr(), db.data_ptr(), B, CO, T, st);
        TORCH_CHECK(rc == 0, "k1 db failed rc=", rc);
    }
    return {dx, dw, db};
}

void adamw_chunked_step(
    const at::Tensor& t_p, const at::Tensor& t_g, const at::Tensor& t_m, const at::Tensor& t_v,
    const at::Tensor& t_sz, const at::Tensor& t_ctidx, const at::Tensor& t_cbase,
    const std::optional<at::Tensor>& found_inf, const at::Tensor& step_dev, const at::Tensor& bc_buf,
    int64_t n_tensors, int64_t n_chunks,
    double lr, double b1, double b2, double eps, double wd, bool use_fp64
) {
    TORCH_CHECK(t_p.is_cuda(), "t_p must be CUDA/HIP");
    const auto dev = t_p.device();
    c10::DeviceGuard guard(dev);
    TORCH_CHECK(t_g.device() == dev && t_m.device() == dev && t_v.device() == dev &&
                step_dev.device() == dev && bc_buf.device() == dev, "adamw device mismatch");
    TORCH_CHECK(step_dev.numel() >= n_tensors && bc_buf.numel() >= n_tensors * 2, "adamw step/bc buffer too small");
    const void* fi_ptr = (found_inf.has_value() && found_inf->defined()) ? found_inf->data_ptr() : nullptr;
    hipStream_t st = c10::hip::getCurrentHIPStream(dev.index()).stream();
    int rc = use_fp64
        ? rdna2_exact_adamw_chunked_launch(t_p.data_ptr(), t_g.data_ptr(), t_m.data_ptr(), t_v.data_ptr(),
            t_sz.data_ptr(), t_ctidx.data_ptr(), t_cbase.data_ptr(), fi_ptr, step_dev.data_ptr(), bc_buf.data_ptr(),
            static_cast<int>(n_tensors), static_cast<int>(n_chunks), lr, b1, b2, eps, wd, st)
        : rdna2_fast_adamw_chunked_launch(t_p.data_ptr(), t_g.data_ptr(), t_m.data_ptr(), t_v.data_ptr(),
            t_sz.data_ptr(), t_ctidx.data_ptr(), t_cbase.data_ptr(), fi_ptr, step_dev.data_ptr(), bc_buf.data_ptr(),
            static_cast<int>(n_tensors), static_cast<int>(n_chunks), lr, b1, b2, eps, wd, st);
    TORCH_CHECK(rc == 0, "adamw_chunked_step failed rc=", rc);
}

#include "applio_cast_fusion_cpp.h"
#include "v7_gemm_layout_cpp.h"
#include "v7_gemm_padded_cpp.h"
#include "v7_gemm_split_cpp.h"
#include "v7_winograd_cpp.h"
#include "applio_autograd_cpp.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    register_applio_cast_fusion(m);
    register_v7_gemm_layout(m);
    register_v7_gemm_padded(m);
    register_v7_gemm_split(m);
    register_v7_winograd(m);
    register_applio_autograd(m);
    m.def("c1d_fwd", &c1d_fwd);
    m.def("c1d_bwd", &c1d_bwd);
    m.def("c2d_fwd", &c2d_fwd);
    m.def("c2d_bwd", &c2d_bwd);
    m.def("gconv1d_fwd", &gconv1d_fwd);
    m.def("gconv1d_bwd", &gconv1d_bwd);
    m.def("c1d_k1_fwd", &c1d_k1_fwd);
    m.def("c1d_k1_bwd", &c1d_k1_bwd);
    m.def("adamw_chunked_step", &adamw_chunked_step);
    m.def("release_scratch", &release_scratch);
}
