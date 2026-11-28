"""Optional exact cast batching and FP32 weight-norm with a detached FP16 shadow.

The FP32 normalized weight stays the autograd accumulation point. Each convolution
has a fresh cast node even if its FP16 data is shared. Real/fake D gradients therefore
round independently to FP16 and convert independently back to FP32 before summing.
"""
from __future__ import annotations
import functools
import os
import torch

_CPP = None
_SHADOW_ATTR = "_applio_v7_half_shadow"
_WN_ALL = os.environ.get("APPLIO_HIP_WN_ALL", "0") == "1"
_CAST_FUSED_ENV = os.environ.get("APPLIO_HIP_CAST_FUSED", "0") == "1"


def _cpp():
    global _CPP
    if _CPP is None:
        import applio_hip_cpp
        _CPP = applio_hip_cpp
    return _CPP


def _shadow(t):
    saved = getattr(t, _SHADOW_ATTR, None)
    if saved is None:
        return None
    value, version = saved
    if (t._version != version or t.dtype != torch.float32 or
            value.dtype != torch.float16 or value.device != t.device or
            value.shape != t.shape or not value.is_contiguous()):
        return None
    return value


class _ShadowCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, half_data):
        ctx.set_materialize_grads(False)
        return half_data

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        return (grad.float() if grad is not None else None), None


def cast_shadow_or_fp16(t):
    half = _shadow(t)
    return _ShadowCast.apply(t, half) if half is not None else t.to(torch.float16)


class _CastConvInputs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, shadow_w):
        ctx.set_materialize_grads(False)
        inputs = (x, w, bias)
        ctx.dtypes = tuple(t.dtype if t is not None else None for t in inputs)
        outputs = list(_cpp().v7_cast3(x, None if shadow_w is not None else w, bias, True))
        if shadow_w is not None:
            outputs[1] = shadow_w
        fixed = [o for t, o in zip(inputs, outputs) if o is not None and not t.requires_grad]
        if fixed:
            ctx.mark_non_differentiable(*fixed)
        return tuple(outputs)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dx, dw, db):
        grads = (dx, dw, db)
        casts = tuple(g.contiguous() if g is not None and dtype == torch.float32 else None
                      for g, dtype in zip(grads, ctx.dtypes))
        if any(t is not None for t in casts):
            expanded = _cpp().v7_cast3(*casts, False)
            grads = tuple(c if dtype == torch.float32 else g
                          for g, c, dtype in zip(grads, expanded, ctx.dtypes))
        return *grads, None


def cast_conv_inputs(x, w, bias):
    inputs = (x, w, bias)
    if any(t is not None and (not t.is_cuda or t.dtype not in (torch.float16, torch.float32))
           for t in inputs):
        return tuple(t.to(torch.float16).contiguous() if t is not None else None for t in inputs)
    # A contiguous view can have an unaligned pointer; the HIP cast kernel has
    # a scalar fallback and does not assume allocator alignment.
    shadow_w = _shadow(w)
    tensors = tuple(t if t is None or t.is_contiguous() else t.contiguous() for t in inputs)
    if all(t is None or t.dtype == torch.float16 for t in tensors):
        return tensors
    return _CastConvInputs.apply(*tensors, shadow_w)


def cast_conv_inputs_raw(x, w, bias):
    """Cast within an existing Conv autograd forward; creates no extra node."""
    inputs = (x, w, bias)
    shadow_w = _shadow(w)
    tensors = tuple(t if t is None or t.is_contiguous() else t.contiguous() for t in inputs)
    if all(t is None or t.dtype == torch.float16 for t in tensors):
        return tensors
    xh, wh, bh = _cpp().v7_cast3(tensors[0], None if shadow_w is not None else tensors[1],
                               tensors[2], True)
    return xh, (shadow_w if shadow_w is not None else wh), bh


def restore_conv_grad_dtypes(dtypes, dx, dw, db):
    """Convert each invocation's Half gradients before FP32 graph accumulation."""
    grads = (dx, dw, db)
    casts = tuple(g.contiguous() if g is not None and dtype == torch.float32 else None
                  for g, dtype in zip(grads, dtypes))
    if not any(t is not None for t in casts):
        return grads
    converted = _cpp().v7_cast3(*casts, False)
    return tuple(c if dtype == torch.float32 else g
                 for g, c, dtype in zip(grads, converted, dtypes))


class _WeightNormShadow(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, g):
        ctx.set_materialize_grads(False)
        if _WN_ALL:
            w, wh, norms = _cpp().v8_weight_norm_shadow(v, g)
        else:
            w, wh, norms = _cpp().v7_weight_norm_shadow(v, g)
        ctx.save_for_backward(v, g, norms)
        ctx.mark_non_differentiable(wh)
        return w, wh

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_w, unused_half_grad):
        if grad_w is None:
            return None, None
        v, g, norms = ctx.saved_tensors
        if _WN_ALL:
            need_v, need_g = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
            if not need_v and not need_g:
                return None, None
            gv, gg = _cpp().v8_weight_norm_bwd(grad_w.contiguous(), v, g, norms, need_v, need_g)
            return (gv if need_v else None), (gg if need_g else None)
        return torch.ops.aten._weight_norm_interface_backward.default(
            grad_w.contiguous(), v, g, norms, 0)


def _is_gstep_frozen_mpd_direct_shape(v) -> bool:
    if v.requires_grad:
        return False
    import applio_hip_hook as _hook
    if _hook._FP16_W_CACHE is None:
        return False
    if v.ndim == 4 and v.size(2) == 5 and v.size(3) == 1 and v.numel() >= 327680:
        return (v.size(0), v.size(1)) in ((512, 128), (1024, 512), (1024, 1024))
    if v.ndim == 3 and v.size(0) == 1024 and v.size(1) == 1024 and v.size(2) == 5:
        return True
    return False


def weight_norm_shadow(v, g):
    cpp = _cpp()
    if hasattr(cpp, "v8_weight_norm_autograd"):
        # Inside frozen G-step MPD (`_FP16_W_CACHE is not None`), return initialized Half `wh`
        # directly without allocating an unwritten FP32 buffer (safe on both Direct HIP & native AMP fallback).
        allow_only_half = bool(_WN_ALL and _CAST_FUSED_ENV and not g.requires_grad and _is_gstep_frozen_mpd_direct_shape(v))
        w, wh = cpp.v8_weight_norm_autograd(v, g, _WN_ALL, allow_only_half)
    else:
        w, wh = _WeightNormShadow.apply(v, g)
    if w.dtype == torch.float32:
        setattr(w, _SHADOW_ATTR, (wh, w._version))
    return w


def install_weight_norm_shadow():
    from torch.nn.utils.parametrizations import _WeightNorm
    if getattr(_WeightNorm, "_applio_v7_installed", False):
        return
    native = _WeightNorm.forward
    v10_eval_native = os.environ.get("APPLIO_HIP_V10", "0") == "1"

    @functools.wraps(native)
    def forward(self, weight_g, weight_v):
        # The trained-voice pipeline is sensitive to normalized-weight rounding.
        # Retain native eval math for v10; its versioned cache supplies Half reuse.
        # Training/grad-enabled and legacy presets keep their existing kernel.
        if v10_eval_native and not self.training and not torch.is_grad_enabled():
            return native(self, weight_g, weight_v)
        v, g = weight_v, weight_g
        if _WN_ALL:
            if (self.dim == 0 and v.is_cuda and v.dtype == g.dtype == torch.float32 and
                    v.ndim >= 2 and v.size(0) >= 1 and v.numel() >= 4 and
                    g.ndim == v.ndim and g.size(0) == v.size(0) and g.numel() == v.size(0) and
                    v.is_contiguous() and g.is_contiguous() and
                    not torch.is_inference_mode_enabled() and
                    torch.is_autocast_enabled("cuda") and
                    torch.get_autocast_dtype("cuda") == torch.float16):
                return weight_norm_shadow(v, g)
        elif (self.dim == 0 and v.is_cuda and v.dtype == g.dtype == torch.float32 and
                v.ndim >= 2 and v.size(0) >= 16 and v.numel() >= 1024 * 1024 and
                v.numel() // v.size(0) >= 128 and
                v.numel() // v.size(0) % 4 == 0 and
                v.is_contiguous() and g.is_contiguous() and v.data_ptr() % 16 == 0 and
                not torch.is_inference_mode_enabled() and
                torch.is_autocast_enabled("cuda") and
                torch.get_autocast_dtype("cuda") == torch.float16):
            return weight_norm_shadow(v, g)
        return native(self, weight_g, weight_v)

    _WeightNorm.forward = forward
    _WeightNorm._applio_v7_installed = True
