"""Isolated process-local Direct HIP acceleration hook for Applio RVC on RDNA2 (gfx1030).

Layers strictly on top of operating rdna2_v08 + rdna2_v10 (B+native) without modifying
a single byte of ~/DevSpace/applio-lab/.

Components (all opt-in via env vars, default ON when APPLIO_DIRECT_HIP=1):
  1. Win-Only Conv1d / Grouped Conv1d / Period Conv2d dispatcher:
     Chooses per-(shape, direction) winner among {Direct HIP, v0.8 Triton, v1.0 Triton, MIOpen}.
     Preserves exact AMP FP16/FP32 + weight_norm + FP32 master gradient boundaries.
  2. DirectHIPExactAdamW (APPLIO_HIP_ADAMW=1):
     Zero-sync (_step_supports_amp_scaling=True) GPU-step FP64-accumulator AdamW
     for both G and D (1 kernel launch each, 0-bit FP64->FP32 parity + 0-bit found_inf skip).
  3. D weight_norm cache + G-step wave no_grad (APPLIO_HIP_D_CACHE=1):
     Avoids duplicate weight_norm compute inside MultiPeriodDiscriminator.forward
     and skips autograd graph creation on detached/constant `wave` in G step.
  4. SourceModuleHnNSF Linear(1,1) dot fix (APPLIO_HIP_LINEAR1=1):
     Avoids 1.76ms rocBLAS single-WG [1,102400]@[102400,1] backward GEMM.
"""
from __future__ import annotations

import ctypes
import functools
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any
import weakref

from applio_gemm_tuning import (
    prepare_environment as _prepare_gemm_environment,
    install_gemm_tuning as _install_gemm_tuning,
    tuning_state as _gemm_tuning_state,
    assert_readonly_state as _assert_gemm_readonly,
)

# Environment cleanup is CPU-only; replay installation occurs in on_install.
_prepare_gemm_environment()

import torch
import torch.nn.functional as F

HIP_DIR = Path(__file__).resolve().parent
SO_PATH = HIP_DIR / "librdna2_applio_full.so"
APP_DIR = Path(os.environ.get("APPLIO_DIR", str(Path.home() / "DevSpace/applio-lab")))

_LIB = None
_CPP = None
_PART_BUF: dict[int, torch.Tensor] = {}
_COL_BUF: dict[int, torch.Tensor] = {}
_MAT_BUF: dict[int, torch.Tensor] = {}
_HITS: dict[str, int] = {}
_IS_GFX1030_CACHE: dict[int, bool] = {}
_FP16_W_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None
_IMPLICIT_ENV = os.environ.get("APPLIO_HIP_IMPLICIT", "0") == "1"
_DW_MULTIR_ENV = os.environ.get("APPLIO_HIP_DW_MULTIR", "0") == "1"
_WN_FUSED = os.environ.get("APPLIO_HIP_WN_FUSED", "0") == "1"
_WN_ALL = os.environ.get("APPLIO_HIP_WN_ALL", "0") == "1"
_CAST_FUSED = os.environ.get("APPLIO_HIP_CAST_FUSED", "0") == "1"
_CPP_AUTOGRAD = os.environ.get("APPLIO_HIP_CPP_AUTOGRAD", "0") == "1"
_ADAMW_ZIV = os.environ.get("APPLIO_HIP_ADAMW_ZIV", "0") == "1"
_GCONV_V8 = os.environ.get("APPLIO_HIP_GCONV_V8", "0") == "1"
_CONV_TRANSPOSE = os.environ.get("APPLIO_HIP_CONV_TRANSPOSE", "0") == "1"
_C32_IMPLICIT = os.environ.get("APPLIO_HIP_C32_IMPLICIT", "0") == "1"
_DW_V8 = os.environ.get("APPLIO_HIP_DW_V8", "0") == "1"
_WINOGRAD = os.environ.get("APPLIO_HIP_WINOGRAD", "0") == "1"
_WINOGRAD_Q11 = os.environ.get("APPLIO_HIP_WINOGRAD_Q11", "0") == "1"
_WINOGRAD_UREUSE = os.environ.get("APPLIO_HIP_WINOGRAD_UREUSE", "0") == "1"
_WINOGRAD_S3 = os.environ.get("APPLIO_HIP_WINOGRAD_S3", "0") == "1"
_FUSED_UNSCALE_NORM = os.environ.get("APPLIO_HIP_FUSED_UNSCALE_NORM", "0") == "1"
_LAST_FUSED_NORM_CACHE: tuple[tuple[Any, ...], tuple[int, ...], tuple[int, ...], torch.Tensor] | None = None
_CAST_FUSION = None


def _get_cast_fusion():
    global _CAST_FUSION
    if _CAST_FUSION is None:
        import applio_cast_fusion
        _CAST_FUSION = applio_cast_fusion
    return _CAST_FUSION


def _cast_single_fp16(t, shadow_ok):
    if _WN_FUSED and shadow_ok:
        return _get_cast_fusion().cast_shadow_or_fp16(t)
    return t.to(torch.float16)


def _cast_conv_inputs(x, w, bias):
    # Cached G-step weights keep the existing cache. Every trainable D-step
    # invocation has a fresh node, including independent real/fake cast edges.
    if _CAST_FUSED and _FP16_W_CACHE is None:
        return x, w, bias
    return _cast_fp16(x), _cast_fp16(w, True), _cast_fp16(bias, True)


def _cast_at_conv_entry(ctx, x, w, bias):
    if not _CAST_FUSED:
        ctx._source_dtypes = None
        return x, w, bias
    ctx._source_dtypes = tuple(t.dtype if t is not None else None for t in (x, w, bias))
    return _get_cast_fusion().cast_conv_inputs_raw(x, w, bias)


def _restore_conv_grads(ctx, dx, dw, db):
    if ctx._source_dtypes is None:
        return dx, dw, db
    return _get_cast_fusion().restore_conv_grad_dtypes(ctx._source_dtypes, dx, dw, db)



def _get_cpp():
    global _CPP
    if _CPP is not None:
        return _CPP if _CPP is not False else None
    try:
        if str(HIP_DIR) not in sys.path:
            sys.path.insert(0, str(HIP_DIR))
        import applio_hip_cpp
        _CPP = applio_hip_cpp
        return _CPP
    except Exception as exc:
        print(f"[direct_hip] C++ shim unavailable ({exc}), falling back to ctypes", flush=True)
        _CPP = False
        return None


def _cast_fp16(t: torch.Tensor | None, cache_ok: bool = False) -> torch.Tensor | None:
    if t is None:
        return None
    if t.dtype == torch.float16:
        return t if t.is_contiguous() else t.contiguous()
    cache = _FP16_W_CACHE if cache_ok else None
    if cache is not None:
        key = id(t)
        hit = cache.get(key)
        if hit is not None and hit[0] is t:
            return hit[1]
        out = _cast_single_fp16(t, cache_ok)
        if not out.is_contiguous():
            out = out.contiguous()
        cache[key] = (t, out)
        return out
    out = _cast_single_fp16(t, cache_ok)
    return out if out.is_contiguous() else out.contiguous()


def _is_gfx1030(dev_idx: int) -> bool:
    if dev_idx not in _IS_GFX1030_CACHE:
        try:
            arch = torch.cuda.get_device_properties(dev_idx).gcnArchName
            _IS_GFX1030_CACHE[dev_idx] = arch.split(":")[0] in (("gfx1030", "gfx1031", "gfx1032")
                if os.environ.get("APPLIO_HIP_V10", "0") == "1" else ("gfx1030",))
        except Exception:
            _IS_GFX1030_CACHE[dev_idx] = False
    return _IS_GFX1030_CACHE[dev_idx]


def _get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = ctypes.CDLL(str(SO_PATH))
    lib.rdna2_conv1d_fwd_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p,
    ]
    lib.rdna2_conv1d_fwd_launch.restype = ctypes.c_int
    lib.rdna2_conv1d_dx_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.rdna2_conv1d_dx_launch.restype = ctypes.c_int
    lib.rdna2_conv1d_dw_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.rdna2_conv1d_dw_launch.restype = ctypes.c_int
    lib.rdna2_conv2d_kx1_fwd_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p,
    ]
    lib.rdna2_conv2d_kx1_fwd_launch.restype = ctypes.c_int
    lib.rdna2_conv2d_kx1_dx_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.rdna2_conv2d_kx1_dx_launch.restype = ctypes.c_int
    lib.rdna2_conv2d_kx1_dw_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.rdna2_conv2d_kx1_dw_launch.restype = ctypes.c_int
    lib.rdna2_gconv1d_ci4_fwd_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.rdna2_gconv1d_ci4_fwd_launch.restype = ctypes.c_int
    lib.rdna2_gconv1d_ci4_dx_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.rdna2_gconv1d_ci4_dx_launch.restype = ctypes.c_int
    lib.rdna2_gconv1d_ci4_dw_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.rdna2_gconv1d_ci4_dw_launch.restype = ctypes.c_int
    lib.rdna2_exact_adamw_devstep_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int64,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_void_p,
    ]
    lib.rdna2_exact_adamw_devstep_launch.restype = ctypes.c_int
    lib.rdna2_exact_adamw_chunked_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_void_p,
    ]
    lib.rdna2_exact_adamw_chunked_launch.restype = ctypes.c_int
    lib.rdna2_batched_im2col_launch.argtypes = [ctypes.c_void_p]*2 + [ctypes.c_int]*9 + [ctypes.c_void_p]
    lib.rdna2_batched_im2col_launch.restype = ctypes.c_int
    lib.rdna2_batched_col2im_launch.argtypes = [ctypes.c_void_p]*2 + [ctypes.c_int]*9 + [ctypes.c_void_p]
    lib.rdna2_batched_col2im_launch.restype = ctypes.c_int
    lib.rdna2_transpose_cbn_to_bcn_launch.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*4 + [ctypes.c_void_p]
    lib.rdna2_transpose_cbn_to_bcn_launch.restype = ctypes.c_int
    lib.rdna2_transpose_bcn_to_cbn_launch.argtypes = [ctypes.c_void_p]*2 + [ctypes.c_int]*3 + [ctypes.c_void_p]
    lib.rdna2_transpose_bcn_to_cbn_launch.restype = ctypes.c_int
    _LIB = lib
    return lib


def _get_part_buf(numel: int, device: torch.device) -> torch.Tensor:
    idx = device.index or 0
    buf = _PART_BUF.get(idx)
    if buf is None or buf.numel() < numel:
        alloc = max(numel, 16 * 1024 * 1024)
        buf = torch.empty(alloc, device=device, dtype=torch.float32)
        _PART_BUF[idx] = buf
    return buf


def _get_fp16_buf(cache: dict[int, torch.Tensor], numel: int, device: torch.device, min_elems: int) -> torch.Tensor:
    idx = device.index or 0
    buf = cache.get(idx)
    if buf is None or buf.numel() < numel:
        alloc = max(numel, min_elems)
        buf = torch.empty(alloc, device=device, dtype=torch.float16)
        cache[idx] = buf
    return buf[:numel]


# ============================================================================
# 1. Zero-Sync Per-Tensor FP64-Accumulator Multi-Tensor Direct HIP AdamW
#    (2 kernel launches: prep_pertensor + chunked_f4; strict native fallback for
#     unsupported groups/options; respects zero_grad(set_to_none=True) & per-param steps!)
# ============================================================================
_ORIG_ADAMW = torch.optim.AdamW


class DirectHIPExactAdamW(_ORIG_ADAMW):
    """Per-tensor FP64-accumulator Direct HIP AdamW with GradScaler zero-sync protocol
    and strict native fallback for any unsupported option or parameter group."""

    _step_supports_amp_scaling = True

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        **kwargs,
    ):
        super().__init__(
            params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            amsgrad=amsgrad, **kwargs,
        )
        # Only use HIP kernel when standard AdamW semantics match 100%
        self._hip_eligible = (
            not amsgrad
            and not kwargs.get("maximize", False)
            and not kwargs.get("capturable", False)
            and not kwargs.get("differentiable", False)
            and kwargs.get("decoupled_weight_decay", True) is not False
        )
        self._group_caches: list[dict[str, Any] | bool | None] = [None] * len(self.param_groups)
        self._hip_steps = 0

    def _init_group_cache(self, gi: int, group: dict[str, Any]):
        ps = list(group["params"])
        if not ps:
            self._group_caches[gi] = False
            return False
        if not all(p.is_cuda and p.dtype == torch.float32 and p.is_contiguous() for p in ps):
            self._group_caches[gi] = False
            return False
        dev = ps[0].device
        if not all(p.device == dev for p in ps):
            self._group_caches[gi] = False
            return False
        if not _is_gfx1030(dev.index):
            self._group_caches[gi] = False
            return False

        ms, vs, szs, steps, c_tidx, c_base = [], [], [], [], [], []
        cur = 0
        for ti, p in enumerate(ps):
            st = self.state[p]
            if len(st) == 0:
                st["step"] = torch.tensor(0.0, dtype=torch.float32)
                st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                s_val = 0
            else:
                s_val = int(st["step"].item())
                if not st["exp_avg"].is_contiguous():
                    st["exp_avg"] = st["exp_avg"].contiguous()
                if not st["exp_avg_sq"].is_contiguous():
                    st["exp_avg_sq"] = st["exp_avg_sq"].contiguous()
            steps.append(s_val)
            ms.append(st["exp_avg"])
            vs.append(st["exp_avg_sq"])
            n_el = p.numel()
            szs.append(n_el)
            cur += n_el
            for base in range(0, n_el, 1024):
                c_tidx.append(ti)
                c_base.append(base)

        cache = {
            "params": ps,
            "ms": ms,
            "vs": vs,
            "n": len(ps),
            "n_chunks": len(c_tidx),
            "total": cur,
            "t_p": torch.tensor([p.data_ptr() for p in ps], device=dev, dtype=torch.int64),
            "t_g": torch.zeros(len(ps), device=dev, dtype=torch.int64),
            "t_g_ring": [torch.zeros(len(ps), dtype=torch.int64, pin_memory=True) for _ in range(4)],
            "t_g_events": [torch.cuda.Event(enable_timing=False) for _ in range(4)],
            "t_g_ready": [False, False, False, False],
            "ring_idx": 0,
            "last_g_ptrs": None,
            "t_m": torch.tensor([m.data_ptr() for m in ms], device=dev, dtype=torch.int64),
            "t_v": torch.tensor([v.data_ptr() for v in vs], device=dev, dtype=torch.int64),
            "t_sz": torch.tensor(szs, device=dev, dtype=torch.int64),
            "t_ctidx": torch.tensor(c_tidx, device=dev, dtype=torch.int32),
            "t_cbase": torch.tensor(c_base, device=dev, dtype=torch.int64),
            "step_dev": torch.tensor(steps, device=dev, dtype=torch.int64),
            "bc_buf": torch.empty(len(ps) * 2, device=dev, dtype=torch.float64),
            "device": dev,
        }
        self._group_caches[gi] = cache
        return cache

    def zero_grad(self, set_to_none: bool = True):
        global _LAST_FUSED_NORM_CACHE
        _LAST_FUSED_NORM_CACHE = None
        # Strictly honor set_to_none contract (unused params with grad=None are skipped).
        if set_to_none:
            super().zero_grad(set_to_none=True)
            return
        grads = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    grads.append(p.grad)
        if grads:
            torch._foreach_zero_(grads)

    def _sync_grad_ptrs(self, cache: dict[str, Any]) -> bool:
        ps = cache["params"]
        g_ptrs = []
        has_any_grad = False
        for p in ps:
            g = p.grad
            if g is None:
                g_ptrs.append(0)
            else:
                has_any_grad = True
                if not g.is_contiguous():
                    g = g.contiguous()
                    p.grad = g
                g_ptrs.append(g.data_ptr())
        if not has_any_grad:
            return False
        if g_ptrs != cache["last_g_ptrs"]:
            ridx = cache["ring_idx"]
            if cache["t_g_ready"][ridx]:
                cache["t_g_events"][ridx].synchronize()
            t_cpu = cache["t_g_ring"][ridx]
            cache["ring_idx"] = (ridx + 1) & 3
            t_cpu.copy_(torch.tensor(g_ptrs, dtype=torch.int64))
            dev = cache["device"]
            cache["t_g"].copy_(t_cpu, non_blocking=True)
            cache["t_g_events"][ridx].record(torch.cuda.current_stream(dev))
            cache["t_g_ready"][ridx] = True
            cache["last_g_ptrs"] = g_ptrs
        return True

    def _sync_steps_to_state(self):
        for cache in self._group_caches:
            if isinstance(cache, dict):
                step_vals = cache["step_dev"].detach().cpu().tolist()
                for p, sv in zip(cache["params"], step_vals):
                    if p in self.state:
                        self.state[p]["step"] = torch.tensor(float(sv), dtype=torch.float32)

    def state_dict(self):
        self._sync_steps_to_state()
        return super().state_dict()

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._group_caches = [None] * len(self.param_groups)

    def _fallback_group_step(self, group: dict[str, Any], found_inf, grad_scale):
        if found_inf is not None and float(found_inf.item()) != 0.0:
            return
        amsgrad = bool(group.get("amsgrad", False))
        params_with_grad, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps = [], [], [], [], [], []
        inv_scale = grad_scale.reciprocal() if grad_scale is not None else None
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            if inv_scale is not None:
                g = g.mul(inv_scale.to(device=g.device, dtype=g.dtype))
            st = self.state[p]
            if len(st) == 0:
                st["step"] = torch.tensor(0.0, dtype=torch.float32)
                st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                if amsgrad:
                    st["max_exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            elif amsgrad and "max_exp_avg_sq" not in st:
                st["max_exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            params_with_grad.append(p)
            grads.append(g)
            exp_avgs.append(st["exp_avg"])
            exp_avg_sqs.append(st["exp_avg_sq"])
            if amsgrad:
                max_exp_avg_sqs.append(st["max_exp_avg_sq"])
            state_steps.append(st["step"])
        if not params_with_grad:
            return
        b1, b2 = group["betas"]
        torch.optim._functional.adamw(
            params_with_grad, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps,
            amsgrad=amsgrad,
            beta1=b1, beta2=b2, lr=group["lr"],
            weight_decay=group["weight_decay"], eps=group["eps"],
            maximize=group.get("maximize", False),
        )

    @torch.no_grad()
    def step(self, closure=None):
        global _LAST_FUSED_NORM_CACHE
        _LAST_FUSED_NORM_CACHE = None
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        found_inf = getattr(self, "found_inf", None)
        grad_scale = getattr(self, "grad_scale", None)
        if not self._hip_eligible:
            for group in self.param_groups:
                self._fallback_group_step(group, found_inf, grad_scale)
            return loss

        found_inf_ptr = 0 if found_inf is None else found_inf.data_ptr()
        lib = _get_lib()
        cpp = _get_cpp()
        use_fp64 = os.environ.get("APPLIO_HIP_ADAMW_FP64", "1") == "1"

        for gi, group in enumerate(self.param_groups):
            if gi >= len(self._group_caches):
                self._group_caches.extend([None] * (gi + 1 - len(self._group_caches)))
            cache = self._group_caches[gi]
            if cache is None:
                cache = self._init_group_cache(gi, group)
            if cache is False or not isinstance(cache, dict) or cache["total"] == 0:
                self._fallback_group_step(group, found_inf, grad_scale)
                continue

            ps = cache["params"]
            if grad_scale is not None:
                inv_scale = grad_scale.reciprocal()
                for p in ps:
                    if p.grad is not None:
                        p.grad.mul_(inv_scale)

            if not self._sync_grad_ptrs(cache):
                continue

            b1, b2 = group["betas"]
            if cpp is not None:
                cpp.adamw_chunked_step(
                    cache["t_p"], cache["t_g"], cache["t_m"], cache["t_v"],
                    cache["t_sz"], cache["t_ctidx"], cache["t_cbase"],
                    found_inf, cache["step_dev"], cache["bc_buf"],
                    cache["n"], cache["n_chunks"],
                    float(group["lr"]), float(b1), float(b2),
                    float(group["eps"]), float(group["weight_decay"]),
                    use_fp64,
                )
            else:
                stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(cache["device"]).cuda_stream)
                rc = lib.rdna2_exact_adamw_chunked_launch(
                    ctypes.c_void_p(cache["t_p"].data_ptr()),
                    ctypes.c_void_p(cache["t_g"].data_ptr()),
                    ctypes.c_void_p(cache["t_m"].data_ptr()),
                    ctypes.c_void_p(cache["t_v"].data_ptr()),
                    ctypes.c_void_p(cache["t_sz"].data_ptr()),
                    ctypes.c_void_p(cache["t_ctidx"].data_ptr()),
                    ctypes.c_void_p(cache["t_cbase"].data_ptr()),
                    ctypes.c_void_p(found_inf_ptr),
                    ctypes.c_void_p(cache["step_dev"].data_ptr()),
                    ctypes.c_void_p(cache["bc_buf"].data_ptr()),
                    cache["n"],
                    cache["n_chunks"],
                    float(group["lr"]),
                    float(b1),
                    float(b2),
                    float(group["eps"]),
                    float(group["weight_decay"]),
                    stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"rdna2_exact_adamw_chunked_launch failed rc={rc}")
            if os.environ.get("APPLIO_HIP_V10", "0") == "1":
                # Raw-pointer updates are invisible to Tensor version counters.
                # Invalidate inference caches/autograd guards without a GPU sync;
                # a found_inf skip conservatively invalidates the same metadata.
                torch.autograd.graph.increment_version(ps)
        self._hip_steps += 1
        return loss


# ============================================================================
# 2. Win-Only Hybrid Direct HIP + v0.8/v1.0 Triton + MIOpen Conv Autograd Ops
# ============================================================================
_V08_MOD = None
_V08_BY_SHAPE: dict[tuple, dict] = {}
_V10_MOD = None
_V10_BY_SHAPE: dict[tuple, tuple[dict, dict]] = {}


def _load_v08_v10_tables():
    global _V08_MOD, _V10_MOD
    v08_dir = str(APP_DIR / "rvc/train/rdna2_v08")
    v10_dir = str(APP_DIR / "rvc/train/rdna2_v10")
    if v08_dir not in sys.path:
        sys.path.insert(0, v08_dir)
    if v10_dir not in sys.path:
        sys.path.insert(0, v10_dir)
    import v08_direct_conv
    import v10_native_conv
    _V08_MOD = v08_direct_conv
    _V10_MOD = v10_native_conv

    d08 = json.loads((APP_DIR / "rvc/train/rdna2_v08/dispatch.json").read_text())["entries"]
    for key, row in d08.items():
        parts = json.loads(key)
        lk = (tuple(parts[0]), tuple(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]))
        _V08_BY_SHAPE[lk] = row["directions"]

    d10 = json.loads((APP_DIR / "rvc/train/rdna2_v10/native_dispatch.json").read_text())["entries"]
    for _, row in d10.items():
        c = row["case"]
        lk = (c["kind"], tuple(c["shape"]), tuple(c["weight"]), tuple(c["stride"]),
              tuple(c["padding"]), tuple(c["dilation"]), int(c["groups"]))
        _V10_BY_SHAPE[lk] = (c, row["directions"])


_MODE_ID = {"bgemm": 1, "hip": 2}
_CPP_MODE_ID = {"bgemm": 1, "hip": 2, "nat": 3}


def _cpp_autograd_eligible(plan, x=None, w=None, bias=None):
    # v08/v10 retain their Python/Triton callbacks when backward is required.
    # Under no_grad / frozen forward-only calls, any _CPP_MODE_ID fwd can take C++ conv_forward_nograd!
    if plan["fwd"] not in _CPP_MODE_ID:
        return False
    if plan["dx"] in _CPP_MODE_ID and plan["dw"] in _CPP_MODE_ID:
        return True
    if not torch.is_grad_enabled():
        return True
    if x is not None and w is not None:
        if not (x.requires_grad or w.requires_grad or (bias is not None and bias.requires_grad)):
            return True
    return False


def _cpp_conv_apply(kind, x, w, bias, S=1, D=1, P=0, G=1, plan=None):
    x, w, bias = _cast_conv_inputs(x, w, bias)
    # G-step cached weights arrive as Half; D-step trainable FP32 weights
    # retain their own graph edge per invocation, even when data is shared.
    shadow = (_get_cast_fusion()._shadow(w)
              if _CAST_FUSED and w.dtype == torch.float32 else None)
    if plan is None:
        config = (kind, S, D, P, G, 2, 2, 2, 1)
    else:
        config = (kind, S, D, P, G, _CPP_MODE_ID[plan["fwd"]],
                  _CPP_MODE_ID.get(plan["dx"], 3), _CPP_MODE_ID.get(plan["dw"], 3),
                  plan["split_n" if kind in (2, 4) else "split_t"])
    return _get_cpp().v7_conv_autograd(x, w, bias, shadow, config, _CAST_FUSED)


def _chk_rc(rc: int, op: str):
    if rc != 0:
        raise RuntimeError(f"{op} failed rc={rc}")


class _FastConv1dK1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias):
        x, w, bias = _cast_at_conv_entry(ctx, x, w, bias)
        ctx.save_for_backward(x, w)
        ctx.has_bias = bias is not None
        cpp = _get_cpp()
        if cpp is not None:
            return cpp.c1d_k1_fwd(x, w, bias)
        y = torch.matmul(w.view(w.shape[0], w.shape[1]), x)
        if bias is not None:
            y.add_(bias.view(1, -1, 1))
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        x, w = ctx.saved_tensors
        dy = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
        need_x, need_w, need_b = ctx.needs_input_grad[:3]
        need_b = need_b and ctx.has_bias
        cpp = _get_cpp()
        if cpp is not None:
            dx, dw, db = cpp.c1d_k1_bwd(x, w, dy, need_x, need_w, need_b)
            return _restore_conv_grads(ctx, dx if need_x else None, dw if need_w else None, db if need_b else None)
        CO, CI, _ = w.shape
        dx = torch.matmul(w.view(CO, CI).t(), dy) if need_x else None
        if need_w:
            # Full-batch GEMM avoids per-batch FP16 intermediate rounding/overflow
            B, _, T = x.shape
            dw = torch.mm(dy.transpose(0, 1).reshape(CO, B * T), x.transpose(0, 1).reshape(CI, B * T).t()).unsqueeze(-1)
        else:
            dw = None
        db = dy.sum((0, 2)) if need_b else None
        return _restore_conv_grads(ctx, dx, dw, db)


class _HybridConv1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, S, D, P, plan, v08_dirs):
        x, w, bias = _cast_at_conv_entry(ctx, x, w, bias)
        ctx.save_for_backward(x, w)
        ctx.S, ctx.D, ctx.P, ctx.plan, ctx.v08_dirs = S, D, P, plan, v08_dirs
        ctx.has_bias = bias is not None
        fwd_impl = plan["fwd"]
        m_id = _MODE_ID.get(fwd_impl, 0)
        if m_id:
            cpp = _get_cpp()
            if cpp is not None:
                return cpp.c1d_fwd(x, w, bias, S, D, P, m_id)
            B, CI, TI = x.shape
            CO, _, K = w.shape
            TO = (TI + 2 * P - D * (K - 1) - 1) // S + 1
            st = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
            lib = _get_lib()
            if m_id == 1:
                Kt, Nt = CI * K, B * TO
                col = _get_fp16_buf(_COL_BUF, Kt * Nt, x.device, 48 * 1024 * 1024).view(Kt, Nt)
                ymat = _get_fp16_buf(_MAT_BUF, CO * Nt, x.device, 16 * 1024 * 1024).view(CO, Nt)
                y = torch.empty((B, CO, TO), device=x.device, dtype=torch.float16)
                _chk_rc(lib.rdna2_batched_im2col_launch(x.data_ptr(), col.data_ptr(), B, CI, TI, 1, K, S, D, P, TO, st), "c1d im2col")
                torch.mm(w.view(CO, Kt), col, out=ymat)
                _chk_rc(lib.rdna2_transpose_cbn_to_bcn_launch(
                    ymat.data_ptr(), bias.data_ptr() if bias is not None else 0, y.data_ptr(),
                    B, CO, TO, 1 if bias is not None else 0, st
                ), "c1d transpose_cbn")
                return y
            y = torch.empty((B, CO, TO), device=x.device, dtype=torch.float16)
            _chk_rc(lib.rdna2_conv1d_fwd_launch(
                x.data_ptr(), w.data_ptr(), bias.data_ptr() if bias is not None else 0, y.data_ptr(),
                B, CI, CO, TI, TO, K, S, D, P, 1, 1 if bias is not None else 0, st
            ), "c1d fwd")
            return y
        if fwd_impl == "v08":
            return _V08_MOD.conv_fwd(x, w, bias, dilation=D, padding=P, groups=1, config=v08_dirs["fwd"])
        return F.conv1d(x, w, bias, stride=S, padding=P, dilation=D, groups=1)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        x, w = ctx.saved_tensors
        dy = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
        S, D, P, plan, v08_dirs = ctx.S, ctx.D, ctx.P, ctx.plan, ctx.v08_dirs
        need_x, need_w, need_b = ctx.needs_input_grad[:3]
        need_b = need_b and ctx.has_bias
        dx = dw = db = None

        dx_impl = plan["dx"] if need_x else None
        dw_impl = plan["dw"] if need_w else None
        nat_x = dx_impl == "nat"
        nat_w = dw_impl == "nat"
        if nat_x or nat_w:
            gx, gw, _ = torch.ops.aten.convolution_backward.default(
                dy, x, w, None, [S], [P], [D], False, [0], 1, [nat_x, nat_w, False]
            )
            if nat_x:
                dx = gx
            if nat_w:
                dw = gw

        dx_m = _MODE_ID.get(dx_impl, 0)
        dw_m = _MODE_ID.get(dw_impl, 0)
        cpp = _get_cpp()
        if cpp is not None and (dx_m or dw_m or need_b):
            c_dx, c_dw, c_db = cpp.c1d_bwd(x, w, dy, S, D, P, dx_m, dw_m, need_b, plan["split_t"])
            if dx_m:
                dx = c_dx
            if dw_m:
                dw = c_dw
            if need_b:
                db = c_db
                need_b = False
        elif dx_m or dw_m:
            B, CI, TI = x.shape
            CO, _, K = w.shape
            TO = dy.shape[2]
            st = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
            lib = _get_lib()
            dymat = None
            if dx_m == 1 or dw_m == 1:
                Nt = B * TO
                dymat = _get_fp16_buf(_MAT_BUF, CO * Nt, x.device, 16 * 1024 * 1024).view(CO, Nt)
                _chk_rc(lib.rdna2_transpose_bcn_to_cbn_launch(dy.data_ptr(), dymat.data_ptr(), B, CO, TO, st), "c1d transpose_bcn")
            if dx_m == 1:
                Kt, Nt = CI * K, B * TO
                dcol = _get_fp16_buf(_COL_BUF, Kt * Nt, x.device, 48 * 1024 * 1024).view(Kt, Nt)
                torch.mm(w.view(CO, Kt).t(), dymat, out=dcol)
                dx = torch.empty((B, CI, TI), device=x.device, dtype=torch.float16)
                _chk_rc(lib.rdna2_batched_col2im_launch(dcol.data_ptr(), dx.data_ptr(), B, CI, TI, 1, K, S, D, P, TO, st), "c1d col2im")
            elif dx_m == 2:
                dx = torch.empty((B, CI, TI), device=x.device, dtype=torch.float16)
                _chk_rc(lib.rdna2_conv1d_dx_launch(dy.data_ptr(), w.data_ptr(), dx.data_ptr(), B, CI, CO, TI, TO, K, S, D, P, 1, st), "c1d dx")
            if dw_m == 1:
                Kt, Nt = CI * K, B * TO
                col = _get_fp16_buf(_COL_BUF, Kt * Nt, x.device, 48 * 1024 * 1024).view(Kt, Nt)
                _chk_rc(lib.rdna2_batched_im2col_launch(x.data_ptr(), col.data_ptr(), B, CI, TI, 1, K, S, D, P, TO, st), "c1d im2col dw")
                dw = torch.empty((CO, CI, K), device=x.device, dtype=torch.float16)
                torch.mm(dymat, col.t(), out=dw.view(CO, Kt))
            elif dw_m == 2:
                split_t = plan["split_t"]
                dw = torch.empty((CO, CI, K), device=x.device, dtype=torch.float16)
                part_ptr = _get_part_buf(B * split_t * CO * CI * K, x.device).data_ptr()
                _chk_rc(lib.rdna2_conv1d_dw_launch(x.data_ptr(), dy.data_ptr(), part_ptr, dw.data_ptr(), B, CI, CO, TI, TO, K, S, D, P, 1, split_t, st), "c1d dw")
            if need_b:
                db = dymat.sum(dim=1) if dymat is not None else dy.sum((0, 2))
                need_b = False

        if dx_impl == "v08":
            dx = _V08_MOD.conv_dx(dy, w, x.shape, dilation=D, padding=P, groups=1, config=v08_dirs["dx"])
        if dw_impl == "v08":
            dw = _V08_MOD.conv_dw(x, dy, w.shape, dilation=D, padding=P, groups=1, config=v08_dirs["dw"])
        if need_b:
            db = dy.sum((0, 2))
        return (*_restore_conv_grads(ctx, dx, dw, db), None, None, None, None, None)


class _HybridGConv1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, S, P, G, plan):
        x, w, bias = _cast_at_conv_entry(ctx, x, w, bias)
        ctx.save_for_backward(x, w)
        ctx.S, ctx.P, ctx.G, ctx.plan = S, P, G, plan
        ctx.has_bias = bias is not None
        if plan["fwd"] == "hip":
            cpp = _get_cpp()
            if cpp is not None:
                return cpp.gconv1d_fwd(x, w, bias, S, P, G)
            B, CI, TI = x.shape
            CO, _, K = w.shape
            TO = (TI + 2 * P - K) // S + 1
            y = torch.empty((B, CO, TO), device=x.device, dtype=torch.float16)
            st = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
            _chk_rc(_get_lib().rdna2_gconv1d_ci4_fwd_launch(
                x.data_ptr(), w.data_ptr(), bias.data_ptr() if bias is not None else 0, y.data_ptr(),
                B, CI, CO, TI, TO, K, S, P, G, 1 if bias is not None else 0, st
            ), "gconv1d fwd")
            return y
        return F.conv1d(x, w, bias, stride=S, padding=P, dilation=1, groups=G)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        x, w = ctx.saved_tensors
        dy = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
        S, P, G, plan = ctx.S, ctx.P, ctx.G, ctx.plan
        need_x, need_w, need_b = ctx.needs_input_grad[:3]
        need_b = need_b and ctx.has_bias
        dx = dw = db = None

        dx_impl = plan["dx"] if need_x else None
        dw_impl = plan["dw"] if need_w else None
        nat_x = dx_impl == "nat"
        nat_w = dw_impl == "nat"
        if nat_x or nat_w:
            gx, gw, _ = torch.ops.aten.convolution_backward.default(
                dy, x, w, None, [S], [P], [1], False, [0], G, [nat_x, nat_w, False]
            )
            if nat_x:
                dx = gx
            if nat_w:
                dw = gw

        do_dx = dx_impl == "hip"
        do_dw = dw_impl == "hip"
        cpp = _get_cpp()
        if cpp is not None and (do_dx or do_dw or need_b):
            c_dx, c_dw, c_db = cpp.gconv1d_bwd(x, w, dy, S, P, G, do_dx, do_dw, need_b, plan["split_t"])
            if do_dx:
                dx = c_dx
            if do_dw:
                dw = c_dw
            if need_b:
                db = c_db
                need_b = False
        elif do_dx or do_dw:
            B, CI, TI = x.shape
            CO, ci_g, K = w.shape
            TO = dy.shape[2]
            st = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
            if do_dx:
                dx = torch.empty((B, CI, TI), device=x.device, dtype=torch.float16)
                _chk_rc(_get_lib().rdna2_gconv1d_ci4_dx_launch(dy.data_ptr(), w.data_ptr(), dx.data_ptr(), B, CI, CO, TI, TO, K, S, P, G, st), "gconv1d dx")
            if do_dw:
                split_t = plan["split_t"]
                dw = torch.empty((CO, ci_g, K), device=x.device, dtype=torch.float16)
                part_ptr = _get_part_buf(B * split_t * CO * ci_g * K, x.device).data_ptr()
                _chk_rc(_get_lib().rdna2_gconv1d_ci4_dw_launch(x.data_ptr(), dy.data_ptr(), part_ptr, dw.data_ptr(), B, CI, CO, TI, TO, K, S, P, G, split_t, st), "gconv1d dw")
        if need_b:
            db = dy.sum((0, 2))
        return (*_restore_conv_grads(ctx, dx, dw, db), None, None, None, None)


class _HybridConv2dKx1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, S, P, plan, v10_entry):
        x, w, bias = _cast_at_conv_entry(ctx, x, w, bias)
        ctx.save_for_backward(x, w)
        ctx.S, ctx.P, ctx.plan, ctx.v10_entry = S, P, plan, v10_entry
        ctx.has_bias = bias is not None
        fwd_impl = plan["fwd"]
        m_id = _MODE_ID.get(fwd_impl, 0)
        if m_id:
            cpp = _get_cpp()
            if cpp is not None:
                return cpp.c2d_fwd(x, w, bias, S, P, m_id)
            B, CI, H, Q = x.shape
            CO, _, R, _ = w.shape
            HO = (H + 2 * P - R) // S + 1
            st = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
            lib = _get_lib()
            if m_id == 1:
                Kt, HOQ = CI * R, HO * Q
                Nt = B * HOQ
                col = _get_fp16_buf(_COL_BUF, Kt * Nt, x.device, 48 * 1024 * 1024).view(Kt, Nt)
                ymat = _get_fp16_buf(_MAT_BUF, CO * Nt, x.device, 16 * 1024 * 1024).view(CO, Nt)
                y = torch.empty((B, CO, HO, Q), device=x.device, dtype=torch.float16)
                _chk_rc(lib.rdna2_batched_im2col_launch(x.data_ptr(), col.data_ptr(), B, CI, H, Q, R, S, 1, P, HO, st), "c2d im2col")
                torch.mm(w.view(CO, Kt), col, out=ymat)
                _chk_rc(lib.rdna2_transpose_cbn_to_bcn_launch(
                    ymat.data_ptr(), bias.data_ptr() if bias is not None else 0, y.data_ptr(),
                    B, CO, HOQ, 1 if bias is not None else 0, st
                ), "c2d transpose_cbn")
                return y
            y = torch.empty((B, CO, HO, Q), device=x.device, dtype=torch.float16)
            _chk_rc(lib.rdna2_conv2d_kx1_fwd_launch(
                x.data_ptr(), w.data_ptr(), bias.data_ptr() if bias is not None else 0, y.data_ptr(),
                B, CI, CO, H, Q, R, S, 1, P, HO, 1 if bias is not None else 0, st
            ), "c2d fwd")
            return y
        if fwd_impl == "v10":
            c, dirs = v10_entry
            return _V10_MOD.run(c, "fwd", x, w, bias=bias, config=dirs["fwd"])
        return F.conv2d(x, w, bias, stride=(S, 1), padding=(P, 0))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        x, w = ctx.saved_tensors
        dy = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
        S, P, plan, v10_entry = ctx.S, ctx.P, ctx.plan, ctx.v10_entry
        need_x, need_w, need_b = ctx.needs_input_grad[:3]
        need_b = need_b and ctx.has_bias
        dx = dw = db = None

        dx_impl = plan["dx"] if need_x else None
        dw_impl = plan["dw"] if need_w else None
        nat_x = dx_impl == "nat"
        nat_w = dw_impl == "nat"
        if nat_x or nat_w:
            gx, gw, _ = torch.ops.aten.convolution_backward.default(
                dy, x, w, None, [S, 1], [P, 0], [1, 1], False, [0, 0], 1, [nat_x, nat_w, False]
            )
            if nat_x:
                dx = gx
            if nat_w:
                dw = gw

        dx_m = _MODE_ID.get(dx_impl, 0)
        dw_m = _MODE_ID.get(dw_impl, 0)
        cpp = _get_cpp()
        if cpp is not None and (dx_m or dw_m or need_b):
            c_dx, c_dw, c_db = cpp.c2d_bwd(x, w, dy, S, P, dx_m, dw_m, need_b, plan["split_n"])
            if dx_m:
                dx = c_dx
            if dw_m:
                dw = c_dw
            if need_b:
                db = c_db
                need_b = False
        elif dx_m or dw_m:
            B, CI, H, Q = x.shape
            CO, _, R, _ = w.shape
            HO = dy.shape[2]
            HOQ = HO * Q
            st = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
            lib = _get_lib()
            dymat = None
            if dx_m == 1 or dw_m == 1:
                Nt = B * HOQ
                dymat = _get_fp16_buf(_MAT_BUF, CO * Nt, x.device, 16 * 1024 * 1024).view(CO, Nt)
                _chk_rc(lib.rdna2_transpose_bcn_to_cbn_launch(dy.data_ptr(), dymat.data_ptr(), B, CO, HOQ, st), "c2d transpose_bcn")
            if dx_m == 1:
                Kt, Nt = CI * R, B * HOQ
                dcol = _get_fp16_buf(_COL_BUF, Kt * Nt, x.device, 48 * 1024 * 1024).view(Kt, Nt)
                torch.mm(w.view(CO, Kt).t(), dymat, out=dcol)
                dx = torch.empty((B, CI, H, Q), device=x.device, dtype=torch.float16)
                _chk_rc(lib.rdna2_batched_col2im_launch(dcol.data_ptr(), dx.data_ptr(), B, CI, H, Q, R, S, 1, P, HO, st), "c2d col2im")
            elif dx_m == 2:
                dx = torch.empty((B, CI, H, Q), device=x.device, dtype=torch.float16)
                _chk_rc(lib.rdna2_conv2d_kx1_dx_launch(dy.data_ptr(), w.data_ptr(), dx.data_ptr(), B, CI, CO, H, Q, R, S, P, HO, st), "c2d dx")
            if dw_m == 1:
                Kt, Nt = CI * R, B * HOQ
                col = _get_fp16_buf(_COL_BUF, Kt * Nt, x.device, 48 * 1024 * 1024).view(Kt, Nt)
                _chk_rc(lib.rdna2_batched_im2col_launch(x.data_ptr(), col.data_ptr(), B, CI, H, Q, R, S, 1, P, HO, st), "c2d im2col dw")
                dw = torch.empty((CO, CI, R, 1), device=x.device, dtype=torch.float16)
                torch.mm(dymat, col.t(), out=dw.view(CO, Kt))
            elif dw_m == 2:
                split_n = plan["split_n"]
                dw = torch.empty((CO, CI, R, 1), device=x.device, dtype=torch.float16)
                part_ptr = _get_part_buf(split_n * CO * CI * R, x.device).data_ptr()
                _chk_rc(lib.rdna2_conv2d_kx1_dw_launch(x.data_ptr(), dy.data_ptr(), part_ptr, dw.data_ptr(), B, CI, CO, H, Q, R, S, P, HO, split_n, st), "c2d dw")
            if need_b:
                db = dymat.sum(dim=1) if dymat is not None else dy.sum((0, 2, 3))
                need_b = False

        if dx_impl == "v10":
            c, dirs = v10_entry
            dx = _V10_MOD.run(c, "dx", x, w, dy, config=dirs["dx"])
        if dw_impl == "v10":
            c, dirs = v10_entry
            dw = _V10_MOD.run(c, "dw", x, w, dy, config=dirs["dw"])
        if need_b:
            db = dy.sum((0, 2, 3))
        return (*_restore_conv_grads(ctx, dx, dw, db), None, None, None, None)


def _select_conv1d_plan(B, CI, CO, TI, K, S, D, P, v08_dirs):
    """Measured win-only policy for groups=1 Conv1d (arbitrary S, D, P)."""
    TO = (TI + 2 * P - D * (K - 1) - 1) // S + 1
    same_len = (S == 1 and TO == TI)
    has_v08_fwd = same_len and v08_dirs is not None and "fwd" in v08_dirs
    has_v08_dx = same_len and v08_dirs is not None and "dx" in v08_dirs

    # Small-C strided / non-strided NSF noise_convs & conv_post (11x-60x faster dW!)
    if CI == 1 and CO == 32 and K == 1 and S == 1 and D == 1 and TI >= 4096:
        return {"fwd": "nat", "dx": "nat", "dw": "hip", "split_t": 8}
    if CI == 1 and CO == 64 and K == 4 and S == 2 and D == 1 and TI >= 4096:
        return {"fwd": "nat", "dx": "nat", "dw": "hip", "split_t": 2}
    if CI == 1 and CO == 128 and K == 8 and S == 4 and D == 1 and TI >= 4096:
        return {"fwd": "nat", "dx": "nat", "dw": "hip", "split_t": 1}
    if CI == 32 and CO == 1 and K == 7 and S == 1 and D == 1 and TI >= 4096:
        return {"fwd": "nat", "dx": "nat", "dw": "hip", "split_t": 4}
    if CI == 1 and CO == 16 and K == 15 and S == 1 and D == 1:
        return {"fwd": "nat", "dx": "nat", "dw": "hip", "split_t": 16}

    # TextEncoder FFN: 192<->768 K=3 (valid padding P=0 or same padding P=1)
    if S == 1 and D == 1 and K == 3 and ((CI == 192 and CO == 768) or (CI == 768 and CO == 192)) and TI >= 64:
        return {"fwd": "bgemm", "dx": "bgemm", "dw": "bgemm", "split_t": 1}

    if not same_len:
        return None
    T = TI
    if CI == 128 and CO == 128 and T >= 512:
        if K == 11:
            return {"fwd": "bgemm", "dx": "bgemm", "dw": "hip", "split_t": 2}
        if K == 7:
            return {"fwd": "bgemm", "dx": "bgemm", "dw": "hip", "split_t": 2}
        if K == 3:
            return {"fwd": "hip", "dx": "hip", "dw": "hip", "split_t": 4}
    if CI == 64 and CO == 64 and T >= 512 and K in (11, 7, 3):
        if _C32_IMPLICIT:
            return {"fwd": "hip", "dx": "hip", "dw": "hip", "split_t": 4}
        return {"fwd": "hip" if K in (3, 7) else ("v08" if has_v08_fwd else "hip"),
                "dx": "hip", "dw": "hip", "split_t": 4}
    if CI == 32 and CO == 32 and T >= 1024 and K in (11, 7, 3):
        if _C32_IMPLICIT:
            # Strict per-direction win-only policy:
            # - K=3 training (v08 hit): v08 wins fwd (0.037ms vs 0.057ms) & dx (0.042ms vs 0.058ms)
            # - K=11 training (v08 hit): v08 wins fwd (0.104ms vs 0.118ms), while v8 BM=32 wins dx (0.121ms vs 0.138ms, 1.14x)!
            # - K=7 (all directions) & any arbitrary inference length T (v08 miss): v8 BM=32 wins both fwd & dx!
            if K == 3 and has_v08_fwd and has_v08_dx:
                return {"fwd": "v08", "dx": "v08", "dw": "hip", "split_t": 8}
            if K == 11 and has_v08_fwd:
                return {"fwd": "v08", "dx": "hip", "dw": "hip", "split_t": 4}
            return {"fwd": "hip", "dx": "hip", "dw": "hip", "split_t": 8 if K == 3 else 4}
        return {"fwd": "v08" if has_v08_fwd else ("hip" if D > 1 else "nat"),
                "dx": "v08" if has_v08_dx else ("hip" if D > 1 else "nat"),
                "dw": "hip", "split_t": 8 if K == 3 else 4}
    if CI == 256 and CO == 256 and K in (3, 7, 11):
        if K == 11:
            return {"fwd": "bgemm", "dx": "bgemm", "dw": "bgemm", "split_t": 1}
        return {"fwd": "bgemm", "dx": "bgemm", "dw": "hip", "split_t": 1}
    if CI == 192 and CO == 384 and K == 5 and D == 1 and T >= 32:
        return {"fwd": "bgemm", "dx": "bgemm", "dw": "bgemm", "split_t": 1}
    if CI == 1024 and CO == 1024 and K == 5 and D == 1:
        return {"fwd": "bgemm", "dx": "bgemm", "dw": "bgemm", "split_t": 1}
    return None


def _select_gconv1d_plan(B, CI, CO, TI, K, S, P, G):
    if G <= 1 or CI % G != 0 or CO % G != 0:
        return None
    if (CI // G) != 4 or (CO // G) > 16 or K != 41 or S != 4 or P != 20:
        return None
    if _GCONV_V8:
        if G == 256 and CI == 1024 and CO == 1024:
            return {"fwd": "hip", "dx": "hip", "dw": "hip", "split_t": 1}
        if G == 4 and CI == 16 and CO == 64:
            return {"fwd": "hip", "dx": "hip", "dw": "hip", "split_t": 10}
        if G == 16 and CI == 64 and CO == 256:
            return {"fwd": "hip", "dx": "hip", "dw": "hip", "split_t": 2}
        if G == 64 and CI == 256 and CO == 1024:
            return {"fwd": "hip", "dx": "hip", "dw": "hip", "split_t": 1}
    if G == 256 and CI == 1024 and CO == 1024:
        return {"fwd": "hip", "dx": "hip", "dw": "hip", "split_t": 1}
    if G == 4 and CI == 16 and CO == 64:
        return {"fwd": "nat", "dx": "hip", "dw": "hip", "split_t": 4}
    if G in (16, 64):
        return {"fwd": "nat", "dx": "hip", "dw": "nat", "split_t": 2}
    return None


class _HybridConvTranspose1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, S, P, plan):
        x, w, bias = _cast_at_conv_entry(ctx, x, w, bias)
        ctx.save_for_backward(x, w)
        ctx.S, ctx.P, ctx.plan = S, P, plan
        ctx.has_bias = bias is not None
        m_id = _MODE_ID.get(plan["fwd"], 0)
        cpp = _get_cpp()
        if cpp is not None and m_id:
            return cpp.c1d_transpose_fwd(x, w, bias, S, P, m_id)
        return F.conv_transpose1d(x, w, bias, stride=S, padding=P)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        x, w = ctx.saved_tensors
        dy = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
        S, P, plan = ctx.S, ctx.P, ctx.plan
        need_x, need_w, need_b = ctx.needs_input_grad[:3]
        need_b = need_b and ctx.has_bias
        dx = dw = db = None

        dx_impl = plan["dx"] if need_x else None
        dw_impl = plan["dw"] if need_w else None
        nat_x = dx_impl == "nat"
        nat_w = dw_impl == "nat"
        if nat_x or nat_w:
            gx, gw, _ = torch.ops.aten.convolution_backward.default(
                dy, x, w, None, [S], [P], [1], True, [0], 1, [nat_x, nat_w, False]
            )
            if nat_x:
                dx = gx
            if nat_w:
                dw = gw

        dx_m = _MODE_ID.get(dx_impl, 0)
        dw_m = _MODE_ID.get(dw_impl, 0)
        cpp = _get_cpp()
        if cpp is not None and (dx_m or dw_m or need_b):
            c_dx, c_dw, c_db = cpp.c1d_transpose_bwd(x, w, dy, S, P, dx_m, dw_m, need_b, plan["split_n"])
            if dx_m:
                dx = c_dx
            if dw_m:
                dw = c_dw
            if need_b:
                db = c_db
                need_b = False
        if need_b:
            db = dy.sum((0, 2))
        return (*_restore_conv_grads(ctx, dx, dw, db), None, None, None)


def _select_conv_transpose1d_plan(B, CI, CO, TI, K, S, P):
    if not _CONV_TRANSPOSE or B <= 0 or B > 65535 or CO > 65535 or CI > 65535 or S < 1 or S > 65535 or P < 0 or K < 1:
        return None
    TO = (TI - 1) * S - 2 * P + K
    if TO <= 0 or B * max(TI, TO) > 200_000_000:
        return None
    # HiFi-GAN / NSF upsamplers (measured per-direction winners from bench_v8_ops_micro.py):
    # Up 0: 512->256 K=16 S=10 P=3 (TI=32 -> TO=320): bgemm 3.02x fwd / 2.20x bwd
    # Up 1: 256->128 K=16 S=10 P=3 (TI=320 -> TO=3200): bgemm 2.80x fwd / 2.58x bwd
    # Up 2: 128->64  K=4  S=2  P=1 (TI=3200 -> TO=6400): bgemm fwd (0.113ms) + hip bwd (0.316ms, 3.33x)
    # Up 3: 64->32   K=4  S=2  P=1 (TI=6400 -> TO=12800): bgemm fwd (0.095ms) + hip bwd (0.377ms, 7.32x!)
    if K == 16 and S == 10 and P == 3 and ((CI == 512 and CO == 256) or (CI == 256 and CO == 128)):
        return {"fwd": "bgemm", "dx": "bgemm", "dw": "bgemm", "split_n": 1}
    if K == 4 and S == 2 and P == 1 and ((CI == 128 and CO == 64) or (CI == 64 and CO == 32)):
        fwd_m = "bgemm" if (B * TI <= 65536) else "hip"
        return {"fwd": fwd_m, "dx": "hip", "dw": "hip", "split_n": 8}
    # Support arbitrary 20k/32k/48k RVC upsampler strides cleanly when requested
    if 2 * P == K - S and CI >= 32 and CO >= 32:
        if B * TI <= 4096:
            return {"fwd": "bgemm", "dx": "bgemm", "dw": "bgemm", "split_n": 1}
        return {"fwd": "hip", "dx": "hip", "dw": "hip", "split_n": 8}
    return None


def _select_conv2d_plan(B, CI, CO, H, Q, R, S, P, v10_entry):
    dirs10 = v10_entry[1] if v10_entry is not None else {}
    if CI == 512 and CO == 1024 and R == 5 and S == 3:
        return {"fwd": "bgemm", "dx": "bgemm", "dw": "bgemm", "split_n": 1}
    if CI == 128 and CO == 512 and R == 5 and S == 3:
        return {"fwd": "bgemm", "dx": "bgemm", "dw": "hip", "split_n": 8}
    if CI == 1024 and CO == 1024 and R == 5 and S == 1:
        # Preserve v7.0-rc1 behavior (`Q==11` fwd -> "nat") unless APPLIO_HIP_WINOGRAD_Q11=1!
        fwd_choice = "bgemm" if ((_WINOGRAD and _WINOGRAD_Q11) or not (B == 8 and Q == 11)) else "nat"
        return {"fwd": fwd_choice, "dx": "bgemm", "dw": "bgemm", "split_n": 1}
    if CI == 32 and CO == 128 and R == 5 and S == 3:
        return {"fwd": "hip",
                "dx": "v10" if "dx" in dirs10 else "hip",
                "dw": "hip", "split_n": 8}
    if CI == 1 and CO == 32 and R == 5 and S == 3:
        return {"fwd": "hip",
                "dx": "v10" if "dx" in dirs10 else "nat",
                "dw": "v10" if "dw" in dirs10 else "nat", "split_n": 8}
    if CI == 1024 and CO == 1 and R == 3 and S == 1:
        return {"fwd": "hip", "dx": "hip", "dw": "hip", "split_n": 4}
    return None


def _amp_dtypes_ok(x, w, bias) -> bool:
    amp = torch.is_autocast_enabled("cuda")
    if amp:
        if torch.get_autocast_dtype("cuda") != torch.float16:
            return False
        allowed = (torch.float16, torch.float32)
    else:
        allowed = (torch.float16,)
    return x.dtype in allowed and w.dtype in allowed and (bias is None or bias.dtype in allowed)


_DIRECT_INSTALLED = False

def install_direct_hip_conv():
    global _DIRECT_INSTALLED
    if _DIRECT_INSTALLED:
        return
    _load_v08_v10_tables()
    _get_lib()  # eager load
    cpp = _get_cpp()  # eager load C++ shim
    if _CPP_AUTOGRAD and (cpp is None or not hasattr(cpp, "v7_conv_autograd")):
        raise RuntimeError("APPLIO_HIP_CPP_AUTOGRAD requires rebuilding the C++ extension")
    if _WN_FUSED:
        _get_cast_fusion().install_weight_norm_shadow()
    if os.environ.get("APPLIO_HIP_V9", "0") == "1":
        import v9_weightnorm
        v9_weightnorm.install()
    old_c1 = torch.nn.Conv1d._conv_forward
    old_c2 = torch.nn.Conv2d._conv_forward
    old_ct1 = torch.nn.ConvTranspose1d.forward

    def hip_conv1d(module, x, w, bias):
        if (x.device.type != "cuda" or x.ndim != 3 or w.ndim != 3 or
                module.padding_mode != "zeros" or not isinstance(module.padding, tuple) or
                not _is_gfx1030(x.device.index) or not _amp_dtypes_ok(x, w, bias)):
            return old_c1(module, x, w, bias)
        S = module.stride[0]
        D = module.dilation[0]
        P = int(module.padding[0])
        G = module.groups
        B, CI, T = x.shape
        CO, _, K = w.shape
        if B <= 0 or B > 65535 or CI > 65535 or CO > 65535 or G > 65535 or T <= 0:
            return old_c1(module, x, w, bias)
        if G == 1:
            if K == 1 and S == 1 and P == 0 and CI >= 64 and CO >= 64 and (T > 1 or CO <= 2048):
                tag = f"k1_{CI}_{CO}"
                _HITS[tag] = _HITS.get(tag, 0) + 1
                if _CPP_AUTOGRAD:
                    return _cpp_conv_apply(0, x, w, bias)
                return _FastConv1dK1.apply(*_cast_conv_inputs(x, w, bias))
            v08_dirs = _V08_BY_SHAPE.get((tuple(x.shape), tuple(w.shape), D, P, 1)) if S == 1 else None
            plan = _select_conv1d_plan(B, CI, CO, T, K, S, D, P, v08_dirs)
            if plan is not None:
                tag = f"c1d_{CI}_{CO}_K{K}_S{S}_D{D}"
                _HITS[tag] = _HITS.get(tag, 0) + 1
                if _CPP_AUTOGRAD and _cpp_autograd_eligible(plan, x, w, bias):
                    return _cpp_conv_apply(1, x, w, bias, S=S, D=D, P=P, plan=plan)
                return _HybridConv1d.apply(*_cast_conv_inputs(x, w, bias), S, D, P, plan, v08_dirs)
        elif G > 1 and D == 1:
            plan = _select_gconv1d_plan(B, CI, CO, T, K, S, P, G)
            if plan is not None:
                tag = f"g1d_{CI}_{CO}_G{G}"
                _HITS[tag] = _HITS.get(tag, 0) + 1
                if _CPP_AUTOGRAD and _cpp_autograd_eligible(plan):
                    return _cpp_conv_apply(3, x, w, bias, S=S, P=P, G=G, plan=plan)
                return _HybridGConv1d.apply(*_cast_conv_inputs(x, w, bias), S, P, G, plan)
        return old_c1(module, x, w, bias)

    def hip_conv2d(module, x, w, bias):
        if (x.device.type != "cuda" or x.ndim != 4 or w.ndim != 4 or
                module.padding_mode != "zeros" or module.groups != 1 or
                w.shape[3] != 1 or module.stride[1] != 1 or module.dilation != (1, 1) or
                not isinstance(module.padding, tuple) or module.padding[1] != 0 or
                not _is_gfx1030(x.device.index) or not _amp_dtypes_ok(x, w, bias)):
            return old_c2(module, x, w, bias)
        B, CI, H, Q = x.shape
        CO, _, R, _ = w.shape
        if B <= 0 or B > 65535 or CI > 65535 or CO > 65535 or H <= 0 or Q <= 0:
            return old_c2(module, x, w, bias)
        S = module.stride[0]
        P = module.padding[0]
        v10_entry = _V10_BY_SHAPE.get(
            ("conv2d", tuple(x.shape), tuple(w.shape), (S, 1), (P, 0), (1, 1), 1)
        )
        plan = _select_conv2d_plan(B, CI, CO, H, Q, R, S, P, v10_entry)
        if plan is not None:
            tag = f"c2d_{CI}_{CO}_K{R}_S{S}"
            _HITS[tag] = _HITS.get(tag, 0) + 1
            if _CPP_AUTOGRAD and _cpp_autograd_eligible(plan, x, w, bias):
                return _cpp_conv_apply(2, x, w, bias, S=S, P=P, plan=plan)
            return _HybridConv2dKx1.apply(*_cast_conv_inputs(x, w, bias), S, P, plan, v10_entry)
        return old_c2(module, x, w, bias)

    def hip_conv_transpose1d(module, x, output_size=None):
        if output_size is not None:
            return old_ct1(module, x, output_size)
        w = module.weight
        bias = module.bias
        if (x.device.type != "cuda" or x.ndim != 3 or w.ndim != 3 or
                module.padding_mode != "zeros" or module.groups != 1 or
                module.dilation != (1,) or module.output_padding != (0,) or
                not isinstance(module.padding, tuple) or not isinstance(module.stride, tuple) or
                not _is_gfx1030(x.device.index) or not _amp_dtypes_ok(x, w, bias)):
            return old_ct1(module, x, output_size)
        B, CI, TI = x.shape
        W_CI, CO, K = w.shape
        if W_CI != CI:
            return old_ct1(module, x, output_size)
        S = module.stride[0]
        P = int(module.padding[0])
        plan = _select_conv_transpose1d_plan(B, CI, CO, TI, K, S, P)
        if plan is not None:
            tag = f"ct1d_{CI}_{CO}_K{K}_S{S}"
            _HITS[tag] = _HITS.get(tag, 0) + 1
            if _CPP_AUTOGRAD and _cpp_autograd_eligible(plan):
                return _cpp_conv_apply(4, x, w, bias, S=S, P=P, plan=plan)
            return _HybridConvTranspose1d.apply(*_cast_conv_inputs(x, w, bias), S, P, plan)
        return old_ct1(module, x, output_size)

    torch.nn.Conv1d._conv_forward = hip_conv1d
    torch.nn.Conv2d._conv_forward = hip_conv2d
    if _CONV_TRANSPOSE:
        torch.nn.ConvTranspose1d.forward = hip_conv_transpose1d
    if os.environ.get("APPLIO_HIP_V10", "0") == "1":
        from v10_resblock_hook import install_v10_resblock
        from v10_pipeline_hook import install_lazy
        install_v10_resblock()
        install_lazy()
    _DIRECT_INSTALLED = True


def _has_spectral_norm(module: torch.nn.Module) -> bool:
    for m in module.modules():
        plist = getattr(m, "parametrizations", None)
        if plist is not None:
            for entries in plist.values():
                for ent in entries:
                    if "spectral" in type(ent).__name__.lower():
                        return True
        if hasattr(m, "weight_u") and hasattr(m, "weight_v"):
            return True
    return False


def install_d_wn_cache(batch16_d: bool = False):
    from rvc.lib.algorithm.discriminators import MultiPeriodDiscriminator
    if os.environ.get("APPLIO_HIP_V9", "0") == "1":
        from v9_weightnorm import batch_scope as wn_scope
    else:
        from contextlib import nullcontext
        wn_scope = lambda module: nullcontext()

    orig = MultiPeriodDiscriminator.forward

    @functools.wraps(orig)
    def cached_mpd_forward(self, y, y_hat):
        global _FP16_W_CACHE
        if not self.training or self.checkpointing or _has_spectral_norm(self):
            return orig(self, y, y_hat)
        # Check ALL discriminator parameters so partial-freeze setups never treat MPD as fully frozen!
        d_req = any(p.requires_grad for p in self.parameters())
        prev_cache = _FP16_W_CACHE
        # Enable FP16 weight cast cache ONLY in G-step (D frozen, d_req=False) so D-step keeps
        # independent FP16->FP32 cast nodes and accumulates real/fake dW strictly in FP32!
        _FP16_W_CACHE = {} if not d_req else None
        try:
            with wn_scope(self), torch.nn.utils.parametrize.cached():
                if not d_req:
                    y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
                    for d in self.discriminators:
                        with torch.no_grad():
                            y_d_r, fmap_r = d(y)
                        y_d_g, fmap_g = d(y_hat)
                        y_d_rs.append(y_d_r)
                        y_d_gs.append(y_d_g)
                        fmap_rs.append(fmap_r)
                        fmap_gs.append(fmap_g)
                    return y_d_rs, y_d_gs, fmap_rs, fmap_gs
                if batch16_d and y.shape == y_hat.shape:
                    both = torch.cat((y, y_hat), dim=0)
                    y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
                    for d in self.discriminators:
                        y_both, fmap_both = d(both)
                        yr, yg = y_both.chunk(2, dim=0)
                        y_d_rs.append(yr)
                        y_d_gs.append(yg)
                        fr, fg = [], []
                        for fm in fmap_both:
                            a, b = fm.chunk(2, dim=0)
                            fr.append(a)
                            fg.append(b)
                        fmap_rs.append(fr)
                        fmap_gs.append(fg)
                    return y_d_rs, y_d_gs, fmap_rs, fmap_gs
                return orig(self, y, y_hat)
        finally:
            _FP16_W_CACHE = prev_cache

    MultiPeriodDiscriminator.forward = cached_mpd_forward


def install_linear1_fix():
    from rvc.lib.algorithm.generators import hifigan_mrf, hifigan_nsf

    v10_fma = (os.environ.get("APPLIO_HIP_V10") == "1"
               and os.environ.get("APPLIO_HIP_V10_LINEAR1_FMA", "1") == "1")
    for mod in (hifigan_mrf, hifigan_nsf):
        cls = getattr(mod, "SourceModuleHnNSF", None)
        if cls is None:
            continue
        orig = cls.forward

        @functools.wraps(orig)
        def fast_source_fwd(self, x, *args, _orig=orig, **kwargs):
            if self.l_linear.in_features == 1 and self.l_linear.out_features == 1:
                sine_wavs, _, _ = self.l_sin_gen(x, *args, **kwargs)
                w = self.l_linear.weight
                b = self.l_linear.bias
                # Preserve exact AMP autocast dtype (FP16 under autocast, matching F.linear)
                if sine_wavs.is_cuda and torch.is_autocast_enabled("cuda"):
                    dt = torch.get_autocast_dtype("cuda")
                    sine_wavs = sine_wavs.to(dtype=dt)
                    w = w.to(dtype=dt)
                    b = b.to(dtype=dt) if b is not None else None
                else:
                    sine_wavs = sine_wavs.to(dtype=w.dtype)
                if (v10_fma and not self.training and not torch.is_grad_enabled()
                        and sine_wavs.is_cuda and sine_wavs.dtype == torch.float16
                        and b is not None):
                    # One opmath multiply-add retains native Linear(1,1)'s
                    # Half output boundary; avoid an intermediate Half product.
                    merged = torch.addcmul(b.view(1, 1, 1), sine_wavs, w.view(1, 1, 1))
                    _HITS["v10_linear1_fma"] = _HITS.get("v10_linear1_fma", 0) + 1
                else:
                    merged = sine_wavs * w.view(1, 1, 1)
                    if b is not None:
                        merged = merged + b.view(1, 1, 1)
                return self.l_tanh(merged), None, None
            return _orig(self, x, *args, **kwargs)

        cls.forward = fast_source_fwd


def install_fused_unscale_gradnorm(train=None):
    cpp = _get_cpp()
    if cpp is None or not hasattr(cpp, "v8_fused_unscale_gradnorm"):
        return

    if not getattr(torch.amp.GradScaler, "_applio_v8_unscale_installed", False):
        orig_unscale = torch.amp.GradScaler._unscale_grads_

        @functools.wraps(orig_unscale)
        def fused_unscale_grads(self, optimizer, inv_scale, found_inf, allow_fp16):
            global _LAST_FUSED_NORM_CACHE
            _LAST_FUSED_NORM_CACHE = None
            if (isinstance(optimizer, DirectHIPExactAdamW) and optimizer._hip_eligible
                    and len(optimizer.param_groups) == 1):
                if len(optimizer._group_caches) < 1:
                    optimizer._group_caches = [None]
                cache = optimizer._group_caches[0]
                if cache is None:
                    cache = optimizer._init_group_cache(0, optimizer.param_groups[0])
                if isinstance(cache, dict) and cache["total"] > 0:
                    dev = cache["device"]
                    active_grads = []
                    eligible = True
                    for p in cache["params"]:
                        if not isinstance(p, torch.Tensor):
                            eligible = False
                            break
                        g = p.grad
                        if g is None:
                            continue
                        if g.is_sparse or g.device != dev or g.dtype != torch.float32:
                            eligible = False
                            break
                        active_grads.append(g)
                    if eligible and active_grads:
                        inv_s_dev = inv_scale if inv_scale.device == dev else inv_scale.to(dev)
                        fi_dev = found_inf.clone() if found_inf.device == dev else found_inf.to(dev)
                        optimizer._sync_grad_ptrs(cache)
                        # Re-fetch active grads after potential contiguity normalization in _sync_grad_ptrs
                        active_grads = [p.grad for p in cache["params"] if p.grad is not None]
                        norm_out = cpp.v8_fused_unscale_gradnorm(
                            cache["t_g"], cache["t_sz"], cache["t_ctidx"], cache["t_cbase"],
                            inv_s_dev, fi_dev, cache["n_chunks"]
                        )
                        torch.autograd.graph.increment_version(active_grads)
                        wrefs = tuple(weakref.ref(g) for g in active_grads)
                        ptrs = tuple(g.data_ptr() for g in active_grads)
                        vers = tuple(g._version for g in active_grads)
                        _LAST_FUSED_NORM_CACHE = (wrefs, ptrs, vers, norm_out)
                        return {dev: fi_dev}
            return orig_unscale(self, optimizer, inv_scale, found_inf, allow_fp16)

        torch.amp.GradScaler._unscale_grads_ = fused_unscale_grads
        torch.amp.GradScaler._applio_v8_unscale_installed = True

    if train is not None and hasattr(train, "commons"):
        orig_gn = train.commons.grad_norm

        @functools.wraps(orig_gn)
        def fast_grad_norm(parameters, norm_type=2.0):
            global _LAST_FUSED_NORM_CACHE
            cached = _LAST_FUSED_NORM_CACHE
            _LAST_FUSED_NORM_CACHE = None
            if cached is not None and norm_type == 2.0 and not isinstance(parameters, torch.Tensor):
                wrefs_exp, ptrs_exp, vers_exp, norm_out = cached
                grads = [p.grad for p in parameters if p.grad is not None]
                if (len(grads) == len(ptrs_exp)
                        and all(r() is g for r, g in zip(wrefs_exp, grads))
                        and tuple(g.data_ptr() for g in grads) == ptrs_exp
                        and tuple(g._version for g in grads) == vers_exp):
                    return norm_out
                return orig_gn(grads_or_params_fallback(grads), norm_type)
            return orig_gn(parameters, norm_type)

        def grads_or_params_fallback(grads):
            class _Wrap:
                def __init__(self, g):
                    self.grad = g
            return [_Wrap(g) for g in grads]

        train.commons.grad_norm = fast_grad_norm


# ============================================================================
# 3. Process-Local Observer & Injector (Attached via sitecustomize.py)
# ============================================================================
def install(hooks):
    out = Path(os.environ["APPLIO_HIP_AB_OUTPUT"])
    enable_hip = os.environ.get("APPLIO_DIRECT_HIP", "0") == "1"
    enable_conv = enable_hip and os.environ.get("APPLIO_HIP_CONV", "1") == "1"
    enable_adamw = enable_hip and os.environ.get("APPLIO_HIP_ADAMW", "1") == "1"
    enable_dcache = enable_hip and os.environ.get("APPLIO_HIP_D_CACHE", "1") == "1"
    enable_dbatch16 = enable_dcache and os.environ.get("APPLIO_HIP_D_BATCH16", "0") == "1"
    enable_lin1 = enable_hip and os.environ.get("APPLIO_HIP_LINEAR1", "1") == "1"
    profile_at = int(os.environ.get("APPLIO_PROFILE_AT", "0") or 0)

    cpp_mod = _get_cpp()
    cpp_so_path = Path(cpp_mod.__file__) if cpp_mod is not None and getattr(cpp_mod, "__file__", None) else None
    state = {
        "schema": "applio_direct_hip_ab_run_v62",
        "pid": os.getpid(),
        "enable_hip": enable_hip,
        "enable_conv": enable_conv,
        "enable_implicit": enable_conv and _IMPLICIT_ENV,
        "enable_dw_multir": enable_conv and _DW_MULTIR_ENV,
        "enable_adamw": enable_adamw,
        "enable_dcache": enable_dcache,
        "enable_lin1": enable_lin1,
        "enable_wn_fused": enable_conv and _WN_FUSED,
        "enable_wn_all": enable_conv and _WN_FUSED and _WN_ALL,
        "enable_cast_fused": enable_conv and _CAST_FUSED,
        "enable_cpp_autograd": enable_conv and _CPP_AUTOGRAD,
        "enable_adamw_ziv": enable_adamw and _ADAMW_ZIV,
        "enable_gconv_v8": enable_conv and _GCONV_V8,
        "enable_conv_transpose": enable_conv and _CONV_TRANSPOSE,
        "enable_c32_implicit": enable_conv and _C32_IMPLICIT,
        "enable_dw_v8": enable_conv and _DW_V8,
        "enable_winograd": enable_conv and _WINOGRAD,
        "enable_winograd_q11": enable_conv and _WINOGRAD and _WINOGRAD_Q11,
        "enable_winograd_ureuse": enable_conv and _WINOGRAD_UREUSE,
        "enable_winograd_s3": enable_conv and _WINOGRAD_S3,
        "enable_fused_unscale_norm": enable_adamw and _FUSED_UNSCALE_NORM,
        "cpp_shim_loaded": cpp_mod is not None,
        "hip_so_sha256": hashlib.sha256(SO_PATH.read_bytes()).hexdigest(),
        "cpp_so_sha256": hashlib.sha256(cpp_so_path.read_bytes()).hexdigest() if cpp_so_path and cpp_so_path.exists() else None,
        "hook_py_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cast_fusion_py_sha256": hashlib.sha256((HIP_DIR / "applio_cast_fusion.py").read_bytes()).hexdigest(),
        "gemm_tuning_py_sha256": hashlib.sha256((HIP_DIR / "applio_gemm_tuning.py").read_bytes()).hexdigest(),
        "epochs": [],
        "steps": [],
    }
    pending = []
    current = {"elapsed": None, "initial": False}

    def write_state():
        state["gemm_tuning"] = _gemm_tuning_state() if enable_hip else {"installed": False, "requested": False}
        if enable_hip and os.environ.get("APPLIO_HIP_V9", "0") == "1":
            import v9_weightnorm
            state["v9_weightnorm"] = v9_weightnorm.statistics()
            state["v9_environment"] = {k: v for k, v in os.environ.items() if k.startswith("APPLIO_HIP_V9")}
        if enable_hip and os.environ.get("APPLIO_HIP_V10", "0") == "1":
            import v10_resblock_hook
            state["v10_resblock"] = v10_resblock_hook.statistics()
            state["v10_profile"] = cpp_mod.v10_profile()
            state["v10_cache"] = cpp_mod.v10_cache_stats()
        p = out / "training_state.json"
        tmp = out / "training_state.tmp"
        tmp.write_text(json.dumps(state, indent=2, allow_nan=False))
        tmp.replace(p)
        # Save the observed hash/flags before rejecting any unexpected mutation.
        _assert_gemm_readonly(state["gemm_tuning"])

    orig_install = hooks.install_rdna2

    def on_install(train):
        if enable_hip:
            state["gemm_tuning"] = _install_gemm_tuning(out)
        orig_install(train)
        train_globals = train.run.__globals__
        # Only patch missing model_info.json when explicitly requested by benchmark harness
        fallback_info = os.environ.get("APPLIO_HIP_MODEL_INFO_FALLBACK", "")
        if fallback_info and Path(fallback_info).is_file():
            source_info = Path(fallback_info)
            metadata = json.loads(source_info.read_text())
            train.model_info_path = str(source_info)
            train_globals["model_info_path"] = str(source_info)
            orig_export = train_globals["extract_model"]
            src = inspect.getsource(orig_export)
            old_branch = "        else:\n            dataset_length = None"
            new_branch = (
                "        else:\n"
                "            dataset_length = _hip_metadata.get('total_dataset_duration')\n"
                "            embedder_model = _hip_metadata['embedder_model']\n"
                "            speakers_id = int(hps.model.spk_embed_dim)"
            )
            if src.count(old_branch) == 1:
                ns = dict(orig_export.__globals__)
                ns["_hip_metadata"] = metadata
                patched = src.replace(old_branch, new_branch)
                exec(compile(patched, str(out / "export_patch.py"), "exec"), ns)
                train.extract_model = ns["extract_model"]
                train_globals["extract_model"] = train.extract_model

        if enable_conv:
            install_direct_hip_conv()
        if enable_adamw:
            torch.optim.AdamW = DirectHIPExactAdamW
            if _FUSED_UNSCALE_NORM:
                install_fused_unscale_gradnorm(train)
        if enable_dcache and not bool(getattr(train.config.model, "use_spectral_norm", False)):
            install_d_wn_cache(batch16_d=enable_dbatch16)
        if enable_lin1:
            install_linear1_fix()

        orig_record = train.EpochRecorder.record

        def rec(recorder):
            current["elapsed"] = train.ttime() - recorder.last_time
            return orig_record(recorder)

        train.EpochRecorder.record = rec
        write_state()
        print(
            f"[direct_hip] installed hip={enable_hip} conv={enable_conv} "
            f"adamw={enable_adamw} dcache={enable_dcache} lin1={enable_lin1}",
            flush=True,
        )

    hooks.install_rdna2 = on_install

    orig_step = hooks.after_step

    def on_step(step, scaler, experiment_dir, loss_d=None, loss_g=None,
                grad_d=None, grad_g=None, scale_before=None):
        frame = sys._getframe(1)
        parts = [frame.f_locals[k].detach() for k in ("loss_mel", "loss_fm", "loss_kl", "loss_gen")]
        pending.append((step, [loss_d.detach(), loss_g.detach(), *parts], grad_d, grad_g, scale_before))
        prof = hooks._prof
        orig_step(step, scaler, experiment_dir, loss_d, loss_g, grad_d, grad_g, scale_before)
        if prof is not None and prof is not False and hooks._prof is False:
            rows = []
            for ev in prof.key_averages(group_by_input_shape=True):
                rows.append({
                    "name": ev.key, "count": ev.count, "input_shapes": ev.input_shapes,
                    "cpu_us": ev.cpu_time_total, "self_cpu_us": ev.self_cpu_time_total,
                    "gpu_us": ev.device_time_total, "self_gpu_us": ev.self_device_time_total,
                })
            (out / "profile_rows.json").write_text(json.dumps(rows, indent=2))
            state["profile_saved"] = True

    hooks.after_step = on_step

    orig_epoch = hooks.after_epoch

    def on_epoch(number, scaler):
        orig_epoch(number, scaler)
        final_scale = scaler.get_scale() if scaler is not None else None
        vals = torch.stack([torch.stack(r[1]) for r in pending]).float().cpu().tolist()
        for idx, (row, v) in enumerate(zip(pending, vals)):
            st_num, _, gd, gg, s0 = row
            s1 = pending[idx + 1][4] if idx + 1 < len(pending) else final_scale
            m = dict(zip(("loss_d", "loss_g", "mel", "fm", "kl", "adv"), v))
            m = {k: (x if math.isfinite(x) else None) for k, x in m.items()}
            state["steps"].append({
                "step": st_num, "epoch": number, **m,
                "grad_norm_d": float(gd) if math.isfinite(float(gd)) else None,
                "grad_norm_g": float(gg) if math.isfinite(float(gg)) else None,
                "scale_before": s0, "scale_after": s1,
            })
        new_steps = state["steps"][-len(pending):]
        ep_row = {
            "epoch": number,
            "seconds": current["elapsed"],
            "steps": len(pending),
            "nonfinite_losses": sum(r["loss_d"] is None or r["loss_g"] is None for r in new_steps),
            "d_nonfinite_grads": sum(r["grad_norm_d"] is None for r in new_steps),
            "g_nonfinite_grads": sum(r["grad_norm_g"] is None for r in new_steps),
            "scale_after": final_scale,
            "last_loss_d": new_steps[-1]["loss_d"],
            "last_loss_g": new_steps[-1]["loss_g"],
            "last_mel": new_steps[-1]["mel"],
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        }
        state["epochs"].append(ep_row)
        state["hip_hits"] = dict(_HITS)
        pending.clear()
        write_state()
        print(f"[direct_hip] epoch={number} sec={ep_row['seconds']:.3f}s "
              f"loss_d={ep_row['last_loss_d']:.3f} loss_g={ep_row['last_loss_g']:.3f} "
              f"mel={ep_row['last_mel']:.3f} scale={final_scale} hip_shapes={len(_HITS)}", flush=True)

    hooks.after_epoch = on_epoch
