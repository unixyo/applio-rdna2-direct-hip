"""Opt-in descriptor-batched WeightNorm with invocation-scoped FP32 outputs.

The existing Conv Functions still round each call's dW to Half and widen it
before real/fake accumulation. This module changes only the scheduling of
independent WeightNorm rows, preserving the v8 row arithmetic and zero-norm rule.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import functools
import os

import torch

_ENABLED = (os.environ.get("APPLIO_HIP_V9", "0") == "1" and
            os.environ.get("APPLIO_HIP_V9_WN_BATCH", "0") == "1")
_CACHE = ContextVar("applio_v9_weightnorm_cache", default=None)
_SHADOW = "_applio_v7_half_shadow"
_STATS = {"scopes": 0, "tensors": 0, "hits": 0, "fallbacks": 0}


def _cpp():
    import applio_hip_cpp
    return applio_hip_cpp


class _BatchedWeightNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, only_half, *vg):
        count = len(vg) // 2
        vs = list(vg[0::2])
        gs = list(vg[1::2])
        ws, hs, ns = _cpp().v9_weightnorm_forward(vs, gs, only_half, True)
        ctx.count = count
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*(vs + gs + ns))
        fixed = list(hs)
        fixed.extend(w for w, v, g in zip(ws, vs, gs)
                     if not v.requires_grad and not g.requires_grad)
        ctx.mark_non_differentiable(*fixed)
        return tuple(ws + hs)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grad_outputs):
        n = ctx.count
        values = ctx.saved_tensors
        vs, gs, ns = list(values[:n]), list(values[n:2*n]), list(values[2*n:3*n])
        grad_ws = [g.contiguous() if g is not None else None for g in grad_outputs[:n]]
        nv = [bool(ctx.needs_input_grad[1 + 2*i]) for i in range(n)]
        ng = [bool(ctx.needs_input_grad[2 + 2*i]) for i in range(n)]
        gvs, ggs = _cpp().v9_weightnorm_backward(grad_ws, vs, gs, ns, nv, ng)
        result = [None]
        for i in range(n):
            result.extend((gvs[i] if nv[i] else None, ggs[i] if ng[i] else None))
        return tuple(result)


def batch_weight_norm(vs, gs, only_half=None):
    """Return individual normalized weights, each with a detached Half shadow."""
    if only_half is None:
        only_half = [False] * len(vs)
    if not vs:
        return []
    if torch.is_grad_enabled() and any(v.requires_grad or g.requires_grad for v, g in zip(vs, gs)):
        values = _BatchedWeightNorm.apply(only_half, *(t for pair in zip(vs, gs) for t in pair))
        ws, hs = values[:len(vs)], values[len(vs):]
    else:
        ws, hs, _ = _cpp().v9_weightnorm_forward(list(vs), list(gs), only_half, False)
    for w, h in zip(ws, hs):
        if w.dtype == torch.float32:
            setattr(w, _SHADOW, (h, w._version))
    return list(ws)


def _eligible(v, g):
    return (v.is_cuda and v.dtype == g.dtype == torch.float32 and
            v.device == g.device and v.ndim >= 2 and 1 <= v.size(0) <= 65535 and
            v.numel() >= 4 and g.ndim == v.ndim and g.size(0) == v.size(0) and
            g.numel() == v.size(0) and v.is_contiguous() and g.is_contiguous())


@contextmanager
def batch_scope(module):
    """Precompute eligible WeightNorms for precisely this model invocation.

    Enter this BEFORE parametrizations.cached(), and after the existing MPD
    frozen-step cache is established. A user-owned outer cached() scope always
    retains its existing semantics through fallback.
    """
    import torch.nn.utils.parametrize as parametrize
    if (not _ENABLED or _CACHE.get() is not None or
            torch.is_inference_mode_enabled() or
            not torch.is_autocast_enabled("cuda") or
            torch.get_autocast_dtype("cuda") != torch.float16 or
            getattr(parametrize, "_cache_enabled", 0)):
        yield
        return
    from torch.nn.utils.parametrizations import _WeightNorm
    from applio_cast_fusion import _is_gstep_frozen_mpd_direct_shape
    pairs, seen = [], set()
    for child in module.modules():
        if getattr(child, "checkpointing", False):
            yield
            return
        params = getattr(child, "parametrizations", None)
        if params is None or "weight" not in params:
            continue
        chain = params["weight"]
        # Stacked parametrizations, other dimensions, and arbitrary hooks retain
        # their existing evaluation order and are never precomputed here.
        if len(chain) != 1 or not isinstance(chain[0], _WeightNorm) or chain[0].dim != 0:
            continue
        v, g = chain.original1, chain.original0
        key = (id(v), id(g))
        if key not in seen and _eligible(v, g):
            seen.add(key)
            pairs.append((v, g))
    if len(pairs) < 2 or any(v.device != pairs[0][0].device for v, _ in pairs):
        yield
        return
    vs, gs = zip(*pairs)
    half_only = [not g.requires_grad and _is_gstep_frozen_mpd_direct_shape(v)
                 for v, g in pairs]
    ws = batch_weight_norm(vs, gs, half_only)
    cache = {(id(v), id(g)): (v, g, v._version, g._version,
                              v.requires_grad, g.requires_grad, w)
             for (v, g), w in zip(pairs, ws)}
    token = _CACHE.set(cache)
    _STATS["scopes"] += 1
    _STATS["tensors"] += len(ws)
    try:
        yield
    finally:
        _CACHE.reset(token)


def statistics():
    return dict(_STATS)


def install():
    """Install lookup + Synthesizer.forward wrapper; MPD scope is explicit."""
    if not _ENABLED:
        return {"installed": False, "reason": "APPLIO_HIP_V9_WN_BATCH is off"}
    from torch.nn.utils.parametrizations import _WeightNorm
    import applio_cast_fusion
    applio_cast_fusion.install_weight_norm_shadow()
    if not getattr(_WeightNorm, "_applio_v9_batch_installed", False):
        previous = _WeightNorm.forward

        @functools.wraps(previous)
        def forward(self, weight_g, weight_v):
            cache = _CACHE.get()
            if cache is not None and self.dim == 0:
                item = cache.get((id(weight_v), id(weight_g)))
                if (item is not None and item[0] is weight_v and item[1] is weight_g and
                        item[2] == weight_v._version and item[3] == weight_g._version and
                        item[4] == weight_v.requires_grad and item[5] == weight_g.requires_grad):
                    _STATS["hits"] += 1
                    return item[6]
                _STATS["fallbacks"] += 1
            return previous(self, weight_g, weight_v)

        _WeightNorm.forward = forward
        _WeightNorm._applio_v9_batch_installed = True

    from rvc.lib.algorithm.synthesizers import Synthesizer
    if not getattr(Synthesizer, "_applio_v9_wn_batch_installed", False):
        previous_forward = Synthesizer.forward

        @functools.wraps(previous_forward)
        def forward(self, *args, **kwargs):
            with batch_scope(self):
                return previous_forward(self, *args, **kwargs)

        Synthesizer.forward = forward
        Synthesizer._applio_v9_wn_batch_installed = True
    return {"installed": True, "scope": "Synthesizer.forward; explicit MPD scope"}
