"""Process-local v10 ResBlock hook. Legacy forward remains the fallback."""
from __future__ import annotations
import os
import weakref
import torch
_STATS={"calls":0,"pairs":0,"fallbacks":0,"normalized_inference_weights":0,"frozen_weight_hits":0,"frozen_weight_misses":0}
_INSTALLED=False

def statistics():
    return dict(_STATS)

def _normal_weight(module,w):
    # Do not replace Parameter identity or promise immutable versionless storage.
    # Versionless source parameters use a per-call ordinary copy (uncached);
    # normal post-remove_weight_norm parameters retain versioned U caching.
    if torch.is_inference(w):
        with torch.inference_mode(False), torch.no_grad():
            w=w.detach().clone()
        _STATS["normalized_inference_weights"]+=1
    return w

def _cached_weight(module):
    # Cached eval values cannot survive a training/grad-mode access: raw HIP
    # optimizer writes need not advance TensorImpl version counters.
    if module.training or torch.is_grad_enabled():
        if hasattr(module,"_applio_v10_eval_weight"):
            delattr(module,"_applio_v10_eval_weight")
        return module.weight

    # Cache only an ordinary weight or the known torch WeightNorm transform.
    # A custom transform may depend on buffers, mutable attributes, or external
    # state that parameter versions cannot describe; evaluate it on every call.
    structure=()
    structure_refs=()
    plist=getattr(module,"parametrizations",None)
    if plist is not None and "weight" in plist:
        entries=plist.weight
        from torch.nn.utils.parametrizations import _WeightNorm
        if len(entries)!=1 or type(entries[0]) is not _WeightNorm:
            if hasattr(module,"_applio_v10_eval_weight"):
                delattr(module,"_applio_v10_eval_weight")
            return _normal_weight(module,module.weight)
        structure_refs=(plist,entries,entries[0])
        structure=(type(entries[0]),entries[0].dim)

    params=tuple(module.parameters())
    if any(torch.is_inference(p) for p in params):
        if hasattr(module,"_applio_v10_eval_weight"):
            delattr(module,"_applio_v10_eval_weight")
        return _normal_weight(module,module.weight)
    metadata=(structure,tuple(
        (p._version,p.data_ptr(),p.storage_offset(),p.dtype,p.device,
         tuple(p.shape),tuple(p.stride())) for p in params))
    identity=params+structure_refs
    cache=getattr(module,"_applio_v10_eval_weight",None)
    if cache is not None:
        refs,key,w=cache
        if key==metadata and len(refs)==len(identity) and all(r() is p for r,p in zip(refs,identity)):
            _STATS["frozen_weight_hits"]+=1
            return w

    # Preserve parametrizations and Parameter identities. Disabling inference
    # mode for this known transform yields a versioned output for C++ U reuse.
    with torch.inference_mode(False),torch.no_grad():
        w=_normal_weight(module,module.weight)
        if isinstance(w,torch.nn.Parameter):
            # Keep eval-only shadow attributes off the original Parameter.
            # The detached view shares its storage/version, while discarding
            # this cache on training also discards the associated Half shadow.
            # Raw optimizer writes may not increment the Parameter version.
            w=w.detach()
        if w.dtype == torch.float32 and getattr(w,"_applio_v7_half_shadow",None) is None:
            w._applio_v7_half_shadow=(w.detach().half(),w._version)
    module._applio_v10_eval_weight=(tuple(weakref.ref(p) for p in identity),metadata,w)
    _STATS["frozen_weight_misses"]+=1
    return w

def install_v10_resblock():
    global _INSTALLED
    if _INSTALLED or os.environ.get("APPLIO_HIP_V10","0")!="1":
        return
    if os.environ.get("APPLIO_HIP_V10_RESBLOCK","1")!="1":
        return
    import applio_hip_hook as hip
    from rvc.lib.algorithm.residuals import ResBlock
    old=ResBlock.forward
    def forward(self,x,x_mask=None):
        if (x_mask is not None or x.device.type!="cuda" or x.ndim!=3
            or x.dtype!=torch.float16 or not x.is_contiguous()
            or not 1<=x.shape[0]<=16 or x.shape[1] not in (32,64,128,256)
            or x.shape[2]<=0 or not hip._is_gfx1030(x.device.index)
            or len(self.convs1)!=len(self.convs2) or not 1<=len(self.convs1)<=3):
            _STATS["fallbacks"]+=1
            return old(self,x,x_mask)
        tensors=[x];shadows=[];config=[]
        for c1,c2 in zip(self.convs1,self.convs2):
            for c in (c1,c2):
                # Do not bypass user module hooks or a changed convolution contract.
                if (type(c).forward is not torch.nn.Conv1d.forward or
                    c._forward_hooks or c._forward_pre_hooks or c._backward_hooks
                    or c.groups!=1 or c.stride!=(1,) or c.padding_mode!="zeros"
                    or c.in_channels!=x.shape[1] or c.out_channels!=x.shape[1]
                    or c.kernel_size[0] not in (3,7,11) or c.dilation[0] not in (1,3,5)
                    or c.padding!=(c.dilation[0]*(c.kernel_size[0]-1)//2,) or c.bias is None):
                    _STATS["fallbacks"]+=1
                    return old(self,x,x_mask)
                w=_cached_weight(c);b=c.bias
                if not hip._amp_dtypes_ok(x,w,b) or not w.is_contiguous() or not b.is_contiguous():
                    _STATS["fallbacks"]+=1
                    return old(self,x,x_mask)
                D=c.dilation[0];K=c.kernel_size[0];P=c.padding[0]
                plan=hip._select_conv1d_plan(x.shape[0],x.shape[1],x.shape[1],x.shape[2],K,1,D,P,None)
                if plan is None:
                    plan={"fwd":"nat","dx":"nat","dw":"nat","split_t":1}
                modes={"bgemm":1,"hip":2,"nat":3}
                tensors.extend((w,b))
                shadows.append(hip._get_cast_fusion()._shadow(w) if w.dtype==torch.float32 and hip._WN_FUSED else None)
                config.extend((D,modes.get(plan["fwd"],2),modes.get(plan["dx"],2),modes.get(plan["dw"],2),plan["split_t"]))
        y=hip._get_cpp().v10_resblock(tensors,shadows,config,
            inference=(not self.training and not torch.is_grad_enabled()))
        _STATS["calls"]+=1;_STATS["pairs"]+=len(self.convs1)
        return y
    forward._v10_original=old
    ResBlock.forward=forward
    _INSTALLED=True
