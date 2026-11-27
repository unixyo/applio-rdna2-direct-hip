#!/usr/bin/env python3
"""Focused v7 fusion contract gate; run serially on the local GPU."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import applio_cast_fusion as V7

DEV = torch.device("cuda:0")


def nrmse(a, b):
    a, b = a.detach().double(), b.detach().double()
    return float(torch.linalg.vector_norm(a-b) / torch.linalg.vector_norm(b).clamp_min(1e-30))


def verify_casts():
    rows = []
    for n in (1, 3, 4, 7, 1023, 1024, 1025, 65539):
        for dtype in (torch.float16, torch.float32):
            # Storage offset intentionally misaligns an otherwise contiguous view.
            x = torch.randn(n+1, device=DEV, dtype=dtype)[1:].requires_grad_(True)
            w = torch.randn(35, device=DEV, dtype=torch.float32).requires_grad_(True)
            b = torch.randn(7, device=DEV, dtype=torch.float32).requires_grad_(True)
            got = V7.cast_conv_inputs(x, w, b)
            expect = tuple(t.half() for t in (x,w,b))
            assert all(torch.equal(a, z) for a,z in zip(got,expect))
            gs = tuple(torch.randn_like(t) for t in got)
            gx = torch.autograd.grad(got, (x,w,b), grad_outputs=gs)
            gr = torch.autograd.grad(expect, (x,w,b), grad_outputs=gs)
            assert all(torch.equal(a,z) for a,z in zip(gx,gr))
            rows.append({"n":n,"dtype":str(dtype),"fwd_bits_exact":True,"bwd_bits_exact":True})
    # Explicit midpoint ties are rare in random floats, but common after a
    # normalized FP32 product; exercise every finite positive Half interval.
    bits = torch.arange(0, 0x7bff, device=DEV, dtype=torch.int32)
    lo = bits.to(torch.int16).view(torch.float16).float()
    hi = (bits+1).to(torch.int16).view(torch.float16).float()
    mids = torch.cat(((lo+hi)*0.5, -(lo+hi)*0.5))
    rounded, _, _ = V7.cast_conv_inputs(mids, torch.ones(4,device=DEV), None)
    assert torch.equal(rounded, mids.half()), "FP16 midpoint ties must be round-to-nearest-even"
    x = torch.randn(2,3,device=DEV).t()
    w = torch.randn(3,4,device=DEV,requires_grad=True)
    xo,wo,bo = V7.cast_conv_inputs(x,w,None)
    assert bo is None and not xo.requires_grad and wo.requires_grad
    assert torch.equal(xo,x.half()) and xo.is_contiguous()
    # D-step boundary proof: 60000+60000 overflows Half but is finite in Float.
    source = torch.ones((32,32,3),device=DEV,requires_grad=True)
    half = source.detach().half()
    setattr(source,V7._SHADOW_ATTR,(half,source._version))
    a = V7.cast_shadow_or_fp16(source)
    b = V7.cast_shadow_or_fp16(source)
    assert a.grad_fn is not b.grad_fn
    grad = torch.autograd.grad((a,b), source, (torch.full_like(a,60000),torch.full_like(b,60000)))[0]
    assert torch.equal(grad,torch.full_like(source,120000))
    # Same proof with batched casts enabled: data can alias, graph nodes cannot.
    a = V7.cast_conv_inputs(torch.ones(1,device=DEV,dtype=torch.float16),source,None)[1]
    b = V7.cast_conv_inputs(torch.ones(1,device=DEV,dtype=torch.float16),source,None)[1]
    assert a.grad_fn is not b.grad_fn
    grad = torch.autograd.grad((a,b), source, (torch.full_like(a,60000),torch.full_like(b,60000)))[0]
    assert torch.equal(grad,torch.full_like(source,120000))
    return {"cases":rows,"all_finite_fp16_midpoint_ties":True,
            "noncontiguous_input":True,"non_grad_outputs_preserved":True,
            "independent_real_fake_casts":True,"fp32_real_fake_accumulation":True}


def verify_wn():
    rows=[]
    shapes=((32,32,3),(32,32,11),(64,64,7),(128,128,3),(128,128,11),
            (256,256,7),(192,192,5),(1024,512,5,1),(1024,1024,5,1))
    for shape in shapes:
        v=torch.randn(shape,device=DEV,requires_grad=True)
        g=(v.detach().flatten(1).norm(dim=1)*torch.randn(shape[0],device=DEV)).reshape(
            (shape[0],)+(1,)*(len(shape)-1)).requires_grad_(True)
        native=torch._weight_norm(v,g,0)
        fused=V7.weight_norm_shadow(v,g)
        shadow=V7._shadow(fused)
        assert shadow is not None and not shadow.requires_grad
        assert torch.equal(shadow,fused.half()), "half shadow must round the actual FP32 output"
        fwd=nrmse(fused,native)
        assert fwd <= 1e-6, (shape,fwd)
        grad=torch.randn_like(native)
        gn=torch.autograd.grad(native,(v,g),grad)
        gf=torch.autograd.grad(fused,(v,g),grad)
        errors=[nrmse(a,b) for a,b in zip(gf,gn)]
        assert max(errors) <= 2e-6,(shape,errors)
        rows.append({"shape":shape,"fp32_fwd_nrmse":fwd,"dv_nrmse":errors[0],
                     "dg_nrmse":errors[1],"shadow_rounding_bits_exact":True})
    return rows


def verify_integrated_casts():
    import applio_hip_hook as H
    old_flag = H._CAST_FUSED
    rows = []
    specs = [
        ("k1", (4,64,32), (64,64,1)),
        ("conv1d", (4,32,64), (32,32,3)),
        ("gconv1d", (4,16,64), (64,4,41)),
        ("conv2d", (4,32,32,3), (64,32,5,1)),
    ]

    def apply(name, x, w, b):
        if name == "k1":
            return H._FastConv1dK1.apply(x,w,b)
        if name == "conv1d":
            return H._HybridConv1d.apply(x,w,b,1,1,1,
                {"fwd":"hip","dx":"hip","dw":"hip","split_t":1},None)
        if name == "gconv1d":
            return H._HybridGConv1d.apply(x,w,b,4,20,4,
                {"fwd":"hip","dx":"hip","dw":"hip","split_t":1})
        return H._HybridConv2dKx1.apply(x,w,b,3,2,
            {"fwd":"hip","dx":"hip","dw":"hip","split_n":2},None)

    try:
        for name,xshape,wshape in specs:
            for need_x in (False, True):
                x=torch.randn(xshape,device=DEV,requires_grad=need_x)
                w=(torch.randn(wshape,device=DEV)*0.05).requires_grad_(True)
                b=torch.randn(wshape[0],device=DEV,requires_grad=True)
                inputs=(x,w,b) if need_x else (w,b)
                H._CAST_FUSED=False
                native=apply(name,x.half(),w.half(),b.half())
                grad=torch.randn_like(native)*0.01
                gn=torch.autograd.grad(native,inputs,grad)
                H._CAST_FUSED=True
                fused=apply(name,x,w,b)
                gf=torch.autograd.grad(fused,inputs,grad)
                assert torch.equal(fused,native),(name,"fwd")
                assert all(torch.equal(a,z) for a,z in zip(gf,gn)),(name,"bwd")
                assert all(a.dtype==torch.float32 for a in gf)
                rows.append({"op":name,"need_x":need_x,"fwd_bits_exact":True,
                             "backward_fp32_cast_bits_exact":True})
    finally:
        H._CAST_FUSED=old_flag
    return rows


def event_ms(fn,warmup=10,reps=30):
    with torch.no_grad():
        for _ in range(warmup): fn()
        torch.cuda.synchronize()
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps): fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)/reps


def microbench():
    rows=[]
    for shape in ((32,32,11),(64,64,7),(128,128,11),(256,256,7),
                  (1024,512,5,1),(1024,1024,5,1)):
        v=torch.randn(shape,device=DEV)
        g=v.flatten(1).norm(dim=1).reshape((shape[0],)+(1,)*(len(shape)-1))
        native=lambda: torch._weight_norm(v,g,0).half()
        fused=lambda: V7.cast_shadow_or_fp16(V7.weight_norm_shadow(v,g))
        rows.append({"op":"weight_norm_and_cast","shape":shape,
                     "native_ms":event_ms(native),"fused_ms":event_ms(fused)})
    for shape in ((8,32,12800),(8,128,3200),(8,192,320)):
        x=torch.randn(shape,device=DEV,dtype=torch.float16)
        w=torch.randn((shape[1],shape[1],7),device=DEV)
        b=torch.randn(shape[1],device=DEV)
        native=lambda: (x,w.half(),b.half())
        fused=lambda: V7.cast_conv_inputs(x,w,b)
        rows.append({"op":"conv_input_casts","shape":shape,
                     "native_ms":event_ms(native),"fused_ms":event_ms(fused)})
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--microbench",action="store_true")
    p.add_argument("--output",default=str(ROOT/"results"/"v7_fusion_verification.json"))
    args=p.parse_args()
    torch.manual_seed(20261127)
    report={"schema":"applio_v7_fusion_verification","casts":verify_casts(),"wn":verify_wn(),
            "integrated_conv_casts":verify_integrated_casts()}
    if args.microbench: report["microbench"]=microbench()
    report["passed"]=True
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__": main()
