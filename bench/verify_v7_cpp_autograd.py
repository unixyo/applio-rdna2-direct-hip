#!/usr/bin/env python3
"""Exact first-order parity and optional microbench for the C++ Conv autograd path.

Run only when the local GPU queue is idle. This test does not modify applio-lab.
"""
from __future__ import annotations
import argparse
import contextlib
import json
from pathlib import Path
import statistics
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import applio_hip_hook as H
import applio_cast_fusion as V7

DEV = torch.device("cuda:0")
CASES = [
    dict(name="k1", kind=0, x=(4,64,32), w=(64,64,1), S=1,D=1,P=0,G=1),
    dict(name="c1_hip", kind=1, x=(4,32,64), w=(32,32,3), S=1,D=1,P=1,G=1,
         plan=dict(fwd="hip",dx="hip",dw="hip",split_t=2)),
    dict(name="c1_bgemm", kind=1, x=(4,128,64), w=(128,128,7), S=1,D=1,P=3,G=1,
         plan=dict(fwd="bgemm",dx="bgemm",dw="bgemm",split_t=1)),
    dict(name="c1_native", kind=1, x=(4,1,64), w=(16,1,15), S=1,D=1,P=7,G=1,
         plan=dict(fwd="nat",dx="nat",dw="hip",split_t=16)),
    dict(name="g1_hip", kind=3, x=(4,16,64), w=(64,4,41), S=4,D=1,P=20,G=4,
         plan=dict(fwd="hip",dx="hip",dw="hip",split_t=2)),
    dict(name="g1_native_dw", kind=3, x=(4,64,64), w=(256,4,41), S=4,D=1,P=20,G=16,
         plan=dict(fwd="nat",dx="hip",dw="nat",split_t=2)),
    dict(name="c2_hip", kind=2, x=(4,32,32,3), w=(64,32,5,1), S=3,D=1,P=2,G=1,
         plan=dict(fwd="hip",dx="hip",dw="hip",split_n=2)),
    dict(name="c2_bgemm", kind=2, x=(4,128,16,3), w=(512,128,5,1), S=3,D=1,P=2,G=1,
         plan=dict(fwd="bgemm",dx="bgemm",dw="bgemm",split_n=1)),
    dict(name="c2_native", kind=2, x=(4,32,16,3), w=(64,32,5,1), S=3,D=1,P=2,G=1,
         plan=dict(fwd="nat",dx="nat",dw="nat",split_n=2)),
]


@contextlib.contextmanager
def settings(fused, cache=False):
    old = H._CAST_FUSED, H._WN_FUSED, H._FP16_W_CACHE
    H._CAST_FUSED, H._WN_FUSED = fused, True
    H._FP16_W_CACHE = {} if cache else None
    try:
        yield
    finally:
        H._CAST_FUSED, H._WN_FUSED, H._FP16_W_CACHE = old


def call(case, x, w, b, cpp):
    kind, S, D, P, G = (case[k] for k in ("kind","S","D","P","G"))
    plan = case.get("plan")
    if cpp:
        return H._cpp_conv_apply(kind,x,w,b,S=S,D=D,P=P,G=G,plan=plan)
    cast = H._cast_conv_inputs(x,w,b)
    if kind == 0:
        return H._FastConv1dK1.apply(*cast)
    if kind == 1:
        return H._HybridConv1d.apply(*cast,S,D,P,plan,None)
    if kind == 2:
        return H._HybridConv2dKx1.apply(*cast,S,P,plan,None)
    return H._HybridGConv1d.apply(*cast,S,P,G,plan)


def exact(a, b, label):
    assert a.dtype == b.dtype and a.shape == b.shape, label
    assert bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all()), label + ": nonfinite"
    if not torch.equal(a,b):
        delta = (a.detach().float()-b.detach().float()).abs()
        raise AssertionError(f"{label}: mismatches={int((a!=b).sum())}, max_abs={float(delta.max())}")


def verify_case(case, dtype, needs, fused, bias=True, shadow=False, noncontiguous=False):
    torch.manual_seed(721)
    bx = torch.randn(case["x"],device=DEV,dtype=dtype)*0.125
    bw = torch.randn(case["w"],device=DEV,dtype=dtype)*0.125
    bb = torch.randn(case["w"][0],device=DEV,dtype=dtype)*0.125 if bias else None
    if noncontiguous:
        bx = bx.transpose(1,2).contiguous().transpose(1,2)
    outputs, gradients, nodes = [], [], []
    dy = None
    for cpp in (False,True):
        x = bx.detach().clone().requires_grad_(needs[0])
        w = bw.detach().clone().requires_grad_(needs[1])
        b = bb.detach().clone().requires_grad_(needs[2]) if bias else None
        if shadow:
            assert dtype == torch.float32
            setattr(w,V7._SHADOW_ATTR,(w.detach().half(),w._version))
        with settings(fused):
            y = call(case,x,w,b,cpp)
            nodes.append(type(y.grad_fn).__name__)
            if dy is None:
                dy = torch.randn_like(y)*0.125
            sources = [t for t in (x,w,b) if t is not None and t.requires_grad]
            gradients.append(torch.autograd.grad(y,sources,dy))
        outputs.append(y.detach())
    exact(outputs[0],outputs[1],case["name"]+"/output")
    for i,(a,b) in enumerate(zip(*gradients)):
        exact(a,b,case["name"]+f"/grad{i}")
    assert "CppFunction" in nodes[1], nodes
    return dict(case=case["name"],dtype=str(dtype),needs=needs,fused_cast=fused,
                bias=bias,shadow=shadow,noncontiguous=noncontiguous,
                output_exact=True,grads_exact=True,cpp_node=nodes[1])


def verify_real_fake_boundary():
    # Each Conv produces finite Half dW=60000, but a shared Half graph edge
    # would overflow while adding real+fake. Both must return FP32 120000.
    records = []
    case = dict(CASES[0],x=(1,64,1))
    for fused in (False,True):
        for cpp in (False,True):
            x = torch.ones(case["x"],device=DEV,dtype=torch.float16)
            w = torch.ones(case["w"],device=DEV,requires_grad=True)
            b = torch.ones(64,device=DEV,requires_grad=True)
            setattr(w,V7._SHADOW_ATTR,(w.detach().half(),w._version))
            with settings(fused):
                real = call(case,x,w,b,cpp)
                fake = call(case,x,w,b,cpp)
                assert real.grad_fn is not fake.grad_fn
                grads = torch.autograd.grad((real,fake),(w,b),
                    (torch.full_like(real,60000),torch.full_like(fake,60000)))
            for t in grads:
                exact(t,torch.full_like(t,120000),"real+fake FP32 accumulation")
            records.append(dict(fused_cast=fused,cpp=cpp,weight_and_bias_grad=120000))
    return records


def verify_weight_norm_graph():
    # Sharing a normalized FP32 node is legal; sharing its Half cast edge is not.
    case = dict(CASES[1],w=(32,32,3))
    torch.manual_seed(932)
    v0 = torch.randn(case["w"],device=DEV)*0.05
    g0 = v0.flatten(1).norm(dim=1).reshape(-1,1,1)
    xs = [torch.randn(case["x"],device=DEV,dtype=torch.float16)*0.05 for _ in range(2)]
    reference = None
    for cpp in (False,True):
        v = v0.detach().clone().requires_grad_()
        g = g0.detach().clone().requires_grad_()
        w = V7.weight_norm_shadow(v,g)
        with settings(True):
            ys = [call(case,x,w,None,cpp) for x in xs]
            grads = torch.autograd.grad(ys,(v,g),[torch.full_like(y,0.03125) for y in ys])
        if reference is None:
            reference = (ys,grads)
        else:
            for i,(a,b) in enumerate(zip(reference[0],ys)):
                exact(a,b,f"shared WN output{i}")
            for i,(a,b) in enumerate(zip(reference[1],grads)):
                exact(a,b,f"shared WN grad{i}")
    return dict(shared_fp32_wn=True,independent_half_grad_boundaries=True,grads_exact=True)


def verify_g_cache():
    case = CASES[7]
    torch.manual_seed(962)
    w = torch.randn(case["w"],device=DEV)*0.05
    b = torch.randn(case["w"][0],device=DEV)*0.05
    bx = torch.randn(case["x"],device=DEV,dtype=torch.float32)*0.05
    result = []
    for cpp in (False,True):
        x = bx.detach().clone().requires_grad_()
        with settings(True,cache=True):
            # First use fills the same cache; second use must retain its storage.
            a = call(case,x,w,b,cpp)
            cached_w = H._FP16_W_CACHE[id(w)][1]
            z = call(case,x,w,b,cpp)
            assert H._FP16_W_CACHE[id(w)][1] is cached_w
            dx = torch.autograd.grad((a,z),x,(torch.full_like(a,.05),torch.full_like(z,.05)))[0]
            result.append((a.detach(),z.detach(),dx))
    for i,(a,b) in enumerate(zip(*result)):
        exact(a,b,f"G cache output/grad{i}")
    return dict(cache_storage_reused=True,outputs_exact=True,input_grad_exact=True)


def microbench(repeats):
    rows = []
    for case in (CASES[0],CASES[3],CASES[6],CASES[7]):
        x = (torch.randn(case["x"],device=DEV)*.05).requires_grad_()
        w = (torch.randn(case["w"],device=DEV)*.05).requires_grad_()
        b = (torch.randn(case["w"][0],device=DEV)*.05).requires_grad_()
        timing = {}
        with settings(True):
            dy = torch.ones_like(call(case,x,w,b,False))*.01
            for cpp in (False,True):
                def run():
                    y = call(case,x,w,b,cpp)
                    torch.autograd.grad(y,(x,w,b),dy)
                for _ in range(8):
                    run()
                samples = []
                for _ in range(3):
                    torch.cuda.synchronize()
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start = time.perf_counter()
                    begin.record()
                    for _ in range(repeats):
                        run()
                    end.record()
                    end.synchronize()
                    samples.append(((time.perf_counter()-start)*1000/repeats,
                                    begin.elapsed_time(end)/repeats))
                timing["cpp" if cpp else "python"] = dict(
                    host_wall_ms=statistics.median(t[0] for t in samples),
                    event_ms=statistics.median(t[1] for t in samples))
        rows.append(dict(case=case["name"],**timing))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--microbench",action="store_true")
    ap.add_argument("--repeats",type=int,default=80)
    ap.add_argument("--output",type=Path,default=ROOT/"results/v7_cpp_autograd_verification.json")
    args = ap.parse_args()
    assert H._get_cpp() is not None and hasattr(H._get_cpp(),"v7_conv_autograd"), "Rebuild first"
    assert H._cpp_autograd_eligible(dict(fwd="nat",dx="hip",dw="bgemm"))
    for key in ("fwd","dx","dw"):
        for legacy in ("v08","v10"):
            p = dict(fwd="hip",dx="hip",dw="hip")
            p[key] = legacy
            assert not H._cpp_autograd_eligible(p)
    rows = []
    for case in CASES:
        for fused in (False,True):
            for needs in ((False,True,True),(True,True,True),(True,False,False)):
                rows.append(verify_case(case,torch.float32,needs,fused))
        rows.append(verify_case(case,torch.float16,(True,True,False),True,bias=False))
    rows.append(verify_case(CASES[1],torch.float32,(True,True,True),True,shadow=True,noncontiguous=True))
    result = dict(status="pass",conv_cases=rows,real_fake=verify_real_fake_boundary(),
                  weight_norm=verify_weight_norm_graph(),g_cache=verify_g_cache())
    if args.microbench:
        result["microbench"] = microbench(args.repeats)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(dict(status="pass",case_count=len(rows),real_fake=result["real_fake"],
                         weight_norm=result["weight_norm"],g_cache=result["g_cache"],
                         microbench=result.get("microbench",[]),output=str(args.output)),indent=2))


if __name__ == "__main__":
    main()
