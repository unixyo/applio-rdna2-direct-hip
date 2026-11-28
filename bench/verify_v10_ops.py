#!/usr/bin/env python3
"""Frozen-build v10 numerical gates, each group in an isolated GPU process.

Run this CPU coordinator through v10_guarded_job.py. Conv and ResBlock are
accepted by unrounded NRMSE <= 0.002; only ExactAdamW retains raw-byte exactness.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

from v10_harness_common import (
    REPO_DIR, SRC_DIR, frozen_artifacts, gpu_idle_gate, inside_repo,
    isolated_environment, preset_environment,
)

APP = Path(os.environ.get("APPLIO_DIR", str(REPO_DIR / "runtime/applio")))
GROUPS = ("conv45", "ragged_autograd", "resblock", "shapes", "cache", "adamw", "mpd")
WORKERS = GROUPS + ("resblock_reference",)


def _suite(require_v10=True):
    # Legacy helpers are imported as workers so their coordinator preset code
    # cannot silently replace v10 by v9. No source file is rewritten.
    old_argv = sys.argv[:]
    sys.argv = [str(Path(__file__)), "--mpd-worker", "v10"]
    try:
        import verify_v8_ops_and_wav as suite
    finally:
        sys.argv = old_argv
    assert os.environ.get("APPLIO_HIP_V10") == ("1" if require_v10 else "0")
    return suite


def _check_errors(errors, case):
    if not all(math.isfinite(v) and v <= 0.002 for v in errors.values()):
        raise AssertionError({"case": case, "nrmse": errors, "limit": 0.002})


def _conv45(s, cases=None, seed=10045, require_hits=False):
    torch, F, H = s.torch, s.F, s.H
    torch.manual_seed(seed)
    H.install_direct_hip_conv()
    if cases is None:
        cases = [(8, c, t, k, d)
                 for c, t in ((256, 320), (128, 3200), (64, 6400), (32, 12800))
                 for k in (3, 7, 11) for d in (1, 3, 5)]
        cases += [(2, 64, 257, k, d) for k in (3, 7, 11) for d in (1, 3, 5)]
    rows = []
    for B, C, T, K, D in cases:
        P = D * ((K - 1) // 2)
        x = (torch.randn(B, C, T, device=s.DEV) * 0.2).half().float().requires_grad_()
        module = torch.nn.Conv1d(C, C, K, padding=P, dilation=D, device=s.DEV)
        with torch.no_grad():
            module.weight.copy_(module.weight.half().float())
            module.bias.copy_(module.bias.half().float())
        dy = (torch.randn(B, C, T, device=s.DEV) * 0.1).half()
        ref = F.conv1d(x.detach(), module.weight.detach(), module.bias.detach(),
                       padding=P, dilation=D)
        dx, dw, _ = torch.ops.aten.convolution_backward.default(
            dy.float(), x.detach(), module.weight.detach(), None,
            [1], [P], [D], False, [0], 1, [True, True, False])
        db = dy.float().sum((0, 2))
        before = dict(H._HITS)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = module(x)
        out.backward(dy)
        errors = dict(fwd=s.nrmse(out, ref), dx=s.nrmse(x.grad, dx),
                      dw=s.nrmse(module.weight.grad, dw), db=s.nrmse(module.bias.grad, db))
        _check_errors(errors, [B, C, T, K, D])
        rows.append({"shape": [B, C, T, K, D], "nrmse_raw": errors,
                     "hip_hits": {k: v - before.get(k, 0) for k, v in H._HITS.items()}})
        if require_hits:
            hits=sum(rows[-1]["hip_hits"].values())
            assert hits>0, ("ragged case silently fell back to native",B,C,T,K,D)
            rows[-1]["active_hip_hits"]=hits
            rows[-1]["coset_fwd_selected"]=bool(s.C.v10_coset_selected(B,C,T,K,D,False))
            rows[-1]["coset_dx_selected"]=bool(s.C.v10_coset_selected(B,C,T,K,D,True))
        print("conv", rows[-1], flush=True)
        del x, module, dy, ref, dx, dw, db, out
    return {"cases": rows, "case_count": len(rows), "limit": 0.002,
            "max_nrmse_raw": max(v for r in rows for v in r["nrmse_raw"].values()), "pass": True}


def _ragged_autograd(s):
    # Latin-square mapping covers every K x D pair and gives every profile
    # each kernel and each dilation, while preserving the signed-off conv45.
    profiles=((4,128,3203),(8,128,3211),(8,64,6403))
    cases=[profiles[(ki+di)%3]+(K,D)
           for ki,K in enumerate((3,7,11)) for di,D in enumerate((1,3,5))]
    report=_conv45(s,cases=cases,seed=10209,require_hits=True)
    assert any(r["coset_fwd_selected"] for r in report["cases"]), "No ragged coset forward ran"
    assert any(r["coset_dx_selected"] for r in report["cases"]), "No ragged coset backward ran"
    report["scope"]="9 active HIP autograd cases; FP32 fwd/dx/dw/db <= 0.002; all K x D pairs"
    report["all_active_hip"]=True
    return report


def _reference_block(F, tensors, dilations):
    x = tensors[0]
    for i, d in enumerate(dilations):
        w1, b1, w2, b2 = tensors[1 + 4*i:5 + 4*i]
        residual = x
        x = F.conv1d(F.leaky_relu(x, 0.1), w1, b1,
                     padding=d * ((w1.shape[-1] - 1) // 2), dilation=d)
        x = F.conv1d(F.leaky_relu(x, 0.1), w2, b2,
                     padding=(w2.shape[-1] - 1) // 2) + residual
    return x


def _block_cases():
    return ([(8,c,t,k) for c,t in ((256,320),(128,3200),(64,6400),(32,12800))
             for k in (3,7,11)] +
            [(b,c,257+c//32,k) for b,c,k in ((4,64,3),(8,32,7),(4,128,11))])


def _block_data(s,shape):
    torch=s.torch
    B,C,T,K=shape
    x=(torch.randn(B,C,T,device=s.DEV)*0.2).half()
    x.flatten()[:4]=torch.tensor([0.0,-0.0,2**-14,-2**-14],device=s.DEV,dtype=torch.float16)
    tensors=[x.detach().requires_grad_()]
    for _ in range(6):
        w=(torch.randn(C,C,K,device=s.DEV)/math.sqrt(C*K)*0.3).half().float().requires_grad_()
        b=(torch.randn(C,device=s.DEV)*0.02).half().float().requires_grad_()
        tensors.extend((w,b))
    dy=(torch.randn(B,C,T,device=s.DEV)*0.1).half()
    digest=hashlib.sha256()
    for a in tensors+[dy]:
        digest.update(a.detach().float().cpu().numpy().tobytes())
    return tensors,dy,digest.hexdigest()


def _block_config(H,shape):
    B,C,T,K=shape
    config=[]
    for D in (1,1,3,1,5,1):
        plan=H._select_conv1d_plan(B,C,C,T,K,1,D,D*((K-1)//2),None)
        if plan is None:
            plan={"fwd":"nat","dx":"nat","dw":"nat","split_t":1}
        modes={"bgemm":1,"hip":2,"nat":3}
        config.extend((D,modes[plan["fwd"]],modes[plan["dx"]],modes[plan["dw"]],plan["split_t"]))
    return config


def _composed_hook_block(s,tensors):
    torch,F=s.torch,s.F
    C=tensors[0].shape[1];K=tensors[1].shape[-1]
    convs=[]
    for j,D in enumerate((1,1,3,1,5,1)):
        module=torch.nn.Conv1d(C,C,K,padding=D*((K-1)//2),dilation=D,device="meta")
        module.weight=torch.nn.Parameter(tensors[1+2*j])
        module.bias=torch.nn.Parameter(tensors[2+2*j])
        tensors[1+2*j]=module.weight;tensors[2+2*j]=module.bias
        convs.append(module)
    x=tensors[0]
    with torch.amp.autocast("cuda",dtype=torch.float16):
        for i in range(3):
            x=convs[2*i+1](F.leaky_relu(convs[2*i](F.leaky_relu(x,0.1)),0.1))+x
    return x


def _block_errors(s,out,tensors,reference_out,reference_grads):
    values=[out.detach().float().cpu()]+[q.grad.detach().float().cpu() for q in tensors]
    refs=[reference_out]+reference_grads
    names=["fwd","dx"]+[("dw" if i%2==1 else "db")+str((i-1)//2) for i in range(1,13)]
    return {k:s.nrmse(x,y) for k,x,y in zip(names,values,refs)}


def _resblock_reference(s,output):
    torch=s.torch
    assert os.environ.get("APPLIO_HIP_V10")=="0"
    s.H.install_direct_hip_conv()
    torch.manual_seed(10103)
    records=[]
    for shape in _block_cases():
        tensors,dy,digest=_block_data(s,shape)
        y=_composed_hook_block(s,tensors)
        y.backward(dy)
        records.append({"shape":shape,"input_sha256":digest,
                        "out":y.detach().float().cpu(),
                        "grads":[q.grad.detach().float().cpu() for q in tensors],
                        "candidate_config":_block_config(s.H,shape),
                        "baseline_plans":[s.H._select_conv1d_plan(
                            shape[0],shape[1],shape[1],shape[2],shape[3],1,d,d*((shape[3]-1)//2),
                            s.H._V08_BY_SHAPE.get(((shape[0],shape[1],shape[2]),
                                                   (shape[1],shape[1],shape[3]),d,d*((shape[3]-1)//2),1)))
                            for d in (1,1,3,1,5,1)]})
        print("v9 reference",shape,flush=True)
        del tensors,dy,y
        s.C.release_scratch()
    target=output.with_suffix(".pt")
    torch.save({"preset":"v9","cases":records,"artifacts":frozen_artifacts()},target)
    return {"path":str(target.relative_to(REPO_DIR)),"cases":len(records),"preset":"v9",
            "sha256":hashlib.sha256(target.read_bytes()).hexdigest(),"pass":True}


def _resblock(s,output):
    torch,F,C,H=s.torch,s.F,s.C,s.H
    reference_path=inside_repo(Path(os.environ.get("APPLIO_V10_RESBLOCK_REFERENCE",
                                                   str(output.parent/"resblock_reference.pt"))))
    baseline=torch.load(reference_path,map_location="cpu",weights_only=False)
    assert baseline["preset"]=="v9" and baseline["artifacts"]==frozen_artifacts()
    torch.manual_seed(10103)
    rows=[]
    for index,shape in enumerate(_block_cases()):
        tensors,dy,digest=_block_data(s,shape)
        refrow=baseline["cases"][index]
        assert tuple(refrow["shape"])==tuple(shape) and refrow["input_sha256"]==digest
        refs=[v.detach().float().clone().requires_grad_() for v in tensors]
        native=[v.detach().clone().requires_grad_() for v in tensors]
        ref=_reference_block(F,refs,(1,3,5))
        ref.backward(dy.float())
        with torch.amp.autocast("cuda",dtype=torch.float16):
            ynative=_reference_block(F,native,(1,3,5))
        ynative.backward(dy)
        config=_block_config(H,shape)
        out=C.v10_resblock(tensors,[None]*6,config)
        out.backward(dy)
        errors=_block_errors(s,out,tensors,refrow["out"],refrow["grads"])
        fp32_out=ref.detach().float().cpu()
        fp32_grads=[q.grad.detach().float().cpu() for q in refs]
        native_out=ynative.detach().float().cpu()
        native_grads=[q.grad.detach().float().cpu() for q in native]
        fp32_errors=_block_errors(s,out,tensors,fp32_out,fp32_grads)
        native_errors=_block_errors(s,out,tensors,native_out,native_grads)
        native_fp32=_block_errors(s,ynative,native,fp32_out,fp32_grads)
        row={"shape":shape,"config":config,"input_sha256":digest,
             "nrmse_raw":errors,"gate_reference":"fresh-process v9 composed FP16 execution",
             "v10_vs_fp32_nrmse_raw":fp32_errors,
             "v10_vs_native_fp16_nrmse_raw":native_errors,
             "native_fp16_vs_fp32_nrmse_raw":native_fp32,
             "pass":all(math.isfinite(e) and e<=0.002 for e in errors.values())}
        if not row["pass"]:
            H.install_direct_hip_conv()
            same=[v.detach().clone().requires_grad_() for v in tensors]
            ysame=_composed_hook_block(s,same)
            ysame.backward(dy)
            row["v10_vs_composed_same_policy_nrmse_raw"]=_block_errors(
                s,out,tensors,ysame.detach().float().cpu(),
                [q.grad.detach().float().cpu() for q in same])
            del same,ysame
        rows.append(row)
        output.with_suffix(".cases.json").write_text(json.dumps(rows,indent=2)+"\n")
        print("resblock",shape,"v10/v9",max(errors.values()),"v10/native",max(native_errors.values()),
              "v10/fp32",max(fp32_errors.values()),"native/fp32",max(native_fp32.values()),flush=True)
        del tensors,refs,native,dy,ref,ynative,out,fp32_out,fp32_grads,native_out,native_grads
        C.release_scratch()
    failures=[{"shape":r["shape"],"nrmse_raw":r["nrmse_raw"]} for r in rows if not r["pass"]]
    if failures:
        raise AssertionError({"resblock_v9_comparison_failures":failures,
                              "all_case_report":str(output.with_suffix(".cases.json"))})

    # LeakyReLU uses slope 0.1 at both +0.0 and -0.0. With identity convolutions,
    # the residual path makes dx = 1 + 0.1 * 0.1; this catches a >=0 sign test.
    x = torch.zeros(1, 32, 33, device=s.DEV, dtype=torch.float16, requires_grad=True)
    with torch.no_grad():
        x.flatten()[::2] = -0.0
    w = torch.zeros(32, 32, 3, device=s.DEV)
    w[torch.arange(32), torch.arange(32), 1] = 1.0
    z = torch.zeros(32, device=s.DEV)
    y = C.v10_resblock([x, w, z, w.clone(), z.clone()], [None, None],
                       [1, 2, 2, 2, 4, 1, 2, 2, 2, 4])
    y.backward(torch.ones_like(y))
    expected = torch.full_like(x, 1.01)
    zero_error = s.nrmse(x.grad, expected)
    assert zero_error <= 0.002 and float(x.grad.min()) > 1.0, zero_error

    # Actual module hook with WeightNorm and native fallback semantics.
    from rvc.lib.algorithm.residuals import ResBlock
    original_forward = getattr(ResBlock.forward, "_v10_original", ResBlock.forward)
    H.install_direct_hip_conv()
    from v10_resblock_hook import install_v10_resblock, statistics as block_statistics
    install_v10_resblock()
    block_before = block_statistics()
    module = ResBlock(64, 3).to(s.DEV)
    x = (torch.randn(4, 64, 271, device=s.DEV) * 0.2).half().requires_grad_()
    before = dict(H._HITS)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        y = module(x)
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
    block_after = block_statistics()
    assert block_after["calls"] > block_before["calls"], (block_before, block_after)
    mask = torch.ones(1, device=s.DEV)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        masked = module(x, mask)
        masked_ref = original_forward(module, x, mask)
    masked_error = s.nrmse(masked, masked_ref)
    _check_errors({"masked": masked_error}, "masked fallback")
    module.requires_grad_(False)
    x = x.detach().requires_grad_()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        module(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    return {"cases": rows, "case_count": len(rows), "pass": True,
            "max_nrmse_raw": max(v for r in rows for v in r["nrmse_raw"].values()),
            "signed_zero_backward_nrmse_raw": zero_error, "masked_fallback_nrmse_raw": masked_error,
            "module_hook_weightnorm_and_frozen_input_grad_pass": True,
            "module_hip_hits": {k: v-before.get(k, 0) for k, v in H._HITS.items()},
            "resblock_stats_before": block_before, "resblock_stats_after": block_after}


def _shapes(s):
    torch, C, F = s.torch, s.C, s.F
    torch.manual_seed(10116)
    rows = []
    # All common batch sizes, tails in coset indexing, and dilation families.
    for B in range(1, 17):
        K, D = (3, 7, 11)[B % 3], (1, 3, 5)[B % 3]
        x = (torch.randn(B, 32, 253 + B, device=s.DEV) * 0.1).half()
        w = (torch.randn(32, 32, K, device=s.DEV) * 0.03).half()
        b = (torch.randn(32, device=s.DEV) * 0.01).half()
        out = C.v9_c1d_fwd_coset(x, w, b, 1, D, D * ((K - 1)//2))
        ref = F.conv1d(x.float(), w.float(), b.float(), padding=D*((K-1)//2), dilation=D)
        err = s.nrmse(out, ref)
        _check_errors({"fwd": err}, [B, 32, x.shape[-1], K, D])
        rows.append({"kind": "batch_tail", "shape": [B,32,x.shape[-1],K,D], "nrmse_raw": err})
        del x, w, b, out, ref
    C.release_scratch()
    # Full duration x batch x sample-rate Cartesian product at the final
    # 32-channel generator stage. No truncation/padding of requested output T.
    for sr in (32000, 40000, 48000):
        for duration in (1.37, 4.0, 9.63):
            T = round(sr * duration)
            for B in (4, 8):
                x = (torch.randn(B, 32, T, device=s.DEV) * 0.1).half()
                w = (torch.randn(32, 32, 3, device=s.DEV) * 0.03).half()
                out = C.v9_c1d_fwd_coset(x, w, None, 1, 3, 3)
                ref = F.conv1d(x.float(), w.float(), padding=3, dilation=3)
                err = s.nrmse(out, ref)
                _check_errors({"fwd": err}, [sr, duration, B, T])
                assert out.shape == x.shape
                row = {"kind": "sample_rate_duration_batch", "sr":sr,"duration_s":duration,
                       "shape":[B,32,T,3,3], "output_length":out.shape[-1],"nrmse_raw":err}
                rows.append(row)
                print("shape", row, flush=True)
                del x, w, out, ref
                C.release_scratch()
                gc.collect()
                torch.cuda.empty_cache()
    dispatch=[]
    for B, channels, T in ((1,128,13700),(8,128,3203),(4,256,1317),(1,64,27400)):
        for K in (3,7,11):
            for D in (1,3,5):
                dispatch.append({"shape":[B,channels,T,K,D],
                                 "fwd_selected":bool(C.v10_coset_selected(B,channels,T,K,D,False)),
                                 "dx_selected":bool(C.v10_coset_selected(B,channels,T,K,D,True))})
    assert any(r["fwd_selected"] for r in dispatch), "v10 never selected coset on arbitrary lengths"
    return {"cases":rows,"dispatch":dispatch,"pass":True,
            "max_nrmse_raw":max(r["nrmse_raw"] for r in rows)}


def _inference_scope_check(C):
    """The eval-only K11 mask must not leak into subsequent training dispatch."""
    profile = C.v10_profile()
    assert profile["infer_coset_fwd_mask"] == 132153287, profile
    assert not profile["inference_scope_active"], profile
    rows = []
    for dilation in (1, 3, 5):
        shape = (8, 128, 3203, 11, dilation)
        training_before = bool(C.v10_coset_selected(*shape, False))
        inference = bool(C.v10_coset_selected(*shape, False, inference=True))
        assert not C.v10_profile()["inference_scope_active"], ("Leaked inference scope", shape)
        training_after = bool(C.v10_coset_selected(*shape, False))
        assert not C.v10_profile()["inference_scope_active"], ("Leaked training scope", shape)
        assert training_before and not inference and training_after, (
            shape, training_before, inference, training_after)
        rows.append({"shape":list(shape), "training_before":training_before,
                     "inference":inference, "training_after":training_after})
    retained = []
    for kernel in (3, 7):
        shape = (8, 128, 3203, kernel, 1)
        training = bool(C.v10_coset_selected(*shape, False))
        inference = bool(C.v10_coset_selected(*shape, False, inference=True))
        assert not C.v10_profile()["inference_scope_active"], ("Leaked retained-family scope", shape)
        assert training and inference, ("Unrelated C128 family disabled", shape)
        retained.append({"shape":list(shape), "training":training,
                         "inference":inference})
    return {"pass":True, "infer_coset_fwd_mask":profile["infer_coset_fwd_mask"],
            "k11_scope_rows":rows, "retained_families":retained,
            "training_dispatch_restored":True, "thread_local_scope_restored":True}


def _cache(s):
    torch, C = s.torch, s.C
    torch.manual_seed(10164)
    C.release_scratch()
    x = (torch.randn(1, 32, 257, device=s.DEV) * 0.1).half()
    weights = [(torch.randn(32, 32, 3, device=s.DEV) * 0.03).half().requires_grad_(False)
               for _ in range(72)]
    first = [C.v9_c1d_fwd_coset(x, w, None, 1, 3, 3).clone() for w in weights]
    warm_stats = C.v10_cache_stats()
    errors = [s.nrmse(C.v9_c1d_fwd_coset(x,w,None,1,3,3), r)
              for w, r in zip(weights, first)]
    second_stats = C.v10_cache_stats()
    assert second_stats["hits"] - warm_stats["hits"] >= 72, (warm_stats, second_stats)
    assert second_stats["entries"] >= 72 and max(errors) == 0.0
    weights[0].mul_(0.75)
    mutated = C.v9_c1d_fwd_coset(x, weights[0], None, 1, 3, 3)
    fresh = C.v9_c1d_fwd_coset(x, weights[0].clone(), None, 1, 3, 3)
    assert s.nrmse(mutated, fresh) == 0.0
    # Same backing storage with different offsets, and expired weak owners.
    pair = torch.stack(weights[:2])
    for w in (pair[0], pair[1], pair[0]):
        cached = C.v9_c1d_fwd_coset(x,w,None,1,3,3)
        uncached = C.v9_c1d_fwd_coset(x,w.clone(),None,1,3,3)
        assert s.nrmse(cached,uncached) == 0.0
    with torch.inference_mode():
        iw = weights[0].clone()
        C.v9_c1d_fwd_coset(x,iw,None,1,3,3)
        iw.mul_(0.5)
        ir = C.v9_c1d_fwd_coset(x,iw,None,1,3,3).clone()
    # Versionless tensors use the uncached safe path; registered model weights
    # are normalized to regular frozen tensors once by the runtime hook.
    nr = C.v9_c1d_fwd_coset(x, iw.clone(), None, 1, 3, 3)
    assert s.nrmse(ir,nr) == 0.0
    return {"pass":True,"weights":72,"first_stats":warm_stats,"second_stats":second_stats,
            "weight_mutation_pass":True,"storage_offset_pass":True,
            "versionless_mutation_pass":True,"profile":C.v10_profile(),
            "inference_scope":_inference_scope_check(C)}



def _adamw_cache_versions(s):
    """Real HIP optimizer writes must invalidate eval caches without a train forward."""
    torch, H, C = s.torch, s.H, s.C
    from v10_resblock_hook import _cached_weight
    assert os.environ.get("APPLIO_HIP_V10") == "1"
    assert os.environ.get("APPLIO_HIP_ADAMW_FP64", "1") == "1"
    torch.manual_seed(10165)
    module = torch.nn.Conv1d(32, 32, 3, padding=1, bias=False,
                             device=s.DEV, dtype=torch.float32).eval()
    p = module.weight
    optimizer = H.DirectHIPExactAdamW(
        [p], lr=0.02, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    shadow = H._get_cast_fusion()._shadow
    x = (torch.randn(1, 32, 65, device=s.DEV) * 0.1).half()
    with torch.no_grad():
        cached_before = _cached_weight(module)
        assert _cached_weight(module) is cached_before
        half_before = shadow(cached_before)
        half_snapshot = half_before.clone()
        y_before = C.v9_c1d_fwd_coset(x, half_before, None, 1, 3, 3).clone()
        assert not hasattr(p, "_applio_v7_half_shadow")
        p_before = p.clone()
        version_before = p._version
        p.grad = torch.full_like(p, 0.125)
        optimizer.step()
        torch.cuda.synchronize()
        cache = optimizer._group_caches[0]
        assert isinstance(cache, dict) and cache["params"][0] is p
        assert optimizer._hip_steps == 1, "Actual HIP optimizer step did not execute"
        version_after = p._version
        assert version_after > version_before, (version_before, version_after)
        assert not torch.equal(p, p_before), "The non-skipped update changed no weights"
        # Stay in eval throughout: no training hook clears this cache for us.
        assert not module.training
        cached_after = _cached_weight(module)
        half_after = shadow(cached_after)
        assert cached_after is not cached_before
        assert cached_after is not p and module.weight is p
        assert not hasattr(p, "_applio_v7_half_shadow")
        assert torch.equal(half_after.view(torch.int16), p.half().view(torch.int16))
        assert not torch.equal(half_after, half_snapshot)
        y_after = C.v9_c1d_fwd_coset(x, half_after, None, 1, 3, 3).clone()
        y_fresh = C.v9_c1d_fwd_coset(x, p.detach().half().clone(), None, 1, 3, 3).clone()
        output_nrmse = s.nrmse(y_after, y_fresh)
        output_change_nrmse = s.nrmse(y_after, y_before)
        assert output_nrmse == 0.0 and output_change_nrmse > 0.0

        # GradScaler's skipped raw launch conservatively advances metadata but
        # must leave parameters, both moments, and successful-step count intact.
        values_before_skip = [p.clone(), cache["ms"][0].clone(), cache["vs"][0].clone()]
        step_before_skip = cache["step_dev"].clone()
        skip_version_before = p._version
        optimizer.found_inf = torch.ones((), device=s.DEV, dtype=torch.float32)
        optimizer.step()
        torch.cuda.synchronize()
        skip_version_after = p._version
        assert optimizer._hip_steps == 2
        assert skip_version_after > skip_version_before
        values_after_skip = [p, cache["ms"][0], cache["vs"][0]]
        assert all(torch.equal(a.view(torch.int32), b.view(torch.int32))
                   for a, b in zip(values_after_skip, values_before_skip))
        assert torch.equal(cache["step_dev"], step_before_skip)
        cached_skipped = _cached_weight(module)
        assert cached_skipped is not cached_after
        assert torch.equal(shadow(cached_skipped).view(torch.int16),
                           half_after.view(torch.int16))
        assert module.weight is p and not hasattr(p, "_applio_v7_half_shadow")
        del optimizer.found_inf
    return {"pass": True, "actual_hip_steps": optimizer._hip_steps,
            "version_before": version_before, "version_after": version_after,
            "eval_without_training_forward": True, "half_shadow_refreshed": True,
            "parameter_identity_preserved": True,
            "coset_output_vs_fresh_nrmse_raw": output_nrmse,
            "updated_output_vs_old_nrmse_raw": output_change_nrmse,
            "found_inf_skip": {"version_before": skip_version_before,
                               "version_after": skip_version_after,
                               "parameter_moments_step_bitwise_unchanged": True,
                               "eval_cache_conservatively_invalidated": True}}


def _worker(group, output):
    frozen = frozen_artifacts()
    report = {"group":group,"artifacts":frozen,"pass":False}
    s = None
    try:
        s = _suite(require_v10=group != "resblock_reference")
        report["tuning"] = s.install_gemm_tuning()
        if group == "conv45":
            report["result"] = _conv45(s)
        elif group == "ragged_autograd":
            report["result"] = _ragged_autograd(s)
        elif group == "resblock_reference":
            report["result"] = _resblock_reference(s,output)
        elif group == "resblock":
            report["result"] = _resblock(s,output)
        elif group == "shapes":
            report["result"] = _shapes(s)
        elif group == "cache":
            report["result"] = _cache(s)
        elif group == "adamw":
            report["result"] = {"fp64_exact":s.verify_adamw_ziv_torture(),
                                "unscale_norm":s.verify_fused_unscale_and_gradnorm(),
                                "eval_cache_versions":_adamw_cache_versions(s)}
        elif group == "mpd":
            report["result"] = s.verify_full_mpd_and_discs_e2e()
            report["result"]["mpd_dstep_grad_nrmse_v10_vs_fp32_raw"] = report["result"].pop(
                "mpd_dstep_grad_nrmse_v8_vs_fp32_raw")
        report["pass"] = True
    except Exception:
        report["failure"] = traceback.format_exc()
        raise
    finally:
        if s is not None:
            s.C.release_scratch()
        report["artifacts_unchanged"] = frozen_artifacts() == frozen
        inside_repo(output).write_text(json.dumps(report,indent=2)+"\n")
    assert report["artifacts_unchanged"]
    print(json.dumps({"group":group,"pass":True,"output":str(output)}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",choices=WORKERS)
    p.add_argument("--output",default="results/v10/ops/summary.json")
    p.add_argument("--groups",nargs="+",choices=GROUPS,default=list(GROUPS))
    args=p.parse_args()
    output=inside_repo(REPO_DIR/args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    if args.worker:
        _worker(args.worker,output)
        return
    frozen=frozen_artifacts()
    report={"schema":"applio_v10_numerical_gates","artifacts":frozen,"groups":{},"pass":False}
    try:
        run_groups=[g for wanted in args.groups
                    for g in (("resblock_reference","resblock") if wanted=="resblock" else (wanted,))]
        for group in run_groups:
            env=dict(os.environ)
            env.update(preset_environment("v9" if group=="resblock_reference" else "v10",env))
            env["APPLIO_V10_RESBLOCK_REFERENCE"]=str(output.parent/"resblock_reference.pt")
            env["APPLIO_DIRECT_HIP"]="0"
            env["APPLIO_DIR"]=str(inside_repo(APP))
            env["PYTHONPATH"]=str(SRC_DIR)+os.pathsep+str(APP)
            isolated_environment(env,REPO_DIR/"runtime/v10_ops")
            dst=output.parent/(group+".json")
            log=output.parent/(group+".log")
            before=gpu_idle_gate(group+":before",100)
            with log.open("w") as f:
                rc=subprocess.call([sys.executable,"-B",str(Path(__file__)),"--worker",group,
                                    "--output",str(dst)],env=env,cwd=REPO_DIR,stdout=f,stderr=subprocess.STDOUT)
            after=gpu_idle_gate(group+":after",50,wait_seconds=10)
            payload=json.loads(dst.read_text()) if dst.exists() else {}
            report["groups"][group]={"rc":rc,"gpu":{"before":before,"after":after},"result":payload,
                                     "log":str(log.relative_to(REPO_DIR))}
            output.write_text(json.dumps(report,indent=2)+"\n")
            assert rc==0 and payload.get("pass") is True, (group,rc,str(log))
            assert payload.get("artifacts")==frozen and frozen_artifacts()==frozen
        report["pass"]=True
    finally:
        report["artifacts_unchanged"]=frozen_artifacts()==frozen
        output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"pass":True,"groups":args.groups,"output":str(output)}),flush=True)


if __name__=="__main__":
    main()
