#!/usr/bin/env python3
"""v9 coset linear-convolution accuracy, determinism and symmetric ABBA microbench.

The v8 dispatch plan is used as the baseline. Production v9 routing is disabled
in this process; candidates call their dedicated raw C++ entrypoints directly.
Cold-cache blocks invalidate only the weight version (no GPU copy or mutation).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/"src"
CHANNELS=(256,128,64,32)
KERNELS=(3,7,11)
DILATIONS=(1,3,5)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sets",default="train",help="train,infer")
    p.add_argument("--channels",default="256,128,64,32")
    p.add_argument("--kernels",default="3,7,11")
    p.add_argument("--dilations",default="1,3,5")
    p.add_argument("--cache",choices=("cold","warm","both"),default="both")
    p.add_argument("--warmup",type=int,default=5)
    p.add_argument("--iters",type=int,default=12)
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--output",type=Path,default=ROOT/"results/v9_coset_microbench.json")
    a=p.parse_args()
    out=a.output.resolve()
    if not out.is_relative_to(ROOT):
        p.error("output must remain inside the dedicated workspace")
    sets=a.sets.split(",")
    channels=[int(v) for v in a.channels.split(",")]
    kernels=[int(v) for v in a.kernels.split(",")]
    dilations=[int(v) for v in a.dilations.split(",")]
    if not set(sets)<={"train","infer"} or not set(channels)<=set(CHANNELS) or not set(kernels)<=set(KERNELS) or not set(dilations)<=set(DILATIONS):
        p.error("invalid shape selection")
    if min(a.warmup,a.iters,a.rounds)<1:
        p.error("positive timing counts are required")
    out.parent.mkdir(parents=True,exist_ok=True)
    app=Path(os.environ.get("APPLIO_DIR",str(ROOT/"runtime/applio")))
    sys.path[:0]=[str(SRC),str(app)]
    os.environ.update({
        "APPLIO_HIP_V9":"0","APPLIO_HIP_V9_COSET":"0",
        "APPLIO_HIP_IMPLICIT":"1","APPLIO_HIP_DW_MULTIR":"1",
        "APPLIO_HIP_C32_IMPLICIT":"1","APPLIO_HIP_WN_FUSED":"1",
        "APPLIO_HIP_CAST_FUSED":"1","APPLIO_HIP_CPP_AUTOGRAD":"1",
        "APPLIO_HIP_WINOGRAD_UREUSE":"1","APPLIO_HIP_DW_V8":"0",
        "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1":"0",
        "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53":"0","MIOPEN_FIND_MODE":"FAST",
        "HSA_DISABLE_COREDUMP_ON_EXCEPTION":"1","PYTHONDONTWRITEBYTECODE":"1",
        "APPLIO_HIP_TUNABLE_CSV":str(SRC/"tuning/gfx1030_torch211_rocblas56_v8.csv"),
    })
    from applio_gemm_tuning import prepare_environment,install_gemm_tuning
    prepare_environment()
    import torch
    import torch.nn.functional as F
    import applio_hip_cpp as C
    import applio_hip_hook as H
    torch.set_num_threads(1)
    tuning=install_gemm_tuning(out.parent)
    H._load_v08_v10_tables()
    files=[SRC/"v9_coset_winograd.hip",SRC/"v9_coset_winograd_cpp.h",
           SRC/"librdna2_applio_full.so",Path(C.__file__),SRC/"applio_hip_hook.py",
           SRC/"applio_cast_fusion.py",SRC/"applio_gemm_tuning.py",Path(__file__)]
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    report=dict(status="RUNNING",schema="applio_v9_coset_microbench",
        device=torch.cuda.get_device_name(),torch=str(torch.__version__),
        source_sha256={str(f.relative_to(ROOT)):sha(f) for f in files},
        tuning=tuning,repeat_runs=16,nrmse_limit=.002,
        mask_bit_definition="C_index*9 + K_index*3 + D_index; C=(256,128,64,32), K=(3,7,11), D=(1,3,5)",
        timings_include="allocations, fused coset gather, weight transform/cache lookup, batched GEMM, inverse/scatter, optional bias",
        cold_definition="increment_version(weight) before the timed operator, no data mutation or GPU copy",
        cases=[])
    def save():
        out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    def tensors(v):
        return [v] if isinstance(v,torch.Tensor) else [z for z in v if z is not None]
    def error(v,r):
        av,rv=tensors(v),tensors(r)
        if len(av)!=len(rv):
            return dict(pass_gate=False,nrmse=[],reason="output count mismatch")
        errs=[]
        for x,y in zip(av,rv):
            if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()):
                errs.append(None)
            else:
                xf,yf=x.double(),y.double()
                e=float((xf-yf).square().mean().sqrt()/yf.square().mean().sqrt().clamp_min(1e-30))
                errs.append(e if math.isfinite(e) else None)
        return dict(pass_gate=all(e is not None and e<=.002 for e in errs),nrmse=errs)
    def repeat16(fn):
        ref=[v.clone() for v in tensors(fn())]
        for _ in range(15):
            got=tensors(fn())
            if len(got)!=len(ref) or not all(torch.equal(x,y) for x,y in zip(got,ref)):
                return False
        return True
    def block(fn):
        torch.cuda.synchronize()
        ev0,ev1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        t=time.perf_counter()
        ev0.record()
        for _ in range(a.iters):
            fn()
        ev1.record()
        ev1.synchronize()
        return dict(event_ms=ev0.elapsed_time(ev1)/a.iters,
                    host_wall_ms=(time.perf_counter()-t)*1000/a.iters)
    def abba(base,cand):
        for _ in range(a.warmup):
            base(); cand()
        blocks=[]
        for r in range(a.rounds):
            for pos,arm in enumerate(("A","B","B","A")):
                blocks.append(dict(round=r,position=pos,arm=arm,**block(base if arm=="A" else cand)))
        aa={k:statistics.median(b[k] for b in blocks if b["arm"]=="A") for k in ("event_ms","host_wall_ms")}
        bb={k:statistics.median(b[k] for b in blocks if b["arm"]=="B") for k in ("event_ms","host_wall_ms")}
        return dict(baseline=aa,candidate=bb,speedup=aa["event_ms"]/bb["event_ms"],
                    saved_ms=aa["event_ms"]-bb["event_ms"],blocks=blocks)
    save()
    try:
      with torch.no_grad():
        for shape_set in sets:
          B=8 if shape_set=="train" else 1
          for ch in channels:
            T=({256:320,128:3200,64:6400,32:12800} if shape_set=="train"
               else {256:4000,128:40000,64:80000,32:160000})[ch]
            for K in kernels:
              for D in dilations:
                pad=D*(K-1)//2
                bit=CHANNELS.index(ch)*9+KERNELS.index(K)*3+DILATIONS.index(D)
                torch.manual_seed(280900+bit+(100 if shape_set=="infer" else 0))
                x=torch.randn(B,ch,T,device="cuda",dtype=torch.float16)
                w=(torch.randn(ch,ch,K,device="cuda",dtype=torch.float32)/math.sqrt(ch*K)).half()
                bias=(torch.randn(ch,device="cuda",dtype=torch.float32)*.1).half()
                dy=torch.randn_like(x)*.1
                v08=H._V08_BY_SHAPE.get(((B,ch,T),(ch,ch,K),D,pad,1))
                plan=H._select_conv1d_plan(B,ch,ch,T,K,1,D,pad,v08)
                assert plan is not None,(B,ch,T,K,D)
                mode=lambda d:{"bgemm":1,"hip":2}.get(plan[d],0)
                def base_f():
                    if plan["fwd"]=="v08":
                        return H._V08_MOD.conv_fwd(x,w,bias,dilation=D,padding=pad,groups=1,config=v08["fwd"])
                    if plan["fwd"]=="nat":
                        return F.conv1d(x,w,bias,padding=pad,dilation=D)
                    return C.c1d_fwd(x,w,bias,1,D,pad,mode("fwd"))
                def base_x():
                    if plan["dx"]=="v08":
                        return H._V08_MOD.conv_dx(dy,w,x.shape,dilation=D,padding=pad,groups=1,config=v08["dx"])
                    if plan["dx"]=="nat":
                        return torch.ops.aten.convolution_backward.default(dy,x,w,None,[1],[pad],[D],False,[0],1,[True,False,False])[0]
                    return C.c1d_bwd(x,w,dy,1,D,pad,mode("dx"),0,False,plan["split_t"])[0]
                def base_bwd():
                    gx,gw,gb=C.c1d_bwd(x,w,dy,1,D,pad,mode("dx"),mode("dw"),True,plan["split_t"])
                    if not mode("dx"):
                        gx=base_x()
                    return gx,gw,gb
                def cand_f():
                    return C.v9_c1d_fwd_coset(x,w,bias,1,D,pad)
                def cand_x():
                    return C.v9_c1d_dx_coset(dy,w,D)
                def cand_bwd():
                    gx=cand_x()
                    _,gw,gb=C.c1d_bwd(x,w,dy,1,D,pad,0,mode("dw"),True,plan["split_t"])
                    return gx,gw,gb
                yf=F.conv1d(x.float(),w.float(),bias.float(),padding=pad,dilation=D)
                ref={"fwd":yf}
                fns={"fwd":(base_f,cand_f)}
                if shape_set=="train":
                    grads=torch.ops.aten.convolution_backward.default(dy.float(),x.float(),w.float(),None,[1],[pad],[D],False,[0],1,[True,True,True])
                    ref.update(dx=grads[0],full_stack=(yf,*grads))
                    fns.update(dx=(base_x,cand_x),full_stack=(lambda:(base_f(),*base_bwd()),lambda:(cand_f(),*cand_bwd())))
                row=dict(set=shape_set,B=B,C=ch,T=T,K=K,D=D,mask_bit=bit,
                         v8_plan=plan,transformed_N=B*((((T+D-1)//D)+3)//4)*D,
                         groups=(K+2)//3,results={})
                for direction,(base,cand) in fns.items():
                    bv,cv=base(),cand()
                    result=dict(baseline_vs_fp32=error(bv,ref[direction]),
                                candidate_vs_fp32=error(cv,ref[direction]),
                                candidate_vs_baseline=error(cv,bv),
                                baseline_repeat16=repeat16(base),candidate_repeat16=repeat16(cand),timings={})
                    for cache in (("cold","warm") if a.cache=="both" else (a.cache,)):
                        def invalidate(fn):
                            def run():
                                torch.autograd.graph.increment_version(w)
                                return fn()
                            return run
                        result["timings"][cache]=abba(invalidate(base) if cache=="cold" else base,
                                                      invalidate(cand) if cache=="cold" else cand)
                    result["pass_gate"]=result["baseline_vs_fp32"]["pass_gate"] and result["candidate_vs_fp32"]["pass_gate"] and result["baseline_repeat16"] and result["candidate_repeat16"]
                    row["results"][direction]=result
                row["pass_gate"]=all(r["pass_gate"] for r in row["results"].values())
                report["cases"].append(row)
                save()
                print(json.dumps(dict(set=shape_set,C=ch,K=K,D=D,pass_gate=row["pass_gate"],
                    results={d:dict(nrmse=r["candidate_vs_fp32"]["nrmse"],
                                    speedup={k:v["speedup"] for k,v in r["timings"].items()})
                             for d,r in row["results"].items()})),flush=True)
                del x,w,bias,dy,yf,ref,fns
        masks={}
        for shape_set in sets:
            for direction in ("fwd","dx"):
                for cache in (("cold","warm") if a.cache=="both" else (a.cache,)):
                    mask=0
                    for row in report["cases"]:
                        r=row["results"].get(direction)
                        if row["set"]==shape_set and r and r["pass_gate"] and r["timings"][cache]["saved_ms"]>0:
                            mask|=1<<row["mask_bit"]
                    masks[f"{shape_set}_{direction}_{cache}"]=mask
        report["strict_positive_microbench_masks"]=masks
        report["status"]="PASS" if all(r["pass_gate"] for r in report["cases"]) else "FAIL"
    except Exception as e:
        report["status"]="ERROR"
        report["error"]=f"{type(e).__name__}: {e}"
        raise
    finally:
        report["source_sha256_after"]={str(f.relative_to(ROOT)):sha(f) for f in files}
        report["source_unchanged"]=report["source_sha256_after"]==report["source_sha256"]
        save()
    print(json.dumps(dict(status=report["status"],cases=len(report["cases"]),masks=masks,output=str(out))),flush=True)
    return 0 if report["status"]=="PASS" and report["source_unchanged"] else 1

if __name__=="__main__":
    raise SystemExit(main())
