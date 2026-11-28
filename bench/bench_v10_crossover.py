#!/usr/bin/env python3
"""Irregular coset crossover and fresh-process v9/v10 one-residual-pair ABBA."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")

def cases(suite, quick):
    rows = []
    if suite == "coset":
        for c in (256, 128, 64):
            for b, t in [(1, {256:1371,128:13701,64:27401}[c]),
                         (1, {256:4000,128:40000,64:80000}[c]),
                         (1, {256:9631,128:96301,64:192601}[c]),
                         (4, {256:323,128:3203,64:6403}[c]),
                         (8, {256:320,128:3200,64:6400}[c])]:
                for k in ((3, 11) if c == 256 else (7, 11) if c == 64 else (3, 7, 11)):
                    for d in ((1,) if quick else (1, 3, 5)):
                        rows.append(dict(B=b,C=c,T=t,K=k,D=d,train=b>1))
    else:
        for c in (256, 128, 64, 32):
            lengths = {256:(1371,4000,9631,320),128:(13701,40000,96301,3200),
                       64:(27401,80000,192601,6400),32:(54801,160000,385201,12800)}[c]
            for b,t in [(1,lengths[0]),(1,lengths[1]),(1,lengths[2]),
                        (4,lengths[3]+3),(8,lengths[3])]:
                for k in ((3, 11) if quick else (3, 7, 11)):
                    rows.append(dict(B=b,C=c,T=t,K=k,D=3,train=b>1))
    return rows

def setup(arm, output, coset=False):
    from v10_harness_common import preset_environment, isolated_environment
    os.environ.update(preset_environment(arm))
    os.environ.update({"APPLIO_HIP_V10": "1" if arm == "v10" else "0",
                       "APPLIO_HIP_V9_COSET": "0" if coset else "1",
                       "APPLIO_HIP_V10_COSET": "0" if coset else "1"})
    isolated_environment(os.environ, output.parent / ("runtime_" + arm))
    os.environ.setdefault("APPLIO_DIR", str(ROOT / "runtime/applio"))
    sys.path[:0] = [str(SRC), os.environ["APPLIO_DIR"]]
    from applio_gemm_tuning import prepare_environment, install_gemm_tuning
    prepare_environment()
    import torch
    import torch.nn.functional as F
    import applio_hip_cpp as C
    import applio_hip_hook as H
    torch.set_num_threads(1)
    tuning = install_gemm_tuning(output.parent)
    H._load_v08_v10_tables()
    return torch,F,C,H,tuning

def measure(torch, fn, iters):
    torch.cuda.synchronize()
    e0,e1 = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start = time.perf_counter()
    e0.record()
    for _ in range(iters): fn()
    e1.record()
    e1.synchronize()
    return {"event_ms":e0.elapsed_time(e1)/iters,
            "host_ms":(time.perf_counter()-start)*1000/iters}

def nrmse(torch, value, reference):
    if not bool(torch.isfinite(value).all() and torch.isfinite(reference).all()):
        return None
    v,r = value.double(),reference.double()
    return float((v-r).square().mean().sqrt()/r.square().mean().sqrt().clamp_min(1e-30))

def coset_screen(a):
    torch,F,C,H,tuning = setup("v10", a.output, True)
    out = {"schema":"v10_coset_crossover","status":"RUNNING","tuning":tuning,
           "profile":dict(C.v10_profile()),"baseline":"legacy non-coset per-shape Conv1d plan",
           "candidate":"raw F(4,3) coset, 128/96-slot v10 cache",
           "timing":"whole call including allocations and transforms","cases":[]}
    mode = {"bgemm":1,"hip":2,"nat":3}
    with torch.no_grad():
        for index,row in enumerate(cases("coset",a.quick)):
            B,ch,T,K,D = (row[k] for k in ("B","C","T","K","D"))
            torch.manual_seed(101000+index)
            x = torch.randn(B,ch,T,device="cuda",dtype=torch.float16)
            w = (torch.randn(ch,ch,K,device="cuda")/math.sqrt(ch*K)).half()
            bias = (torch.randn(ch,device="cuda")*.1).half()
            dy = torch.randn_like(x)*.1
            P = D*(K-1)//2
            v08 = H._V08_BY_SHAPE.get(((B,ch,T),(ch,ch,K),D,P,1))
            plan = H._select_conv1d_plan(B,ch,ch,T,K,1,D,P,v08)
            if plan is None: raise RuntimeError(("missing plan",row))
            def base_f():
                if plan["fwd"] == "v08":
                    return H._V08_MOD.conv_fwd(x,w,bias,dilation=D,padding=P,groups=1,config=v08["fwd"])
                if plan["fwd"] == "nat":
                    return F.conv1d(x,w,bias,padding=P,dilation=D)
                return C.c1d_fwd(x,w,bias,1,D,P,mode[plan["fwd"]])
            def base_dx():
                return C.c1d_bwd(x,w,dy,1,D,P,mode[plan["dx"]],0,False,plan["split_t"])[0]
            directions = {"fwd":(base_f,lambda:C.v9_c1d_fwd_coset(x,w,bias,1,D,P),
                                 lambda:F.conv1d(x.float(),w.float(),bias.float(),padding=P,dilation=D))}
            if row["train"]:
                directions["dx"] = (base_dx,lambda:C.v9_c1d_dx_coset(dy,w,D),
                                     lambda:F.conv_transpose1d(dy.float(),w.float(),padding=P,dilation=D))
            result = {**row,"plan":plan,"directions":{}}
            for direction,(base,candidate,reference) in directions.items():
                ref = reference()
                bv,cv = base(),candidate()
                err = nrmse(torch,cv,ref)
                be = nrmse(torch,bv,ref)
                del ref,bv,cv
                timings = []
                for _ in range(3): base(); candidate()
                for label,fn in (("A",base),("B",candidate),("B",candidate),("A",base)):
                    timings.append({"arm":label,**measure(torch,fn,a.iters)})
                ta = statistics.median(x["event_ms"] for x in timings if x["arm"]=="A")
                tb = statistics.median(x["event_ms"] for x in timings if x["arm"]=="B")
                result["directions"][direction] = {
                    "nrmse":err,"baseline_nrmse":be,"baseline_ms":ta,"candidate_ms":tb,
                    "speedup":ta/tb,"saved_ms":ta-tb,"blocks":timings,
                    "pass":err is not None and be is not None and err<=.002 and be<=.002}
            out["cases"].append(result)
            save(a.output,out)
            print(json.dumps(result),flush=True)
            del x,w,bias,dy
            C.release_scratch()
    out["status"] = "PASS" if all(d["pass"] for r in out["cases"] for d in r["directions"].values()) else "FAIL"
    save(a.output,out)
    return 0 if out["status"]=="PASS" else 1

def resblock_worker(a):
    torch,F,C,H,tuning = setup(a.worker,a.output)
    out = {"schema":"v10_resblock_crossover_arm","scope":"one residual pair (two convolutions), not a full three-pair ResBlock","arm":a.worker,"profile":dict(C.v10_profile()),
           "tuning":tuning,"cases":[]}
    for index,row in enumerate(cases("resblock",a.quick)):
        B,ch,T,K,D = (row[k] for k in ("B","C","T","K","D"))
        torch.manual_seed(102000+index)
        train = row["train"]
        x = torch.randn(B,ch,T,device="cuda",dtype=torch.float16).requires_grad_(train)
        tensors = [x]
        for _ in range(2):
            weight = torch.randn(ch,ch,K,device="cuda")/math.sqrt(ch*K)
            bias = torch.randn(ch,device="cuda")*.1
            if not train:
                weight, bias = weight.half(), bias.half()
            tensors += [weight.requires_grad_(train), bias.requires_grad_(train)]
        plans,entries,cfg = [],[],[]
        for dil in (D,1):
            pad = dil*(K-1)//2
            v08 = H._V08_BY_SHAPE.get(((B,ch,T),(ch,ch,K),dil,pad,1))
            plan = H._select_conv1d_plan(B,ch,ch,T,K,1,dil,pad,v08)
            plans.append(plan);entries.append(v08)
            modes = [H._CPP_MODE_ID.get(plan[z],2) for z in ("fwd","dx","dw")]
            cfg += [dil,*modes,plan["split_t"]]
        def forward():
            if a.worker == "v10":
                return C.v10_resblock(tensors,[None,None],cfg)
            y = x
            for j,dil in enumerate((D,1)):
                activated = F.leaky_relu(y,.1)
                w,b = tensors[1+2*j:3+2*j]
                plan,v08 = plans[j],entries[j]
                pad = dil*(K-1)//2
                if H._cpp_autograd_eligible(plan,activated,w,b):
                    y = H._cpp_conv_apply(1,activated,w,b,S=1,D=dil,P=pad,G=1,plan=plan)
                else:
                    aa,ww,bb = H._cast_conv_inputs(activated,w,b)
                    y = H._HybridConv1d.apply(aa,ww,bb,1,dil,pad,plan,v08)
            return y+x
        dy = torch.randn_like(x)*.1
        def stack():
            y = forward()
            return torch.autograd.grad(y,tensors,dy)
        def forward_only():
            with torch.no_grad(): return forward()
        result = {**row,"plans":plans,"timings":{}}
        for direction,fn in [("fwd",forward_only)] + ([("stack",stack)] if train else []):
            for _ in range(3): fn()
            result["timings"][direction] = [measure(torch,fn,a.iters) for _ in range(3)]
        result["cache"] = dict(C.v10_cache_stats())
        out["cases"].append(result)
        save(a.output,out)
        print(json.dumps(result),flush=True)
        del tensors,x,dy
        C.release_scratch()
    return 0

def resblock_abba(a):
    from v9_harness_common import gpu_idle_gate
    from v10_harness_common import frozen_artifacts
    manifest = frozen_artifacts()
    out = {"schema":"v10_resblock_crossover_abba","status":"RUNNING",
           "scope":"one residual pair (two convolutions), not a full three-pair ResBlock",
           "order":["v9","v10","v10","v9"],"arms":[],"source_before":manifest}
    for index,arm in enumerate(out["order"]):
        child = a.output.parent / (a.output.stem+f"_{index}_{arm}.json")
        log = child.with_suffix(".log")
        command = [sys.executable,"-B",__file__,"--suite","resblock","--worker",arm,
                   "--iters",str(a.iters),"--output",str(child)]
        if a.quick: command.append("--quick")
        pre = gpu_idle_gate(f"resblock-{index}-before",100,15)
        with log.open("w") as f:
            run = subprocess.run(command,cwd=ROOT,env=os.environ,stdout=f,stderr=subprocess.STDOUT)
        post = gpu_idle_gate(f"resblock-{index}-after",50,15)
        if run.returncode: raise RuntimeError(f"resblock {arm} failed; inspect {log}")
        data = json.loads(child.read_text())
        out["arms"].append({"index":index,"arm":arm,"data":data,"before":pre,"after":post})
        save(a.output,out)
    merged=[]
    for index,row in enumerate(cases("resblock",a.quick)):
        item={**row,"timings":{}}
        for direction in ("fwd","stack") if row["train"] else ("fwd",):
            times={}
            for arm in ("v9","v10"):
                times[arm]=statistics.median(t["event_ms"] for arow in out["arms"] if arow["arm"]==arm
                    for t in arow["data"]["cases"][index]["timings"][direction])
            item["timings"][direction]={**times,"speedup":times["v9"]/times["v10"]}
        merged.append(item)
    out["cases"]=merged
    out["source_after"]=frozen_artifacts()
    out["source_unchanged"]=out["source_before"]==out["source_after"]
    out["status"]="PASS" if out["source_unchanged"] else "SOURCE_CHANGED"
    save(a.output,out)
    print(json.dumps({"status":out["status"],"cases":merged}),flush=True)
    return 0 if out["status"]=="PASS" else 1

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite",choices=("coset","resblock"),default="coset")
    p.add_argument("--worker",choices=("v9","v10"))
    p.add_argument("--quick",action="store_true")
    p.add_argument("--iters",type=int,default=10)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.output=a.output.resolve()
    if not a.output.is_relative_to(ROOT) or a.iters<1: p.error("invalid output or iters")
    if a.suite=="coset": return coset_screen(a)
    return resblock_worker(a) if a.worker else resblock_abba(a)

if __name__=="__main__":
    raise SystemExit(main())
