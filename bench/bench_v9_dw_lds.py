#!/usr/bin/env python3
"""Exact-bit v8 versus v9 32-KiB LDS dW benchmark, with symmetric ABBA."""
from __future__ import annotations
import argparse
import hashlib
import json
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

def check_layout():
    # Row-wise XOR is a bijection; it preserves each aligned group of four.
    for row in range(32):
        sw=8*(row>>3)
        assert sorted(c^sw for c in range(64))==list(range(64))
        for c in range(0,64,4):
            assert [(c+j)^sw for j in range(4)]==[(c^sw)+j for j in range(4)]
            assert (row*64+(c^sw))%4==0
    # At each scalar LDS-store instruction, all 32 lanes use distinct banks.
    old_max=new_max=0
    for warp in range(8):
      for u in range(8):
        old=[];new=[]
        for lane in range(32):
            tid=warp*32+lane
            ch=tid>>2;row=(tid&3)*8+u
            old.append((row*68+ch)%32)
            new.append((row*64+(ch^(8*(row>>3))))%32)
        old_max=max(old_max,max(old.count(b) for b in range(32)))
        new_max=max(new_max,max(new.count(b) for b in range(32)))
        assert len(set(new))==32
    assert old_max==4 and new_max==1
    return dict(status="PASS",old64_store_max_bank_multiplicity=old_max,
                new64_store_max_bank_multiplicity=new_max,
                lds_bytes64=32768,lds_bytes128=32768,
                all_int4_reads_16byte_aligned=True,
                all_channel_permutations_bijective=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--channels",default="128,64")
    p.add_argument("--kernels",default="3,7,11")
    p.add_argument("--dilations",default="1,3,5")
    p.add_argument("--warmup",type=int,default=6)
    p.add_argument("--iters",type=int,default=20)
    p.add_argument("--rounds",type=int,default=4)
    p.add_argument("--edge",action="store_true")
    p.add_argument("--cpu-layout-check",action="store_true")
    p.add_argument("--output",type=Path,default=ROOT/"results/v9_dw_lds_microbench.json")
    a=p.parse_args()
    layout=check_layout()
    if a.cpu_layout_check:
        print(json.dumps(layout))
        return 0
    channels=[int(x) for x in a.channels.split(",")]
    kernels=[int(x) for x in a.kernels.split(",")]
    dilations=[int(x) for x in a.dilations.split(",")]
    if not set(channels)<={64,128,256} or not set(kernels)<=set(KERNELS) or not set(dilations)<=set(DILATIONS):
        p.error("unsupported shape selection")
    if min(a.warmup,a.iters,a.rounds)<1:
        p.error("positive timing counts required")
    out=a.output.resolve()
    if not out.is_relative_to(ROOT):
        p.error("output must stay within dedicated workspace")
    out.parent.mkdir(parents=True,exist_ok=True)
    os.environ.update({
        "PYTHONDONTWRITEBYTECODE":"1","MIOPEN_FIND_MODE":"FAST",
        "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1":"0",
        "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53":"0","HSA_DISABLE_COREDUMP_ON_EXCEPTION":"1",
        "APPLIO_HIP_V9":"0","APPLIO_HIP_V9_DW_LDS":"0",
        "APPLIO_HIP_DW_V8":"0","APPLIO_HIP_DW_MULTIR":"1",
    })
    sys.path.insert(0,str(SRC))
    import torch
    import applio_hip_cpp as C
    torch.set_num_threads(1)
    files=[SRC/"rdna2_applio_full.hip",SRC/"v9_dw_lds.hip",SRC/"v9_dw_lds_cpp.h",
           SRC/"librdna2_applio_full.so",Path(C.__file__),SRC/"applio_hip_cpp.cpp",
           SRC/"applio_hip_hook.py",SRC/"applio_cast_fusion.py",
           SRC/"applio_gemm_tuning.py",Path(__file__)]
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    report=dict(status="RUNNING",schema="applio_v9_dw_lds_microbench",
        layout_proof=layout,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
        source_sha256={str(f.relative_to(ROOT)):sha(f) for f in files},
        nrmse_limit=.002,repeat_runs=16,requires_exact_v8_bits=True,
        mask_bit_definition="C_index*9+K_index*3+D_index; C=(256,128,64,32),K=(3,7,11),D=(1,3,5)",
        comparison="Same split count and fdot2 accumulation order; Half output bits must match exactly",
        production_routing_enabled=False,cases=[])
    def save():
        out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    def bits_eq(x,y):
        return x.shape==y.shape and x.dtype==y.dtype and torch.equal(x.view(torch.int16),y.view(torch.int16))
    def repeat16(fn):
        ref=fn().clone()
        for _ in range(15):
            if not bits_eq(ref,fn()):
                return False
        return True
    def nrmse(x,y):
        xf,yf=x.double(),y.double()
        return float((xf-yf).square().mean().sqrt()/yf.square().mean().sqrt().clamp_min(1e-30))
    def block(fn):
        torch.cuda.synchronize()
        e0,e1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        t=time.perf_counter()
        e0.record()
        for _ in range(a.iters):
            fn()
        e1.record();e1.synchronize()
        return dict(event_ms=e0.elapsed_time(e1)/a.iters,
                    host_wall_ms=(time.perf_counter()-t)*1000/a.iters)
    def abba(fn_a,fn_b):
        for _ in range(a.warmup):
            fn_a();fn_b()
        samples=[]
        for r in range(a.rounds):
            for pos,arm in enumerate(("A","B","B","A")):
                samples.append(dict(round=r,position=pos,arm=arm,**block(fn_a if arm=="A" else fn_b)))
        aa={k:statistics.median(z[k] for z in samples if z["arm"]=="A") for k in ("event_ms","host_wall_ms")}
        bb={k:statistics.median(z[k] for z in samples if z["arm"]=="B") for k in ("event_ms","host_wall_ms")}
        return dict(baseline=aa,candidate=bb,saved_ms=aa["event_ms"]-bb["event_ms"],
                    speedup=aa["event_ms"]/bb["event_ms"],blocks=samples)
    shapes=[]
    for ch in channels:
        T={64:6400,128:3200,256:320}[ch]
        for K in kernels:
          for D in dilations:
            split=4 if ch==64 or (ch==128 and K==3) else 2 if ch==128 else 1
            shapes.append((8,ch,T,K,D,split,False))
    if a.edge:
        shapes.extend([(4,64,149,11,5,4,True),(6,128,323,7,3,2,True),(1,128,321,3,5,1,True)])
    save()
    try:
      with torch.no_grad():
        for B,ch,T,K,D,split,edge in shapes:
            torch.manual_seed(280911+ch+K*100+D)
            x=torch.randn(B,ch,T,device="cuda",dtype=torch.float16)
            dy=(torch.randn(B,ch,T,device="cuda",dtype=torch.float32)*.1).half()
            w=torch.zeros(ch,ch,K,device="cuda",dtype=torch.float16)
            P=D*(K-1)//2
            base=lambda:C.c1d_bwd(x,w,dy,1,D,P,0,2,False,split)[1]
            candidate=lambda:C.v9_c1d_dw_lds(x,w,dy,D,split)
            ref=torch.nn.grad.conv1d_weight(x.float(),tuple(w.shape),dy.float(),padding=P,dilation=D)
            ba,ca=base(),candidate()
            finite=bool(torch.isfinite(ba).all()) and bool(torch.isfinite(ca).all()) and bool(torch.isfinite(ref).all())
            be=nrmse(ba,ref) if finite else None
            ce=nrmse(ca,ref) if finite else None
            exact=bits_eq(ba,ca)
            row=dict(B=B,C=ch,T=T,K=K,D=D,split_t=split,edge=edge,
                baseline_nrmse=be,candidate_nrmse=ce,all_finite=finite,
                bitwise_v8=exact,differing_half_bits=int((ba.view(torch.int16)!=ca.view(torch.int16)).sum()),
                baseline_repeat16=repeat16(base),candidate_repeat16=repeat16(candidate),
                baseline_production_uses_this_hip=(ch!=256 or K!=11),
                timing=abba(base,candidate))
            row["pass_gate"]=finite and be<=.002 and ce<=.002 and exact and row["baseline_repeat16"] and row["candidate_repeat16"]
            if not edge:
                row["mask_bit"]=CHANNELS.index(ch)*9+KERNELS.index(K)*3+DILATIONS.index(D)
            report["cases"].append(row);save()
            print(json.dumps({k:v for k,v in row.items() if k!="timing"}|
                dict(speedup=row["timing"]["speedup"],saved_ms=row["timing"]["saved_ms"])),flush=True)
            del x,dy,w,ref,ba,ca
        mask=0
        for row in report["cases"]:
            if (not row["edge"] and row["baseline_production_uses_this_hip"] and
                row["pass_gate"] and row["timing"]["saved_ms"]>0):
                mask|=1<<row["mask_bit"]
        report["strict_positive_microbench_mask"]=mask
        report["status"]="PASS" if all(r["pass_gate"] for r in report["cases"]) else "FAIL"
    except Exception as e:
        report["status"]="ERROR";report["error"]=f"{type(e).__name__}: {e}"
        raise
    finally:
        report["source_sha256_after"]={str(f.relative_to(ROOT)):sha(f) for f in files}
        report["source_unchanged"]=report["source_sha256_after"]==report["source_sha256"]
        save()
    print(json.dumps(dict(status=report["status"],cases=len(report["cases"]),mask=mask,output=str(out))),flush=True)
    return 0 if report["status"]=="PASS" and report["source_unchanged"] else 1

if __name__=="__main__":
    raise SystemExit(main())
