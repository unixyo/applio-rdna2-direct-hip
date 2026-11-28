#!/usr/bin/env python3
"""One-case diagnostic of nonlinear sign sensitivity; records all comparators."""
from __future__ import annotations
import argparse,json,os,subprocess,sys,traceback
from pathlib import Path
from v10_harness_common import (REPO_DIR,SRC_DIR,inside_repo,preset_environment,
                                isolated_environment,frozen_artifacts,gpu_idle_gate)


def worker(mode,dst,shape):
    import math
    import torch
    import torch.nn.functional as F
    import applio_hip_cpp as C
    import applio_hip_hook as H
    from applio_gemm_tuning import install_gemm_tuning,tuning_state
    install_gemm_tuning()
    if mode in ("v9","v10"):
        H.install_direct_hip_conv()
    torch.manual_seed(10103)
    dev=torch.device("cuda:0")
    B,channels,T,K=shape
    x=(torch.randn(B,channels,T,device=dev)*0.2).half()
    x.flatten()[:4]=torch.tensor([0.0,-0.0,2**-14,-2**-14],device=dev,dtype=torch.float16)
    x=(x.float() if mode=="fp32" else x).detach().requires_grad_()
    tensors=[x]
    convs=[]
    for D in (1,1,3,1,5,1):
        w=(torch.randn(channels,channels,K,device=dev)/math.sqrt(channels*K)*0.3).half().float()
        b=(torch.randn(channels,device=dev)*0.02).half().float()
        # Keep random number sequence identical to the original failed case.
        tensors.extend((w.requires_grad_(),b.requires_grad_()))
    dy=(torch.randn(B,channels,T,device=dev)*0.1).half()
    # Determine the framework's actual Half scalar semantics without guessing
    # from host source or changing any candidate acceptance criterion.
    probe=torch.linspace(-8,8,32768,device=dev).half().requires_grad_()
    probe_grad=torch.linspace(-4,4,32768,device=dev).half()
    native_phi=F.leaky_relu(probe,0.1)
    native_phi.backward(probe_grad)
    native_phi=native_phi.detach()
    pfloat=probe.detach().float()
    half_slope=float(torch.tensor(0.1,dtype=torch.float16).float())
    float_phi=torch.where(pfloat>0,pfloat,pfloat*0.1).half()
    half_phi=torch.where(pfloat>0,pfloat,pfloat*half_slope).half()
    float_grad=(probe_grad.float()*torch.where(pfloat>0,1.0,0.1)).half()
    half_grad=(probe_grad.float()*torch.where(pfloat>0,1.0,half_slope)).half()
    slope={"half_0_1_value":half_slope,
           "forward_float_slope_bit_mismatches":int((native_phi.view(torch.int16)!=float_phi.view(torch.int16)).sum()),
           "forward_half_slope_bit_mismatches":int((native_phi.view(torch.int16)!=half_phi.view(torch.int16)).sum()),
           "backward_float_slope_bit_mismatches":int((probe.grad.view(torch.int16)!=float_grad.view(torch.int16)).sum()),
           "backward_half_slope_bit_mismatches":int((probe.grad.view(torch.int16)!=half_grad.view(torch.int16)).sum()),
           "forward_float_slope_max_abs":float((native_phi-float_phi).abs().max()),
           "forward_half_slope_max_abs":float((native_phi-half_phi).abs().max())}
    del probe,probe_grad,native_phi,pfloat,float_phi,half_phi,float_grad,half_grad
    if mode=="v10":
        config=[]
        for D in (1,1,3,1,5,1):
            p=H._select_conv1d_plan(B,channels,channels,T,K,1,D,D*((K-1)//2),None)
            if p is None:p={"fwd":"nat","dx":"nat","dw":"nat","split_t":1}
            modes={"bgemm":1,"hip":2,"nat":3}
            config.extend((D,modes[p["fwd"]],modes[p["dx"]],modes[p["dw"]],p["split_t"]))
        y=C.v10_resblock(tensors,[None]*6,config)
    else:
        # Construct modules without consuming CUDA RNG; the supplied tensors
        # above contain the exact shared test values.
        for j,D in enumerate((1,1,3,1,5,1)):
            m=torch.nn.Conv1d(channels,channels,K,padding=D*((K-1)//2),dilation=D,device="meta")
            m.weight=torch.nn.Parameter(tensors[1+2*j])
            m.bias=torch.nn.Parameter(tensors[2+2*j])
            tensors[1+2*j]=m.weight;tensors[2+2*j]=m.bias
            convs.append(m)
        def run():
            z=x
            for j in range(3):
                z=convs[2*j+1](F.leaky_relu(convs[2*j](F.leaky_relu(z,0.1)),0.1))+z
            return z
        if mode=="fp32":y=run()
        else:
            with torch.amp.autocast("cuda",dtype=torch.float16):y=run()
    y.backward(dy.float() if mode=="fp32" else dy)
    payload={"mode":mode,"shape":[B,channels,T,K],"out":y.detach().float().cpu(),
             "grads":[t.grad.detach().float().cpu() for t in tensors],
             "tensors":[t.detach().float().cpu() for t in tensors],
             "gradient":dy.float().cpu(),"artifacts":frozen_artifacts(),
             "tuning":tuning_state(),"profile":C.v10_profile(),"half_slope":slope}
    torch.save(payload,dst)
    print(mode,"complete",flush=True)
    C.release_scratch()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",choices=("fp32","native_fp16","v9","v10"))
    p.add_argument("--output",default="results/v10/block_diagnostic01/summary.json")
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--channels",type=int,default=256)
    p.add_argument("--length",type=int,default=320)
    p.add_argument("--kernel",type=int,choices=(3,7,11),default=3)
    a=p.parse_args()
    dst=inside_repo(REPO_DIR/a.output);dst.parent.mkdir(parents=True,exist_ok=True)
    if a.worker:
        worker(a.worker,dst,(a.batch,a.channels,a.length,a.kernel));return
    import torch
    frozen=frozen_artifacts();payloads={};meta={}
    for mode in ("fp32","native_fp16","v9","v10"):
        env=dict(os.environ)
        env.update(preset_environment(mode if mode in ("v9","v10") else "v1",env))
        env["APPLIO_DIRECT_HIP"]="0"
        env["APPLIO_DIR"]=str(REPO_DIR/"runtime/applio")
        env["PYTHONPATH"]=str(SRC_DIR)+os.pathsep+str(REPO_DIR/"runtime/applio")
        isolated_environment(env,REPO_DIR/"runtime/v10_block_diag")
        output=dst.parent/(mode+".pt");log=dst.parent/(mode+".log")
        before=gpu_idle_gate(mode+":before",100)
        with log.open("w") as f:
            rc=subprocess.call([sys.executable,"-B",str(Path(__file__)),"--worker",mode,
                                "--output",str(output),"--batch",str(a.batch),"--channels",str(a.channels),
                                "--length",str(a.length),"--kernel",str(a.kernel)],
                                env=env,cwd=REPO_DIR,stdout=f,stderr=subprocess.STDOUT)
        after=gpu_idle_gate(mode+":after",50,wait_seconds=10)
        assert rc==0,(mode,rc,str(log))
        payloads[mode]=torch.load(output,map_location="cpu",weights_only=False)
        assert payloads[mode]["artifacts"]==frozen and frozen_artifacts()==frozen
        meta[mode]={"gpu":{"before":before,"after":after},"tuning":payloads[mode]["tuning"],
                    "profile":payloads[mode]["profile"],"half_slope":payloads[mode]["half_slope"]}
    ref=payloads["fp32"]
    for mode,record in payloads.items():
        assert all(torch.equal(x,y) for x,y in zip(record["tensors"],ref["tensors"]))
        assert torch.equal(record["gradient"],ref["gradient"])
    def nr(x,y):
        x,y=x.double(),y.double()
        return float(((x-y).square().mean().sqrt()/y.square().mean().sqrt().clamp_min(1e-12)).item())
    result={"artifacts":frozen,"shape":ref["shape"],"identical_inputs_and_gradient":True,"comparisons":{},"workers":meta}
    names=["dx"]+[("dw" if i%2==1 else "db")+str((i-1)//2) for i in range(1,13)]
    for a,b in (("native_fp16","fp32"),("v9","fp32"),("v10","fp32"),
                ("v10","native_fp16"),("v10","v9")):
        x,y=payloads[a],payloads[b]
        errors={"fwd":nr(x["out"],y["out"])}
        errors.update({n:nr(u,v) for n,u,v in zip(names,x["grads"],y["grads"])})
        result["comparisons"][a+"_vs_"+b]={"nrmse_raw":errors,
              "max_nrmse_raw":max(errors.values()),"all_le_0002":all(e<=0.002 for e in errors.values())}
    dst.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["comparisons"],indent=2),flush=True)


if __name__=="__main__":main()
