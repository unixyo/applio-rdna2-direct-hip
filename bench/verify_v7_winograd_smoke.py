"""Focused GPU layout and offset-one checks for raw Winograd CPP bindings."""
import os
os.environ.setdefault("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1","0")
os.environ.setdefault("MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53","0")
os.environ.setdefault("MIOPEN_FIND_MODE","FAST")
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import torch
import torch.nn.functional as F
import applio_hip_cpp as C

torch.set_num_threads(1)
torch.manual_seed(7017)
rows=[]
def tensor(shape, offset):
    n=1
    for d in shape: n*=d
    return torch.randn(n+offset,device="cuda",dtype=torch.float16)[offset:].view(shape)
def err(a,b):
    return ((a.double()-b.double()).square().sum()/b.double().square().sum().clamp_min(1e-30)).sqrt().item()
with torch.no_grad():
    for m in (2,4):
        for offset in (0,1):
            for bias_enabled in (False,True):
                B,CI,CO,H,Q=2,3,5,5,3
                x=tensor((B,CI,H,Q),offset)
                w=tensor((CO,CI,5,1),offset)
                dy=tensor((B,CO,H,Q),offset)
                b=tensor((CO,),offset) if bias_enabled else None
                y=C.v7_c2d_fwd_winograd(x,w,b,1,2,m)
                ref=F.conv2d(x.float(),w.float(),None if b is None else b.float(),padding=(2,0))
                grads=C.v7_c2d_bwd_winograd(x,w,dy,1,2,True,True,True,m)
                rg=torch.ops.aten.convolution_backward.default(dy.float(),x.float(),w.float(),[CO],[1,1],[2,0],[1,1],False,[0,0],1,[True,True,True])
                old=C.c2d_bwd(x,w,dy,1,2,1,1,True,1)
                errors=[err(y,ref)]+[err(a,b) for a,b in zip(grads,rg)]
                row=dict(tile=m,offset=offset,bias=bias_enabled,errors=errors,
                         all_finite=bool(torch.isfinite(y).all()) and all(bool(torch.isfinite(g).all()) for g in grads),
                         db_bitexact=torch.equal(grads[2],old[2]),
                         no_grad_outputs=all(t is None for t in C.v7_c2d_bwd_winograd(x,w,dy,1,2,False,False,False,m)))
                row["pass"]=max(errors)<=.002 and row["all_finite"] and row["db_bitexact"] and row["no_grad_outputs"]
                rows.append(row)
out=ROOT/"results/v7_winograd_smoke.json"
out.write_text(json.dumps(dict(cases=rows,all_pass=all(r["pass"] for r in rows)),indent=2)+"\n")
print(json.dumps(rows,indent=2))
assert all(r["pass"] for r in rows)
