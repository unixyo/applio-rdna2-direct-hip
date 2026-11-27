"""Focused packed-implicit Conv1d fwd/dX parity and inclusive launch timing."""
import argparse, ctypes, json, os, sys, statistics
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import applio_hip_cpp as C

def err(a,b):
    return float((a.double()-b.double()).square().mean().sqrt()/(b.double().square().mean().sqrt()+1e-12))
def bench(fn,n=12):
    for _ in range(3): fn()
    vals=[]
    for _ in range(3):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n): fn()
        b.record();b.synchronize();vals.append(a.elapsed_time(b)/n)
    return statistics.median(vals)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",default="results/v7_implicit_first.json")
    ap.add_argument("--full",action="store_true")
    ap.add_argument("--mpd",action="store_true")
    ap.add_argument("--variants",default="0,1,2,3,4,5,6,7")
    args=ap.parse_args()
    torch.manual_seed(2307)
    lib=ctypes.CDLL(str(ROOT/"src/librdna2_applio_full.so"))
    f=lib.v7_c1d_implicit_launch
    f.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*9+[ctypes.c_void_p]
    f.restype=ctypes.c_int
    cases=[(128,128,3200,3,1),(128,128,3200,7,1),(128,128,3200,11,1),
           (256,256,320,3,1),(256,256,320,11,1),(192,384,148,5,1),
           (64,64,6400,7,1),(32,32,12800,11,1)]
    if args.full:
        cases += [(128,128,3200,r,d) for r in (3,7,11) for d in (3,5)]
        cases += [(256,256,320,r,d) for r in (3,7,11) for d in (3,5)]
    if args.mpd:
        cases=[(1024,1024,((12800+81*q-1)//(81*q))*q,5,q) for q in (2,3,5,7,11,17,23,37)]
    rows=[]
    for ci,co,t,k,d in cases:
        b=8;p=d*(k-1)//2
        x=torch.randn(b,ci,t,device="cuda",dtype=torch.float16)
        w=torch.randn(co,ci,k,device="cuda",dtype=torch.float16)
        dy=torch.randn(b,co,t,device="cuda",dtype=torch.float16)
        bias=torch.randn(co,device="cuda",dtype=torch.float16)
        pack=torch.empty_like(w)
        stream=ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        refs=[F.conv1d(x.float(),w.float(),bias.float(),padding=p,dilation=d),
              torch.ops.aten.convolution_backward.default(dy.float(),x.float(),w.float(),None,[1],[p],[d],False,[0],1,[True,False,False])[0]]
        for dx in (0,1):
            inp=dy if dx else x
            out=torch.empty((b,ci if dx else co,t),device="cuda",dtype=torch.float16)
            def run(v):
                rc=f(inp.data_ptr(),w.data_ptr(),None if dx else bias.data_ptr(),out.data_ptr(),pack.data_ptr(),
                     b,ci,co,t,k,d,p,dx,v,stream)
                if rc: raise RuntimeError(rc)
            def old(mode):
                if args.mpd:
                    xx=x.view(b,ci,t//d,d);ww=w.view(co,ci,k,1);dd=dy.view(b,co,t//d,d)
                    if dx: return C.c2d_bwd(xx,ww,dd,1,(k-1)//2,mode,0,False,1)[0]
                    return C.c2d_fwd(xx,ww,bias,1,(k-1)//2,mode)
                if dx: return C.c1d_bwd(x,w,dy,1,d,p,mode,0,False,1)[0]
                return C.c1d_fwd(x,w,bias,1,d,p,mode)
            row={"shape":[b,ci,co,t,k,d],"direction":"dx" if dx else "fwd",
                 "bgemm_ms":bench(lambda:old(1)),"old_direct_ms":bench(lambda:old(2)),"variants":[]}
            for v in map(int,args.variants.split(",")):
                run(v);e=err(out,refs[dx])
                tm=bench(lambda:run(v))
                row["variants"].append({"v":v,"ms":tm,"nrmse":e})
                assert e<=.002,row
            rows.append(row);print(json.dumps(row),flush=True)
        del x,w,dy,refs,pack,out,bias
    dest=ROOT/args.output;dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps({"cases":rows,"torch":torch.__version__},indent=2)+"\n")
if __name__=="__main__": main()
