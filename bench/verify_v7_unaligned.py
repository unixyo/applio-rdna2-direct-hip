"""Focused regression for implicit variants 1/3 with unaligned contiguous Half views."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys

os.environ["APPLIO_HIP_IMPLICIT"] = "1"
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1", "0")
os.environ.setdefault("MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53", "0")

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import applio_hip_cpp as C


def nrmse(a, b):
    a, b = a.double(), b.double()
    return float(((a-b).square().mean().sqrt() /
                  (b.square().mean().sqrt()+1e-12)).item())


def unaligned(shape):
    count = math.prod(shape)
    raw = torch.randn(count+1, device="cuda", dtype=torch.float16)
    view = raw[1:].view(shape)
    assert view.is_contiguous() and view.storage_offset() == 1
    assert view.data_ptr() % 16 != 0
    return view


def main():
    torch.manual_seed(270712)
    torch.set_num_threads(1)
    rows = []
    for c, t, k, d in ((32, 12800, 7, 3), (128, 3200, 3, 5)):
        b, s, p = 8, 1, d*(k-1)//2
        x, dy = unaligned((b,c,t)), unaligned((b,c,t))
        xa, dya = x.clone(), dy.clone()
        assert xa.data_ptr() % 16 == 0 and dya.data_ptr() % 16 == 0
        w = torch.randn(c,c,k, device="cuda", dtype=torch.float16)
        bias = torch.randn(c, device="cuda", dtype=torch.float16)
        y = C.c1d_fwd(x,w,bias,s,d,p,2)
        ya = C.c1d_fwd(xa,w,bias,s,d,p,2)
        dx = C.c1d_bwd(x,w,dy,s,d,p,2,0,False,1)[0]
        dxa = C.c1d_bwd(xa,w,dya,s,d,p,2,0,False,1)[0]
        ref_y = F.conv1d(x.float(),w.float(),bias.float(),stride=s,padding=p,dilation=d)
        ref_dx = torch.ops.aten.convolution_backward.default(
            dy.float(),x.float(),w.float(),None,[s],[p],[d],False,[0],1,[True,False,False])[0]
        row = {
            "shape": [b,c,t], "kernel": k, "dilation": d,
            "implicit_variant": 1 if c == 128 else 3,
            "x_storage_offset": x.storage_offset(), "dy_storage_offset": dy.storage_offset(),
            "x_pointer_mod16": x.data_ptr()%16, "dy_pointer_mod16": dy.data_ptr()%16,
            "fwd_bitwise_aligned": torch.equal(y,ya),
            "dx_bitwise_aligned": torch.equal(dx,dxa),
            "fwd_fp32_nrmse": nrmse(y,ref_y), "dx_fp32_nrmse": nrmse(dx,ref_dx),
            "finite": all(torch.isfinite(v).all().item() for v in (y,ya,dx,dxa,ref_y,ref_dx)),
        }
        assert row["finite"] and row["fwd_bitwise_aligned"] and row["dx_bitwise_aligned"], row
        assert row["fwd_fp32_nrmse"] <= 0.002 and row["dx_fp32_nrmse"] <= 0.002, row
        rows.append(row)
        print(json.dumps(row), flush=True)
    paths = (ROOT/"src/v7_implicit.hip", ROOT/"src/applio_hip_cpp.cpp",
             ROOT/"src/librdna2_applio_full.so", Path(C.__file__))
    report = {
        "passed": True, "torch": torch.__version__, "device": torch.cuda.get_device_name(),
        "APPLIO_HIP_IMPLICIT": os.environ["APPLIO_HIP_IMPLICIT"],
        "sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "cases": rows,
    }
    dest = ROOT/"results/v7_unaligned_regression.json"
    dest.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
