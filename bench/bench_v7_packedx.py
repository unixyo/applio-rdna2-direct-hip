"""Packing-inclusive benchmark for the final V7 packed-X implicit candidate.

Default cases are production C128 K7/K11, D1. --full adds D3/D5;
--mpd adds three actual MPD S1 periods. No applio-lab files are changed.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1", "0")
os.environ.setdefault("MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53", "0")
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from bench_v7_implicit import bench, err
import applio_hip_cpp as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--mpd", action="store_true")
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--output", default="results/v7_packedx.json")
    args = ap.parse_args()
    assert args.iters > 0
    torch.manual_seed(73182)
    so = ROOT / "src/librdna2_applio_full.so"
    lib = ctypes.CDLL(str(so))
    vp, ci = ctypes.c_void_p, ctypes.c_int
    packed_fn = lib.v7_c1d_packedx_launch
    packed_fn.argtypes = [vp] * 6 + [ci] * 9 + [vp]
    packed_fn.restype = ci
    implicit_fn = lib.v7_c1d_implicit_launch
    implicit_fn.argtypes = [vp] * 5 + [ci] * 9 + [vp]
    implicit_fn.restype = ci
    stream = vp(torch.cuda.current_stream().cuda_stream)
    cases = [(128, 3200, r, d, False)
             for r in (7, 11) for d in ((1, 3, 5) if args.full else (1,))]
    if args.mpd:
        cases += [(1024, ((12800 + 81*q - 1) // (81*q))*q, 5, q, True)
                  for q in (2, 17, 23)]

    rows = []
    report = {
        "schema": "v7_packedx_inclusive",
        "so_sha256": hashlib.sha256(so.read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "timing_scope": "X pack plus W pack plus compute included",
        "args": vars(args), "rows": rows, "complete": False,
    }
    dest = Path(args.output)
    if not dest.is_absolute():
        dest = ROOT / dest
    dest.parent.mkdir(parents=True, exist_ok=True)

    def save():
        dest.write_text(json.dumps(report, indent=2) + "\n")

    for channels, temporal, kernel, dilation, mpd in cases:
        batch = 8
        padding = dilation * (kernel - 1) // 2
        x = torch.randn(batch, channels, temporal, device="cuda", dtype=torch.float16)
        w = torch.randn(channels, channels, kernel, device="cuda", dtype=torch.float16)
        dy = torch.randn_like(x)
        bias = torch.randn(channels, device="cuda", dtype=torch.float16)
        wpack = torch.empty_like(w)
        xpack = torch.empty_like(x)
        out = torch.empty_like(x)
        reference = [
            F.conv1d(x.float(), w.float(), bias.float(),
                     padding=padding, dilation=dilation),
            torch.ops.aten.convolution_backward.default(
                dy.float(), x.float(), w.float(), None,
                [1], [padding], [dilation], False, [0], 1,
                [True, False, False])[0],
        ]
        for dx in (0, 1):
            inp = dy if dx else x
            common = (batch, channels, channels, temporal,
                      kernel, dilation, padding, dx)

            def actual():
                if mpd:
                    xx = x.view(batch, channels, temporal // dilation, dilation)
                    ww = w.view(channels, channels, kernel, 1)
                    dd = dy.view_as(xx)
                    if dx:
                        return C.c2d_bwd(xx, ww, dd, 1, (kernel-1)//2,
                                         1, 0, False, 1)[0]
                    return C.c2d_fwd(xx, ww, bias, 1, (kernel-1)//2, 1)
                if dx:
                    return C.c1d_bwd(x, w, dy, 1, dilation, padding,
                                     1, 0, False, 1)[0]
                return C.c1d_fwd(x, w, bias, 1, dilation, padding, 1)

            def old(variant):
                rc = implicit_fn(
                    inp.data_ptr(), w.data_ptr(), None if dx else bias.data_ptr(),
                    out.data_ptr(), wpack.data_ptr(), *common, variant, stream)
                if rc:
                    raise RuntimeError(f"old implicit rc={rc}")
                return out

            def candidate(variant):
                rc = packed_fn(
                    inp.data_ptr(), w.data_ptr(), None if dx else bias.data_ptr(),
                    out.data_ptr(), wpack.data_ptr(), xpack.data_ptr(),
                    *common, variant, stream)
                if rc:
                    raise RuntimeError(f"packed-X rc={rc}")
                return out

            base = actual().reshape_as(out)
            base_error = err(base, reference[dx])
            assert base_error <= 0.002, base_error
            before = bench(actual, args.iters)
            old_times = {str(v): bench(lambda: old(v), args.iters) for v in (1, 3)}
            variants = []
            for variant in (0, 1):
                candidate(variant)
                torch.cuda.synchronize()
                e = err(out, reference[dx])
                ebase = err(out, base)
                ms = bench(lambda: candidate(variant), args.iters)
                variants.append({
                    "variant": variant, "bm": 128 if variant == 0 else 64,
                    "ms": ms, "nrmse_fp32": e, "nrmse_production": ebase,
                    "pass": e <= 0.002 and ebase <= 0.002,
                })
            after = bench(actual, args.iters)
            base_ms = (before + after) / 2
            good = [v for v in variants if v["pass"]]
            best = min(good, key=lambda v: v["ms"]) if good else None
            row = {
                "shape": [batch, channels, channels, temporal, kernel, dilation, padding],
                "mpd": mpd, "direction": "dx" if dx else "fwd",
                "baseline_backend": "production_bgemm",
                "baseline_nrmse_fp32": base_error,
                "baseline_ms_before": before, "baseline_ms_after": after,
                "baseline_ms": base_ms, "old_implicit_ms": old_times,
                "xpack_bytes": xpack.numel() * xpack.element_size(),
                "wpack_bytes": wpack.numel() * wpack.element_size(),
                "variants": variants, "best": best,
            }
            if best:
                row["best_speedup"] = base_ms / best["ms"]
            rows.append(row)
            save()
            print(json.dumps(row), flush=True)
        del x, w, dy, bias, wpack, xpack, out, reference, base

    report["complete"] = True
    report["all_pass"] = all(v["pass"] for r in rows for v in r["variants"])
    save()
    print(f"Saved {dest}; all_pass={report['all_pass']}", flush=True)
    if not report["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
