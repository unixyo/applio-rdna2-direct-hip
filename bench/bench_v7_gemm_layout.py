"""Inclusive, paired GEMM-layout benchmark against existing C++ BGEMM paths.

Default: the eight MPD 1024->1024, K=(5,1), stride=1 forward shapes.
All timed calls include output allocation, im2col/col2im, GEMM, transposes,
and bias work. Each pair uses the same input tensors and alternating order.
No hook or training policy is changed by this microbenchmark.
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

# Match the training gate's reference-solver exclusions.
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1", "0")
os.environ.setdefault("MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53", "0")

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import applio_hip_cpp as C


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def nrmse(a, b):
    a, b = a.detach().double(), b.detach().double()
    return float(((a - b).square().mean().sqrt()
                  / (b.square().mean().sqrt() + 1e-12)).item())


def validate_pair(base, candidate, ref):
    if isinstance(ref, torch.Tensor):
        base, candidate, ref = (base,), (candidate,), (ref,)
    rows = []
    for old, new, fp32 in zip(base, candidate, ref):
        if fp32 is None:
            continue
        finite = bool(torch.isfinite(old).all().item()
                      and torch.isfinite(new).all().item()
                      and torch.isfinite(fp32).all().item())
        a, b, cross = nrmse(old, fp32), nrmse(new, fp32), nrmse(new, old)
        row = {"baseline_fp32_nrmse": a, "candidate_fp32_nrmse": b,
               "candidate_baseline_nrmse": cross, "finite": finite}
        assert finite and math.isfinite(a) and math.isfinite(b), row
        assert a <= 0.002 and b <= 0.002, row
        rows.append(row)
    return rows


def time_call(fn, iters):
    start, end = (torch.cuda.Event(enable_timing=True),
                  torch.cuda.Event(enable_timing=True))
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def paired_bench(base, candidate, warmup, samples, iters):
    # Warm both code paths, scratch capacities, and each GEMM orientation.
    for _ in range(warmup):
        base()
        candidate()
    torch.cuda.synchronize()
    raw = {"baseline": [], "candidate": []}
    pairs = []
    for i in range(samples):
        order = (("baseline", base), ("candidate", candidate))
        if i & 1:
            order = order[::-1]
        pair = {}
        for name, fn in order:
            pair[name] = time_call(fn, iters)
            raw[name].append(pair[name])
        pair["order"] = [name for name, _ in order]
        pairs.append(pair)
    baseline = statistics.median(raw["baseline"])
    candidate_ms = statistics.median(raw["candidate"])
    return {
        "baseline_ms": baseline, "candidate_ms": candidate_ms,
        "speedup": baseline / candidate_ms,
        "saved_ms": baseline - candidate_ms,
        "paired_speedup_median": statistics.median(
            p["baseline"] / p["candidate"] for p in pairs),
        "baseline_range_ms": [min(raw["baseline"]), max(raw["baseline"])],
        "candidate_range_ms": [min(raw["candidate"]), max(raw["candidate"])],
        "pairs": pairs,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", choices=("c2d", "c1d"), default="c2d")
    ap.add_argument("--periods", default="2,3,5,7,11,17,23,37")
    ap.add_argument("--ci", type=int, default=1024)
    ap.add_argument("--co", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--kernel", type=int, default=5)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--dilation", type=int, default=1)
    ap.add_argument("--length", type=int, default=3200,
                    help="Conv1d input length; MPD height is derived from period.")
    ap.add_argument("--height", type=int, default=None,
                    help="Override derived MPD input height for earlier layers.")
    ap.add_argument("--directions", default="fwd",
                    help="Comma-separated fwd,dx,dw,bwd; bwd includes dx,dw,db.")
    ap.add_argument("--no-bias", action="store_true")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--output", default="results/v7_gemm_layout.json")
    args = ap.parse_args()
    assert args.samples >= 2 and args.samples % 2 == 0, "Use even samples for balanced order."
    assert args.warmup >= 1 and args.iters >= 1
    assert min(args.ci, args.co, args.batch, args.kernel, args.stride, args.dilation) > 0
    directions = args.directions.split(",")
    assert directions and all(d in ("fwd", "dx", "dw", "bwd") for d in directions)
    assert args.family == "c1d" or args.dilation == 1
    periods = list(map(int, args.periods.split(","))) if args.family == "c2d" else [1]
    assert all(q > 0 for q in periods)
    torch.manual_seed(2707)
    torch.set_num_threads(1)
    report = {
        "torch": torch.__version__, "device": torch.cuda.get_device_name(),
        "args": vars(args), "sources": {},
        "timing": "GPU events around full allocating C++ calls; alternating AB/BA samples",
        "cases": [],
    }
    for path in (ROOT / "src/v7_gemm_layout.hip",
                 ROOT / "src/v7_gemm_layout_cpp.h",
                 ROOT / "src/rdna2_applio_full.hip",
                 ROOT / "src/applio_hip_cpp.cpp",
                 ROOT / "src/librdna2_applio_full.so",
                 Path(C.__file__)):
        report["sources"][str(path.relative_to(ROOT))] = file_sha(path)
    dest = ROOT / args.output
    dest.parent.mkdir(parents=True, exist_ok=True)
    for q in periods:
        b, ci, co, r, s, d = (args.batch, args.ci, args.co, args.kernel,
                              args.stride, args.dilation)
        h = (args.height if args.height is not None
             else (12800 + 81 * q - 1) // (81 * q)) if args.family == "c2d" else args.length
        p = d * (r - 1) // 2
        ho = (h + 2 * p - d * (r - 1) - 1) // s + 1
        assert h > 0 and ho > 0
        ishape = (b, ci, h, q) if args.family == "c2d" else (b, ci, h)
        wshape = (co, ci, r, 1) if args.family == "c2d" else (co, ci, r)
        oshape = (b, co, ho, q) if args.family == "c2d" else (b, co, ho)
        x = torch.randn(ishape, device="cuda", dtype=torch.float16)
        w = torch.randn(wshape, device="cuda", dtype=torch.float16)
        dy = torch.randn(oshape, device="cuda", dtype=torch.float16)
        bias = None if args.no_bias else torch.randn(co, device="cuda", dtype=torch.float16)
        use2d = args.family == "c2d"
        strides, pads, dilations = ([s, 1], [p, 0], [d, 1]) if use2d else ([s], [p], [d])
        forward = F.conv2d if use2d else F.conv1d
        for direction in directions:
            if direction == "fwd":
                ref = forward(x.float(), w.float(),
                              None if bias is None else bias.float(),
                              stride=strides, padding=pads, dilation=dilations)
                if use2d:
                    base = lambda: C.c2d_fwd(x, w, bias, s, p, 1)
                    new = lambda: C.v7_c2d_fwd_layout(x, w, bias, s, p)
                else:
                    base = lambda: C.c1d_fwd(x, w, bias, s, d, p, 1)
                    new = lambda: C.v7_c1d_fwd_layout(x, w, bias, s, d, p)
            else:
                nx, nw, nb = direction in ("dx", "bwd"), direction in ("dw", "bwd"), direction == "bwd"
                ref = torch.ops.aten.convolution_backward.default(
                    dy.float(), x.float(), w.float(), [co], strides, pads, dilations,
                    False, [0] * len(strides), 1, [nx, nw, nb])
                if use2d:
                    base = lambda: C.c2d_bwd(x, w, dy, s, p, int(nx), int(nw), nb, 1)
                    new = lambda: C.v7_c2d_bwd_layout(x, w, dy, s, p, nx, nw, nb)
                else:
                    base = lambda: C.c1d_bwd(x, w, dy, s, d, p, int(nx), int(nw), nb, 1)
                    new = lambda: C.v7_c1d_bwd_layout(x, w, dy, s, d, p, nx, nw, nb)
            parity = validate_pair(base(), new(), ref)
            del ref
            row = {"family": args.family, "period": q, "input": ishape,
                   "weight": wshape, "output": oshape, "stride": s, "dilation": d,
                   "padding": p, "direction": direction, "parity": parity}
            row.update(paired_bench(base, new, args.warmup, args.samples, args.iters))
            report["cases"].append(row)
            print(json.dumps(row), flush=True)
            # Preserve completed cases even if a later shape fails.
            dest.write_text(json.dumps(report, indent=2) + "\n")
        del x, w, dy, bias
    print(json.dumps({"output": str(dest), "cases": len(report["cases"])}), flush=True)


if __name__ == "__main__":
    main()
