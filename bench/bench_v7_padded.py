"""Compare padded-N GEMM with production C++ mode 1, including all transforms.

Default: eight MPD 1024->1024 K5 stride-1 periods, alignments 128/256,
all four fwd/dx/dw/bwd timing scopes. Same padded extent is measured once.
Use --ci 512 --co 1024 --stride 3 for the preceding MPD stage.
No dispatch or training policy is changed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

# A separate tuning experiment must opt in explicitly before process startup.
os.environ.setdefault("PYTORCH_TUNABLEOP_ENABLED", "0")
os.environ.setdefault("PYTORCH_TUNABLEOP_TUNING", "0")
os.environ.setdefault("PYTORCH_TUNABLEOP_RECORD_UNTUNED", "0")

from bench_v7_gemm_layout import (
    C, F, ROOT, file_sha, paired_bench, torch, validate_pair,
)


def checked_parity(base, candidate, ref, unpadded):
    olds = (base,) if isinstance(base, torch.Tensor) else base
    news = (candidate,) if isinstance(candidate, torch.Tensor) else candidate
    refs = (ref,) if isinstance(ref, torch.Tensor) else ref
    assert len(olds) == len(news) == len(refs)
    for old, new, fp32 in zip(olds, news, refs):
        if fp32 is None:
            assert old is None and new is None, "unrequested gradient was returned"
        else:
            assert old.dtype == new.dtype == torch.float16
            assert old.shape == new.shape == fp32.shape
            if unpadded:
                assert torch.equal(old, new), "Npad==N control changed output bits"
    rows = validate_pair(base, candidate, ref)
    for row in rows:
        assert row["candidate_baseline_nrmse"] <= 0.002, row
    return rows


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--family", choices=("c2d", "c1d"), default="c2d")
    ap.add_argument("--periods", default="2,3,5,7,11,17,23,37")
    ap.add_argument("--aligns", "--alignments", default="128,256")
    ap.add_argument("--ci", type=int, default=1024)
    ap.add_argument("--co", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--kernel", type=int, default=5)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--dilation", type=int, default=1)
    ap.add_argument("--length", type=int, default=3200)
    ap.add_argument("--height", type=int)
    ap.add_argument("--padding", type=int)
    ap.add_argument("--directions", default="fwd,dx,dw,bwd")
    ap.add_argument("--no-bias", action="store_true")
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--output", default="results/v7_padded.json")
    args = ap.parse_args()
    assert args.samples >= 2 and args.samples % 2 == 0
    assert args.warmup >= 1 and args.iters >= 1
    assert min(args.ci, args.co, args.batch, args.kernel, args.stride, args.dilation) > 0
    assert args.family == "c1d" or args.dilation == 1
    aligns = list(dict.fromkeys(map(int, args.aligns.split(","))))
    assert aligns and all(1 <= a <= 65536 for a in aligns)
    directions = args.directions.split(",")
    assert directions and all(d in ("fwd", "dx", "dw", "db", "none", "bwd") for d in directions)
    periods = list(map(int, args.periods.split(","))) if args.family == "c2d" else [1]
    assert periods and all(q > 0 for q in periods)
    for name in ("v7_c2d_fwd_padded", "v7_c2d_bwd_padded",
                 "v7_c1d_fwd_padded", "v7_c1d_bwd_padded"):
        assert hasattr(C, name), f"Missing {name}: build the new extension first"
    torch.manual_seed(2711)
    torch.set_num_threads(1)
    report = {
        "schema": "v7_padded_N_vs_production_mode1",
        "torch": torch.__version__, "device": torch.cuda.get_device_name(),
        "args": vars(args), "sources": {},
        "timing": "Full allocating C++ call, transforms, GEMM, bias; paired AB/BA GPU events",
        "precision": "FP16 GEMM output before bias; FP32 col2im and db reduction",
        "cases": [],
    }
    for path in (
        ROOT / "src/v7_gemm_padded.hip", ROOT / "src/v7_gemm_padded_cpp.h",
        ROOT / "src/rdna2_applio_full.hip", ROOT / "src/applio_hip_cpp.cpp",
        ROOT / "src/librdna2_applio_full.so", Path(C.__file__),
        Path(__file__).resolve(), ROOT / "bench/bench_v7_gemm_layout.py",
    ):
        report["sources"][str(path.relative_to(ROOT))] = file_sha(path)
    dest = ROOT / args.output
    dest.parent.mkdir(parents=True, exist_ok=True)
    for q in periods:
        b, ci, co, r, s, d = (
            args.batch, args.ci, args.co, args.kernel, args.stride, args.dilation,
        )
        divisor = {(1, 32, 3): 1, (32, 128, 3): 3, (128, 512, 3): 9,
                   (512, 1024, 3): 27, (1024, 1024, 1): 81}.get((ci, co, s), 81)
        h = ((args.height if args.height is not None else (12800 + divisor * q - 1) // (divisor * q))
             if args.family == "c2d" else args.length)
        p = args.padding if args.padding is not None else d * (r - 1) // 2
        ho = (h + 2 * p - d * (r - 1) - 1) // s + 1
        assert h > 0 and ho > 0 and p >= 0
        use2d = args.family == "c2d"
        ishape = (b, ci, h, q) if use2d else (b, ci, h)
        wshape = (co, ci, r, 1) if use2d else (co, ci, r)
        oshape = (b, co, ho, q) if use2d else (b, co, ho)
        nt = b * ho * q
        unique_pads = {}
        for align in aligns:
            npad = ((nt + align - 1) // align) * align
            unique_pads.setdefault(npad, []).append(align)
        x = torch.randn(ishape, device="cuda", dtype=torch.float16)
        w = torch.randn(wshape, device="cuda", dtype=torch.float16)
        dy = torch.randn(oshape, device="cuda", dtype=torch.float16)
        bias = None if args.no_bias else torch.randn(co, device="cuda", dtype=torch.float16)
        strides, pads, dilations = ([s, 1], [p, 0], [d, 1]) if use2d else ([s], [p], [d])
        forward = F.conv2d if use2d else F.conv1d
        for direction in directions:
            if direction == "fwd":
                ref = forward(x.float(), w.float(), None if bias is None else bias.float(),
                              stride=strides, padding=pads, dilation=dilations)
                base = (lambda: C.c2d_fwd(x, w, bias, s, p, 1)) if use2d else (
                    lambda: C.c1d_fwd(x, w, bias, s, d, p, 1))
            else:
                nx, nw = direction in ("dx", "bwd"), direction in ("dw", "bwd")
                nb = direction in ("db", "bwd")
                ref = (torch.ops.aten.convolution_backward.default(
                    dy.float(), x.float(), w.float(), [co], strides, pads, dilations,
                    False, [0] * len(strides), 1, [nx, nw, nb],
                ) if nx or nw or nb else (None, None, None))
                base = (lambda: C.c2d_bwd(x, w, dy, s, p, int(nx), int(nw), nb, 1)) if use2d else (
                    lambda: C.c1d_bwd(x, w, dy, s, d, p, int(nx), int(nw), nb, 1))
            for npad, aliases in unique_pads.items():
                align = aliases[0]
                if direction == "fwd":
                    candidate = (lambda: C.v7_c2d_fwd_padded(x, w, bias, s, p, align)) if use2d else (
                        lambda: C.v7_c1d_fwd_padded(x, w, bias, s, d, p, align))
                else:
                    candidate = (lambda: C.v7_c2d_bwd_padded(x, w, dy, s, p, nx, nw, nb, align)) if use2d else (
                        lambda: C.v7_c1d_bwd_padded(x, w, dy, s, d, p, nx, nw, nb, align))
                row = {
                    "family": args.family, "period": q, "input": ishape, "weight": wshape,
                    "output": oshape, "stride": s, "dilation": d, "padding": p,
                    "direction": direction, "align": align, "align_aliases": aliases,
                    "N": nt, "Npad": npad, "padding_fraction": (npad - nt) / nt,
                    "no_padding_control": npad == nt,
                }
                try:
                    row["parity"] = checked_parity(base(), candidate(), ref, npad == nt)
                    row["pass"] = True
                    if not args.check_only:
                        row.update(paired_bench(base, candidate, args.warmup, args.samples, args.iters))
                except Exception as exc:
                    row.update({"pass": False, "error": repr(exc)})
                    report["cases"].append(row)
                    dest.write_text(json.dumps(report, indent=2) + "\n")
                    raise
                report["cases"].append(row)
                print(json.dumps(row), flush=True)
                dest.write_text(json.dumps(report, indent=2) + "\n")
            del ref
        del x, w, dy, bias
    print(json.dumps({"output": str(dest), "cases": len(report["cases"]),
                      "passed": all(row["pass"] for row in report["cases"])}), flush=True)


if __name__ == "__main__":
    main()
