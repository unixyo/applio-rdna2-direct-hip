"""Paired full-call benchmark for an N-main plus N-tail GEMM.

Default: MPD 1024->1024 K5 S1, periods 7/17/37, cut=1280.
Input/output views keep their original Nt row pitch. Forward and dX split;
dW and dB stay exactly on the original mode-1 path. No HIP or hook changes.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_TUNABLEOP_ENABLED", "0")
os.environ.setdefault("PYTORCH_TUNABLEOP_TUNING", "0")
os.environ.setdefault("PYTORCH_TUNABLEOP_RECORD_UNTUNED", "0")

from bench_v7_gemm_layout import (
    C, F, ROOT, file_sha, paired_bench, torch, validate_pair,
)


def validate(base, candidate, ref, direction, single_gemm_control):
    olds = (base,) if isinstance(base, torch.Tensor) else base
    news = (candidate,) if isinstance(candidate, torch.Tensor) else candidate
    refs = (ref,) if isinstance(ref, torch.Tensor) else ref
    assert len(olds) == len(news) == len(refs)
    for i, (old, new, fp32) in enumerate(zip(olds, news, refs)):
        if fp32 is None:
            assert old is None and new is None, "unrequested gradient was returned"
            continue
        assert old.shape == new.shape == fp32.shape
        assert old.dtype == new.dtype == torch.float16
        unchanged = single_gemm_control or (direction != "fwd" and i in (1, 2))
        if unchanged:
            assert torch.equal(old, new), {"direction": direction, "index": i,
                                          "error": "unchanged path changed output bits"}
    rows = validate_pair(base, candidate, ref)
    for row in rows:
        assert row["candidate_baseline_nrmse"] <= 0.002, row
    return rows


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--periods", default="7,17,37")
    ap.add_argument("--cut", type=int, default=1280)
    ap.add_argument("--ci", type=int, default=1024)
    ap.add_argument("--co", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--kernel", type=int, default=5)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--height", type=int)
    ap.add_argument("--padding", type=int)
    ap.add_argument("--directions", default="fwd,dx,dw,bwd")
    ap.add_argument("--no-bias", action="store_true")
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--output", default="results/v7_split_gemm.json")
    args = ap.parse_args()
    assert min(args.cut, args.ci, args.co, args.batch, args.kernel, args.stride) > 0
    assert args.samples >= 2 and args.samples % 2 == 0
    assert args.warmup >= 1 and args.iters >= 1
    periods = list(map(int, args.periods.split(",")))
    assert periods and all(q > 0 for q in periods)
    directions = args.directions.split(",")
    assert directions and all(d in ("fwd", "dx", "dw", "db", "none", "bwd") for d in directions)
    assert hasattr(C, "v7_c2d_fwd_split") and hasattr(C, "v7_c2d_bwd_split"), "Build split GEMM bindings first"
    torch.manual_seed(2713)
    torch.set_num_threads(1)
    report = {
        "schema": "v7_split_N_vs_production_mode1",
        "torch": torch.__version__, "device": torch.cuda.get_device_name(),
        "args": vars(args), "sources": {},
        "timing": "Full allocating C++ call; original transforms, two GEMMs, bias; paired AB/BA GPU events",
        "precision": "dW is one original GEMM; dB and col2im unchanged; FP16 convolution before bias",
        "cases": [],
    }
    for path in (
        ROOT / "src/v7_gemm_split_cpp.h", ROOT / "src/applio_hip_cpp.cpp",
        ROOT / "src/rdna2_applio_full.hip", ROOT / "src/librdna2_applio_full.so",
        Path(C.__file__), Path(__file__).resolve(), ROOT / "bench/bench_v7_gemm_layout.py",
    ):
        report["sources"][str(path.relative_to(ROOT))] = file_sha(path)
    dest = ROOT / args.output
    dest.parent.mkdir(parents=True, exist_ok=True)
    for q in periods:
        b, ci, co, r, s = args.batch, args.ci, args.co, args.kernel, args.stride
        divisor = {(1, 32, 3): 1, (32, 128, 3): 3, (128, 512, 3): 9,
                   (512, 1024, 3): 27, (1024, 1024, 1): 81}.get((ci, co, s), 81)
        h = args.height if args.height is not None else (12800 + divisor * q - 1) // (divisor * q)
        p = args.padding if args.padding is not None else (r - 1) // 2
        ho = (h + 2 * p - r) // s + 1
        assert h > 0 and ho > 0 and p >= 0
        ishape, wshape, oshape = (b, ci, h, q), (co, ci, r, 1), (b, co, ho, q)
        nt, cut = b * ho * q, args.cut
        x = torch.randn(ishape, device="cuda", dtype=torch.float16)
        w = torch.randn(wshape, device="cuda", dtype=torch.float16)
        dy = torch.randn(oshape, device="cuda", dtype=torch.float16)
        bias = None if args.no_bias else torch.randn(co, device="cuda", dtype=torch.float16)
        for direction in directions:
            if direction == "fwd":
                ref = F.conv2d(x.float(), w.float(), None if bias is None else bias.float(),
                               stride=(s, 1), padding=(p, 0))
                base = lambda: C.c2d_fwd(x, w, bias, s, p, 1)
                candidate = lambda: C.v7_c2d_fwd_split(x, w, bias, s, p, cut)
            else:
                nx, nw = direction in ("dx", "bwd"), direction in ("dw", "bwd")
                nb = direction in ("db", "bwd")
                ref = (torch.ops.aten.convolution_backward.default(
                    dy.float(), x.float(), w.float(), [co], [s, 1], [p, 0], [1, 1],
                    False, [0, 0], 1, [nx, nw, nb],
                ) if nx or nw or nb else (None, None, None))
                base = lambda: C.c2d_bwd(x, w, dy, s, p, int(nx), int(nw), nb, 1)
                candidate = lambda: C.v7_c2d_bwd_split(x, w, dy, s, p, nx, nw, nb, cut)
            row = {
                "period": q, "input": ishape, "weight": wshape, "output": oshape,
                "stride": s, "padding": p, "direction": direction, "N": nt,
                "cut": cut, "main_N": min(cut, nt), "tail_N": max(0, nt - cut),
                "logical_matrix_stride": [nt, 1],
                "split_applied": nt > cut and direction in ("fwd", "dx", "bwd"),
                "single_gemm_control": nt <= cut,
            }
            try:
                row["parity"] = validate(base(), candidate(), ref, direction, nt <= cut)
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
