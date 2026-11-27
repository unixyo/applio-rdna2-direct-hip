"""V7 multi-tap dW numerical and speed comparison against the v6.2 launcher.

Runs one GPU stream sequentially; does not train or modify applio-lab.
The old rdna2_conv1d_dw_launch must retain its v6.2 dispatch during tuning.
Example:
  python bench/bench_v7_dw.py --channels 32,64 --dilations 1 --samples 5
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1", "0")
os.environ.setdefault("MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53", "0")

import torch

ROOT = Path(__file__).resolve().parent.parent


def csv_ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x]


def nrmse(value: torch.Tensor, reference: torch.Tensor) -> float:
    v, r = value.double(), reference.double()
    return float(((v - r).square().mean().sqrt() /
                  r.square().mean().sqrt().clamp_min(1e-12)).item())


def timed_ms(fn, samples: int, iters: int) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(samples):
        first.record()
        for _ in range(iters):
            fn()
        last.record()
        last.synchronize()
        times.append(first.elapsed_time(last) / iters)
    return statistics.median(times)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", type=csv_ints, default=[32, 64, 128])
    parser.add_argument("--kernels", type=csv_ints, default=[3, 7, 11])
    parser.add_argument("--dilations", type=csv_ints, default=[1, 3, 5])
    parser.add_argument("--splits", type=csv_ints, default=[4, 8, 16])
    parser.add_argument("--taps", type=csv_ints, default=[2, 3, 4])
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--edge", action="store_true",
                        help="also verify non-8 batches and odd temporal strides")
    parser.add_argument("--output", default="results/v7_dw_micro.json")
    args = parser.parse_args()
    assert args.samples > 0 and args.iters > 0
    assert set(args.channels) <= {32, 64, 128}
    assert set(args.kernels) <= {3, 7, 11}
    assert set(args.dilations) <= {1, 2, 3, 4, 5}
    assert set(args.taps) <= {2, 3, 4, 12, 13, 14}
    assert all(x > 0 for x in args.splits)

    so = ROOT / "src/librdna2_applio_full.so"
    lib = ctypes.CDLL(str(so))
    vp, ci = ctypes.c_void_p, ctypes.c_int
    baseline = lib.rdna2_conv1d_dw_launch
    baseline.argtypes = [vp] * 4 + [ci] * 11 + [vp]
    baseline.restype = ci
    candidate = lib.rdna2_conv1d_dw_multir_launch
    candidate.argtypes = [vp] * 4 + [ci] * 12 + [vp]
    candidate.restype = ci

    torch.manual_seed(6821)
    stream = vp(torch.cuda.current_stream().cuda_stream)
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    report = {
        "schema": "v7_dw_multir_vs_v62",
        "so_sha256": hashlib.sha256(so.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "args": vars(args),
        "rows": rows,
        "complete": False,
    }
    start = time.monotonic()

    def save() -> None:
        report["wall_s"] = time.monotonic() - start
        output.write_text(json.dumps(report, indent=2) + "\n")

    shapes = [(8, C, {32: 12800, 64: 6400, 128: 3200}[C], R, D)
              for C in args.channels for R in args.kernels for D in args.dilations]
    if args.edge:
        shapes += [(4, 32, 323, 7, 3), (6, 64, 149, 11, 5)]

    for B, C, T, R, D in shapes:
        P = D * (R - 1) // 2
        x = torch.randn(B, C, T, device="cuda", dtype=torch.float16)
        dy = torch.randn_like(x)
        shape = (C, C, R)
        reference = torch.nn.grad.conv1d_weight(
            x.float(), shape, dy.float(), stride=1, padding=P, dilation=D)
        # The production v6.2 split_t policy, preserved as the comparison.
        base_split = (8 if R == 3 else 4) if C == 32 else (
            4 if C == 64 or R == 3 else 2)
        max_split = max(base_split, *args.splits)
        part = torch.empty((B * max_split, *shape),
                           device="cuda", dtype=torch.float32)
        base_out = torch.empty(shape, device="cuda", dtype=torch.float16)
        new_out = torch.empty_like(base_out)
        common = (B, C, C, T, T, R, 1, D, P, 1)

        def old_call():
            rc = baseline(x.data_ptr(), dy.data_ptr(), part.data_ptr(),
                          base_out.data_ptr(), *common, base_split, stream)
            if rc != 0:
                raise RuntimeError(f"v6.2 launcher returned {rc}")

        def new_call(split, taps):
            rc = candidate(x.data_ptr(), dy.data_ptr(), part.data_ptr(),
                           new_out.data_ptr(), *common, split, taps, stream)
            if rc != 0:
                raise RuntimeError(f"multi-r launcher returned {rc}")

        old_call()
        torch.cuda.synchronize()
        base_error = nrmse(base_out, reference)
        assert base_error <= 0.002, (B, C, T, R, D, "baseline", base_error)
        before = timed_ms(old_call, args.samples, args.iters)
        variants = []
        for taps in args.taps:
            if taps >= 12 and C != 32:
                continue
            # NR > R is safe but an intentionally wasted comparison for K=3.
            for split in args.splits:
                new_call(split, taps)
                torch.cuda.synchronize()
                error = nrmse(new_out, reference)
                old_difference = nrmse(new_out, base_out)
                finite = bool(torch.isfinite(new_out).all().item())
                entry = {
                    "taps": taps, "split_t": split,
                    "nrmse_fp32": error,
                    "nrmse_v62": old_difference, "finite": finite,
                    "pass": finite and error <= 0.002,
                }
                if entry["pass"]:
                    entry["ms"] = timed_ms(
                        lambda: new_call(split, taps), args.samples, args.iters)
                variants.append(entry)
        after = timed_ms(old_call, args.samples, args.iters)
        base_ms = (before + after) / 2
        good = [x for x in variants if x["pass"]]
        best = min(good, key=lambda v: v["ms"]) if good else None
        row = {
            "shape": [B, C, C, T, R, D, P],
            "baseline_split_t": base_split,
            "baseline_ms_before": before, "baseline_ms_after": after,
            "baseline_ms": base_ms, "baseline_nrmse_fp32": base_error,
            "variants": variants, "best": best,
        }
        if best:
            row["best_speedup"] = base_ms / best["ms"]
            row["best_saving_ms"] = base_ms - best["ms"]
        rows.append(row)
        save()
        if best:
            print(f"B{B} C{C} T{T} K{R} D{D}: "
                  f"{base_ms:.4f} -> {best['ms']:.4f} ms "
                  f"({row['best_speedup']:.3f}x), "
                  f"taps={best['taps']} split={best['split_t']} "
                  f"NRMSE={best['nrmse_fp32']:.6g}", flush=True)
        else:
            print(f"B{B} C{C} T{T} K{R} D{D}: all numerical gates failed",
                  flush=True)
        del x, dy, reference, part, base_out, new_out

    report["complete"] = True
    report["all_variants_pass"] = all(
        v["pass"] for row in rows for v in row["variants"])
    # HiFi-GAN has four D=1 calls and one each of D=3/D=5 per kernel
    # size at each channel stage. These weights are a model-structure estimate,
    # not an E2E result; only sum shapes actually benchmarked at batch eight.
    report["estimated_resblock_saving_ms_per_step"] = sum(
        max(0.0, row.get("best_saving_ms", 0.0)) *
        (4 if row["shape"][5] == 1 else 1)
        for row in rows if row["shape"][0] == 8 and row["shape"][5] in (1, 3, 5))
    save()
    print(f"Saved {output}; all numerical variants pass="
          f"{report['all_variants_pass']}", flush=True)
    if not report["all_variants_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
