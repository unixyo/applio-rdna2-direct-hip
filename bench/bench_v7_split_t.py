"""Sweep the original v6.2 Conv1d dW launcher's temporal split count.

Includes the partial kernel AND final reduction, using identical buffers.
Does not modify applio-lab. Root must run this in the single GPU job queue.
C256/K11 is excluded: its production path is bgemm, not this launcher.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ["MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1"] = "0"
os.environ["MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53"] = "0"
os.environ.setdefault("HSA_DISABLE_COREDUMP_ON_EXCEPTION", "1")

import torch

ROOT = Path(__file__).resolve().parent.parent


def csv_ints(value: str) -> list[int]:
    return list(dict.fromkeys(int(x) for x in value.split(",") if x))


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
    values = []
    for _ in range(samples):
        first.record()
        for _ in range(iters):
            fn()
        last.record()
        last.synchronize()
        values.append(first.elapsed_time(last) / iters)
    return statistics.median(values)


def v62_split(channels: int, kernel: int) -> int:
    if channels == 32:
        return 8 if kernel == 3 else 4
    if channels == 64:
        return 4
    if channels == 128:
        return 4 if kernel == 3 else 2
    if channels == 256 and kernel in (3, 7):
        return 1
    raise ValueError("The requested shape does not use direct dW in v6.2")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", type=csv_ints, default=[128, 64, 32])
    parser.add_argument("--kernels", type=csv_ints, default=[3, 7, 11])
    parser.add_argument("--dilations", type=csv_ints, default=[1, 3, 5])
    parser.add_argument("--splits", type=csv_ints,
                        default=[1, 2, 3, 4, 5, 6, 8, 10, 12, 16])
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--output", default="results/v7_split_t_micro.json")
    args = parser.parse_args()
    assert args.samples > 0 and args.iters > 0
    assert args.channels and set(args.channels) <= {32, 64, 128, 256}
    assert args.kernels and set(args.kernels) <= {3, 7, 11}
    assert args.dilations and set(args.dilations) <= {1, 3, 5}
    assert args.splits and all(1 <= s <= 64 for s in args.splits)

    so = ROOT / "src/librdna2_applio_full.so"
    lib = ctypes.CDLL(str(so))
    vp, ci = ctypes.c_void_p, ctypes.c_int
    launch = lib.rdna2_conv1d_dw_launch
    launch.argtypes = [vp] * 4 + [ci] * 11 + [vp]
    launch.restype = ci
    stream = vp(torch.cuda.current_stream().cuda_stream)
    torch.manual_seed(71327)
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    skipped = []
    report = {
        "schema": "v7_v62_dw_split_t_sweep",
        "so_sha256": hashlib.sha256(so.read_bytes()).hexdigest(),
        "hip_source_sha256": hashlib.sha256(
            (ROOT / "src/rdna2_applio_full.hip").read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "args": vars(args),
        "timing": "same ctypes launcher and buffers; includes FP16 reduction; bracketed baseline",
        "rows": rows,
        "skipped": skipped,
        "complete": False,
    }
    start = time.monotonic()

    def save():
        report["wall_s"] = time.monotonic() - start
        output.write_text(json.dumps(report, indent=2) + "\n")

    for C in args.channels:
        T = {32: 12800, 64: 6400, 128: 3200, 256: 320}[C]
        for K in args.kernels:
            if C == 256 and K == 11:
                skipped.append({"channels": C, "kernel": K,
                                "reason": "production v6.2 dW uses bgemm"})
                continue
            for D in args.dilations:
                B = 8
                P = D * (K - 1) // 2
                baseline_split = v62_split(C, K)
                all_splits = list(dict.fromkeys([baseline_split, *args.splits]))
                shape = (C, C, K)
                x = torch.randn(B, C, T, device="cuda", dtype=torch.float16)
                dy = torch.randn_like(x)
                reference = torch.nn.grad.conv1d_weight(
                    x.float(), shape, dy.float(), stride=1, padding=P, dilation=D)
                part = torch.empty((B * max(all_splits), *shape),
                                   device="cuda", dtype=torch.float32)
                base_out = torch.empty(shape, device="cuda", dtype=torch.float16)
                out = torch.empty_like(base_out)

                def call(split, target):
                    rc = launch(x.data_ptr(), dy.data_ptr(), part.data_ptr(),
                                target.data_ptr(), B, C, C, T, T, K, 1, D, P,
                                1, split, stream)
                    if rc != 0:
                        raise RuntimeError(f"dW launcher rc={rc}, split={split}")

                def baseline():
                    call(baseline_split, base_out)

                baseline()
                torch.cuda.synchronize()
                base_error = nrmse(base_out, reference)
                assert math.isfinite(base_error) and base_error <= 0.002, (
                    C, T, K, D, "baseline", base_error)
                before = timed_ms(baseline, args.samples, args.iters)
                variants = []
                tile_c = 32 if C == 32 else (64 if C == 64 else 128)
                for split in all_splits:
                    call(split, out)
                    torch.cuda.synchronize()
                    error = nrmse(out, reference)
                    finite = bool(torch.isfinite(out).all().item())
                    entry = {
                        "split_t": split,
                        "partial_workgroups": ((C + tile_c - 1) // tile_c) ** 2 * K * B * split,
                        "partial_bytes": B * split * C * C * K * 4,
                        "nrmse_fp32": error,
                        "nrmse_v62": nrmse(out, base_out),
                        "finite": finite,
                        "pass": finite and math.isfinite(error) and error <= 0.002,
                    }
                    if entry["pass"]:
                        entry["ms"] = timed_ms(lambda: call(split, out),
                                                args.samples, args.iters)
                    variants.append(entry)
                after = timed_ms(baseline, args.samples, args.iters)
                base_ms = (before + after) / 2
                good = [v for v in variants if v["pass"]]
                best = min(good, key=lambda v: v["ms"]) if good else None
                row = {
                    "shape": [B, C, C, T, K, D, P],
                    "baseline_split_t": baseline_split,
                    "baseline_ms_before": before,
                    "baseline_ms_after": after,
                    "baseline_ms": base_ms,
                    "baseline_drift_fraction": (after - before) / before,
                    "baseline_nrmse_fp32": base_error,
                    "variants": variants,
                    "best": best,
                }
                if best:
                    row["best_speedup"] = base_ms / best["ms"]
                    row["best_saving_ms"] = base_ms - best["ms"]
                rows.append(row)
                save()
                if best:
                    print(f"C{C} T{T} K{K} D{D}: split {baseline_split}->{best['split_t']} "
                          f"{base_ms:.4f}->{best['ms']:.4f} ms "
                          f"({row['best_speedup']:.3f}x), "
                          f"NRMSE={best['nrmse_fp32']:.6g}, "
                          f"baseline drift={row['baseline_drift_fraction']:+.1%}",
                          flush=True)
                else:
                    print(f"C{C} T{T} K{K} D{D}: all numerical gates failed", flush=True)
                del x, dy, reference, part, base_out, out

    report["complete"] = True
    report["all_variants_pass"] = all(
        v["pass"] for row in rows for v in row["variants"])
    # HiFi-GAN ResBlock counts: four D=1 calls, one D=3, one D=5,
    # per kernel size and channel stage. This is a structure-weighted estimate.
    report["estimated_resblock_saving_ms_per_step"] = sum(
        max(0.0, r.get("best_saving_ms", 0.0)) *
        (4 if r["shape"][5] == 1 else 1) for r in rows)
    save()
    print(f"Saved {output}; estimated saving="
          f"{report['estimated_resblock_saving_ms_per_step']:.4f} ms/step "
          "(microbenchmark estimate, not measured E2E)", flush=True)
    if not report["all_variants_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
