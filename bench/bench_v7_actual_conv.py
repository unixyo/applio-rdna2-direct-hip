"""Compare V7 implicit kernels to the actual v6.2 per-direction dispatch.

Loads the real v0.8/v1.0 dispatch tables without installing global hooks.
Times only fwd or dX, with the production backend selected by _HybridConv1d.
Candidate timings include the weight-packing launch and the implicit launch.
Autograd wrappers and input casts are outside these isolated timings.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1", "0")
os.environ.setdefault("MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53", "0")

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
APP = Path(os.environ.get("APPLIO_DIR", str(Path.home() / "DevSpace/applio-lab")))
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT / "src"))
import applio_hip_cpp as C
import applio_hip_hook as H


def error(value, reference):
    v, r = value.double(), reference.double()
    return float(((v - r).square().mean().sqrt() /
                  r.square().mean().sqrt().clamp_min(1e-12)).item())


def benchmark(fn, samples, iters):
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


def production_direction(direction, plan, dirs, x, w, bias, dy, dilation, padding):
    """The same direct backend calls as _HybridConv1d.forward/backward."""
    impl = plan[direction]
    if impl == "v08":
        if direction == "fwd":
            return H._V08_MOD.conv_fwd(
                x, w, bias, dilation=dilation, padding=padding, groups=1,
                config=dirs["fwd"])
        return H._V08_MOD.conv_dx(
            dy, w, x.shape, dilation=dilation, padding=padding, groups=1,
            config=dirs["dx"])
    mode = H._MODE_ID.get(impl, 0)
    if mode:
        if direction == "fwd":
            return C.c1d_fwd(x, w, bias, 1, dilation, padding, mode)
        return C.c1d_bwd(x, w, dy, 1, dilation, padding,
                         mode, 0, False, plan["split_t"])[0]
    if impl != "nat":
        raise RuntimeError(f"Unrecognized production implementation: {impl}")
    if direction == "fwd":
        return F.conv1d(x, w, bias, padding=padding, dilation=dilation)
    return torch.ops.aten.convolution_backward.default(
        dy, x, w, None, [1], [padding], [dilation], False, [0], 1,
        [True, False, False])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", default="32,64,128")
    ap.add_argument("--dilations", default="1,3,5")
    ap.add_argument("--variants", default="selected",
                    help="'selected' uses v1 for C128 and v3 otherwise, or a comma-separated list")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--output", default="results/v7_actual_conv.json")
    args = ap.parse_args()
    channels = [int(x) for x in args.channels.split(",")]
    dilations = [int(x) for x in args.dilations.split(",")]
    assert set(channels) <= {32, 64, 128}
    assert set(dilations) <= {1, 3, 5}
    assert args.samples > 0 and args.iters > 0
    requested_variants = None if args.variants == "selected" else [
        int(x) for x in args.variants.split(",")]
    if requested_variants is not None:
        assert requested_variants and set(requested_variants) <= set(range(8))

    H._load_v08_v10_tables()
    torch.manual_seed(73028)
    library = ROOT / "src/librdna2_applio_full.so"
    lib = ctypes.CDLL(str(library))
    launch = lib.v7_c1d_implicit_launch
    launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 9 + [ctypes.c_void_p]
    launch.restype = ctypes.c_int
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    report = {
        "schema": "v7_implicit_vs_actual_production_conv",
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "so_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "hook_sha256": hashlib.sha256(Path(H.__file__).read_bytes()).hexdigest(),
        "dispatch_sha256": hashlib.sha256(
            (APP / "rvc/train/rdna2_v08/dispatch.json").read_bytes()).hexdigest(),
        "args": vars(args),
        "timing_scope": "isolated direction; candidate includes packing; autograd and casts excluded",
        "bias_note": "v08 fwd rounds convolution to FP16 before bias; current implicit rounds once after bias",
        "rows": rows, "complete": False,
    }
    started = time.monotonic()

    def save():
        report["wall_s"] = time.monotonic() - started
        output.write_text(json.dumps(report, indent=2) + "\n")

    for ch in channels:
        temporal = {32: 12800, 64: 6400, 128: 3200}[ch]
        kernels = [3] if ch == 128 else [3, 7, 11]
        variants = requested_variants or ([1] if ch == 128 else [3])
        for kernel in kernels:
            for dilation in dilations:
                batch = 8
                padding = dilation * (kernel - 1) // 2
                x = torch.randn(batch, ch, temporal, device="cuda", dtype=torch.float16)
                w = torch.randn(ch, ch, kernel, device="cuda", dtype=torch.float16)
                bias = torch.randn(ch, device="cuda", dtype=torch.float16)
                dy = torch.randn_like(x)
                key = (tuple(x.shape), tuple(w.shape), dilation, padding, 1)
                dirs = H._V08_BY_SHAPE.get(key)
                plan = H._select_conv1d_plan(
                    batch, ch, ch, temporal, kernel, 1, dilation, padding, dirs)
                assert plan is not None, key
                refs = {
                    "fwd": F.conv1d(
                        x.float(), w.float(), bias.float(),
                        padding=padding, dilation=dilation),
                    "dx": torch.ops.aten.convolution_backward.default(
                        dy.float(), x.float(), w.float(), None,
                        [1], [padding], [dilation], False, [0], 1,
                        [True, False, False])[0],
                }
                packed = torch.empty_like(w)
                out = torch.empty_like(x)

                for direction in ("fwd", "dx"):
                    dx = int(direction == "dx")
                    inp = dy if dx else x

                    def actual():
                        return production_direction(
                            direction, plan, dirs, x, w, bias, dy, dilation, padding)

                    baseline_output = actual()
                    baseline_error = error(baseline_output, refs[direction])
                    assert baseline_error <= 0.002, (key, direction, baseline_error)
                    row = {
                        "shape": [batch, ch, ch, temporal, kernel, dilation, padding],
                        "direction": direction, "production_backend": plan[direction],
                        "production_plan": dict(plan),
                        "v08_config": dict(dirs[direction]) if dirs and direction in dirs else None,
                        "baseline_nrmse_fp32": baseline_error, "variants": [],
                    }

                    for variant in variants:
                        def candidate():
                            rc = launch(
                                inp.data_ptr(), w.data_ptr(), None if dx else bias.data_ptr(),
                                out.data_ptr(), packed.data_ptr(), batch, ch, ch, temporal,
                                kernel, dilation, padding, dx, variant, stream)
                            if rc != 0:
                                raise RuntimeError(f"implicit launch failed: {rc}")
                            return out

                        candidate()
                        torch.cuda.synchronize()
                        candidate_error = error(out, refs[direction])
                        production_difference = error(out, baseline_output)
                        # Actual/candidate/candidate/actual order brackets drift.
                        a1 = benchmark(actual, args.samples, args.iters)
                        b1 = benchmark(candidate, args.samples, args.iters)
                        b2 = benchmark(candidate, args.samples, args.iters)
                        a2 = benchmark(actual, args.samples, args.iters)
                        base_ms, new_ms = (a1 + a2) / 2, (b1 + b2) / 2
                        item = {
                            "variant": variant,
                            "baseline_ms": base_ms, "candidate_ms": new_ms,
                            "baseline_arms_ms": [a1, a2], "candidate_arms_ms": [b1, b2],
                            "speedup": base_ms / new_ms,
                            "saving_ms": base_ms - new_ms,
                            "candidate_nrmse_fp32": candidate_error,
                            "candidate_nrmse_production": production_difference,
                            "pass": candidate_error <= 0.002 and production_difference <= 0.002,
                        }
                        row["variants"].append(item)
                    good = [v for v in row["variants"] if v["pass"]]
                    row["best"] = min(good, key=lambda v: v["candidate_ms"]) if good else None
                    rows.append(row)
                    save()
                    best = row["best"]
                    if best:
                        print(
                            f"C{ch} K{kernel} D{dilation} {direction} "
                            f"actual={plan[direction]} "
                            f"{best['baseline_ms']:.4f}->{best['candidate_ms']:.4f}ms "
                            f"({best['speedup']:.3f}x) v{best['variant']} "
                            f"err32={best['candidate_nrmse_fp32']:.6g} "
                            f"errProd={best['candidate_nrmse_production']:.6g}",
                            flush=True)
                    else:
                        print(f"C{ch} K{kernel} D{dilation} {direction}: failed gate",
                              flush=True)
                del x, w, bias, dy, refs, packed, out, baseline_output

    report["complete"] = True
    report["all_pass"] = all(v["pass"] for row in rows for v in row["variants"])
    report["estimated_resblock_saving_ms_per_step"] = sum(
        max(0.0, row["best"]["saving_ms"]) * (4 if row["shape"][5] == 1 else 1)
        for row in rows if row["best"] is not None)
    save()
    print(f"Saved {output}; all_pass={report['all_pass']}", flush=True)
    if not report["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
