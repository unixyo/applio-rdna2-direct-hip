#!/usr/bin/env python3
"""v9 polyphase: exact algebra, both MPD stages, full-call symmetric ABBA.

A = the actual v8 stage plan (stage 3 dW=HIP/split8, stage 4 dW=BGEMM).
B = fused F(4,2) polyphase forward + the same unchanged exact adjoints.
Explicit experimental APIs are timed with all automatic polyphase dispatch OFF.
No result is an E2E training claim; masks remain opt-in until full MPD/training gates.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as F
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PERIODS = (2, 3, 5, 7, 11, 17, 23, 37)


def algebra_gate():
    A = [[F(1), F(1), F(1), F(1), F(0)],
         [F(-1), F(1), F(-1, 2), F(1, 2), F(0)],
         [F(1), F(1), F(1, 4), F(1, 4), F(0)],
         [F(-1), F(1), F(-1, 8), F(1, 8), F(1)]]
    G = [[F(1), F(-1)], [F(1), F(1)], [F(1), F(-1, 2)],
         [F(1), F(1, 2)], [F(0), F(1)]]
    B = [[F(-1, 6), F(1, 6), F(2, 3), F(-2, 3), F(0)],
         [F(-1, 6), F(-1, 6), F(2, 3), F(2, 3), F(0)],
         [F(2, 3), F(-4, 3), F(-2, 3), F(4, 3), F(0)],
         [F(2, 3), F(4, 3), F(-2, 3), F(-4, 3), F(0)],
         [F(1, 4), F(0), F(-5, 4), F(0), F(1)]]
    identities = 0
    for j in range(4):
        for k in range(2):
            for i in range(5):
                value = sum(A[j][a] * G[a][k] * B[a][i] for a in range(5))
                assert value == int(i == j + k), (j, k, i, value)
                identities += 1
    spatial_cases = 0
    for H in range(1, 129):
        HO = (H + 2) // 3
        x = [((i * 13 + 5) % 23) - 11 for i in range(H)]
        w = [-2, 3, 5, -7, 11]
        dy = [((i * 7 + 3) % 17) - 8 for i in range(HO)]
        xx = lambda i: x[i] if 0 <= i < H else 0
        yy = lambda i: dy[i] if 0 <= i < HO else 0
        for t in range(HO):
            direct = sum(w[k] * xx(3 * t + k - 2) for k in range(5))
            phase = (w[0] * xx(3 * t - 2) + w[3] * xx(3 * (t + 1) - 2)
                     + w[1] * xx(3 * t - 1) + w[4] * xx(3 * (t + 1) - 1)
                     + w[2] * xx(3 * t))
            assert direct == phase
            spatial_cases += 1
        for h in range(H):
            direct = sum(w[k] * dy[t] for t in range(HO) for k in range(5)
                         if 3 * t + k - 2 == h)
            i, r = divmod(h, 3)
            phase = (w[2] * yy(i) if r == 0 else
                     w[3] * yy(i) + w[0] * yy(i + 1) if r == 1 else
                     w[4] * yy(i) + w[1] * yy(i + 1))
            assert direct == phase
            spatial_cases += 1
        # The fused tile scatter writes each direct-phase element exactly once.
        writes = [0] * HO
        for tile in range((HO + 3) // 4):
            for j in range(4):
                oh = 4 * tile + j
                if oh < HO:
                    writes[oh] += 1
        assert all(n == 1 for n in writes)
    return {"rational_F42_coefficients": identities,
            "integer_forward_adjoint_identities": spatial_cases,
            "H_tested": [1, 128], "tile_scatter_unique": True, "passed": True}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--algebra-only", action="store_true")
    ap.add_argument("--periods", default="2,3,5,7,11,17,23,37")
    ap.add_argument("--stages", default="3,4")
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--min-saving-ms", type=float, default=0.005)
    ap.add_argument("--output", default=str(ROOT / "results/v9_polyphase_micro.json"))
    args = ap.parse_args()
    out = Path(args.output).resolve()
    if not out.is_relative_to(ROOT):
        raise ValueError("Output must stay inside the dedicated workspace")
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"algebra": algebra_gate(), "cases": [], "recommended_masks": {"3": 0, "4": 0}}
    if args.algebra_only:
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        return
    periods = tuple(int(q) for q in args.periods.split(","))
    stages = tuple(int(s) for s in args.stages.split(","))
    assert all(q in PERIODS for q in periods) and all(s in (3, 4) for s in stages)
    vram_file = Path("/sys/class/drm/card1/device/mem_info_vram_used")
    vram = int(vram_file.read_text())
    if vram >= 100 * 1024**2:
        raise RuntimeError(f"GPU exclusivity gate failed before torch import: {vram} bytes")
    report["pre_vram_bytes"] = vram
    cache = ROOT / "results/v9_tmp/polyphase"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.update({
        "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1": "0",
        "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53": "0",
        "MIOPEN_FIND_MODE": "FAST",
        "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(cache),
        "APPLIO_DIRECT_HIP": "0",
        "APPLIO_HIP_V9": "0",
        "APPLIO_HIP_WINOGRAD_S3": "0",
        "APPLIO_HIP_WINOGRAD_S3_MASK": "0",
        "APPLIO_HIP_V9_POLY_S3_MASK": "0",
        "APPLIO_HIP_V9_POLY_S4_MASK": "0",
        "APPLIO_HIP_TUNABLE_CSV": str(SRC / "tuning/gfx1030_torch211_rocblas56_v8.csv"),
    })
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SRC))
    from applio_gemm_tuning import prepare_environment, install_gemm_tuning, tuning_state
    prepare_environment()
    import torch
    import torch.nn.functional as TF
    import applio_hip_cpp as C
    torch.set_num_threads(1)
    report["gemm_tuning"] = install_gemm_tuning(out.parent)
    paths = [SRC / "librdna2_applio_full.so", *sorted(SRC.glob("applio_hip_cpp*.so")),
             SRC / "applio_hip_cpp.cpp", SRC / "v9_polyphase.hip",
             SRC / "v9_polyphase_cpp.h", Path(__file__).resolve()]
    report["artifacts"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in paths}
    report["settings"] = vars(args)
    report["baseline"] = {"stage3": {"fwd": 1, "dx": 1, "dw": 2, "split_n": 8},
                          "stage4": {"fwd": 1, "dx": 1, "dw": 1, "split_n": 1}}

    def nrmse(a, b):
        af, bf = a.double(), b.double()
        return float((af.sub(bf).square().mean().sqrt()
                      / bf.square().mean().sqrt().clamp_min(1e-12)).item())

    def repeat16(fn):
        first = fn()
        refs = (first,) if isinstance(first, torch.Tensor) else first
        refs = [x.detach().clone() for x in refs if x is not None]
        for _ in range(15):
            now = fn()
            vals = (now,) if isinstance(now, torch.Tensor) else now
            vals = [x for x in vals if x is not None]
            if len(vals) != len(refs) or not all(torch.equal(a, b) for a, b in zip(vals, refs)):
                return False
        return True

    def abba(fa, fb):
        for _ in range(args.warmup):
            fa()
            fb()
        torch.cuda.synchronize()
        samples = {"A": [], "B": []}
        for rnd in range(args.rounds):
            for label in ("ABBA" if rnd % 2 == 0 else "BAAB"):
                fn = fa if label == "A" else fb
                begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                torch.cuda.synchronize()
                wall = time.perf_counter()
                begin.record()
                for _ in range(args.iters):
                    fn()
                end.record()
                end.synchronize()
                wall = (time.perf_counter() - wall) * 1000 / args.iters
                samples[label].append({"gpu_ms": begin.elapsed_time(end) / args.iters,
                                       "wall_ms": wall})
        ma = statistics.median(x["wall_ms"] for x in samples["A"])
        mb = statistics.median(x["wall_ms"] for x in samples["B"])
        return {"samples": samples, "a_wall_ms": ma, "b_wall_ms": mb,
                "saved_wall_ms": ma - mb, "wall_speedup": ma / mb,
                "a_gpu_ms": statistics.median(x["gpu_ms"] for x in samples["A"]),
                "b_gpu_ms": statistics.median(x["gpu_ms"] for x in samples["B"])}

    for stage in stages:
        CI, CO, factor, dw_mode, split = ((128, 512, 9, 2, 8) if stage == 3
                                          else (512, 1024, 27, 1, 1))
        for Q in periods:
            torch.manual_seed(9020 + 10 * stage + Q)
            H = (12800 + factor * Q - 1) // (factor * Q)
            HO = (H + 2) // 3
            x = torch.randn(8, CI, H, Q, device="cuda", dtype=torch.float16)
            w = torch.randn(CO, CI, 5, 1, device="cuda", dtype=torch.float16)
            b = torch.randn(CO, device="cuda", dtype=torch.float16)
            dy = torch.randn(8, CO, HO, Q, device="cuda", dtype=torch.float16)
            af = lambda: C.c2d_fwd(x, w, b, 3, 2, 1)
            oldf = lambda: C.v8_c2d_fwd_poly_s3(x, w, b, 3, 2)
            bf = lambda: C.v9_c2d_fwd_poly_s3(x, w, b, 3, 2)
            ab = lambda: C.c2d_bwd(x, w, dy, 3, 2, 1, dw_mode, True, split)
            oldb = lambda: C.v8_c2d_bwd_poly_s3(x, w, dy, 3, 2, True, True, True)
            def astep():
                y = af()
                grads = ab()
                return y, *grads
            def bstep():
                y = bf()
                grads = ab()
                return y, *grads
            yf = TF.conv2d(x.float(), w.float(), b.float(), stride=(3, 1), padding=(2, 0))
            xr, wr, _ = torch.ops.aten.convolution_backward.default(
                dy.float(), x.float(), w.float(), None, [3, 1], [2, 0],
                [1, 1], False, [0, 0], 1, [True, True, False])
            dx, dw, db = ab()
            errs = {"fwd": nrmse(bf(), yf), "dx": nrmse(dx, xr),
                    "dw": nrmse(dw, wr), "db": nrmse(db, dy.float().sum((0, 2, 3)))}
            fused_equal = torch.equal(bf(), oldf())
            repeat = repeat16(bstep)
            finite = all(torch.isfinite(v).all().item() for v in bstep())
            passed = max(errs.values()) <= 0.002 and fused_equal and repeat and finite
            row = {"stage": stage, "CI": CI, "CO": CO, "Q": Q, "H": H, "HO": HO,
                   "nrmse": errs, "fused_bitwise_v8_forward": fused_equal,
                   "repeat16": repeat, "finite": finite, "numerical_pass": passed,
                   "product_ratio": (10 * ((HO + 3) // 4) + HO) / (5 * HO)}
            row["forward"] = abba(af, bf)
            row["fused_vs_old_forward"] = abba(oldf, bf)
            row["old_backward"] = abba(ab, oldb)
            row["full_step"] = abba(astep, bstep)
            # Every paired half-ABBA must show positive net wall saving.
            aa = row["full_step"]["samples"]["A"]
            bb = row["full_step"]["samples"]["B"]
            pair_savings = [statistics.mean(x["wall_ms"] for x in aa[i:i+2])
                            - statistics.mean(x["wall_ms"] for x in bb[i:i+2])
                            for i in range(0, len(aa), 2)]
            row["full_step"]["paired_round_savings_ms"] = pair_savings
            row["adopt_candidate"] = (passed and min(pair_savings) > 0
                                     and row["full_step"]["saved_wall_ms"] >= args.min_saving_ms)
            if row["adopt_candidate"]:
                report["recommended_masks"][str(stage)] |= 1 << PERIODS.index(Q)
            report["cases"].append(row)
            out.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(row), flush=True)
            del x, w, b, dy, yf, xr, wr, dx, dw, db
    report["gemm_tuning_after"] = tuning_state()
    report["all_numerical_pass"] = all(r["numerical_pass"] for r in report["cases"])
    C.release_scratch()
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("recommended_masks", json.dumps(report["recommended_masks"]), flush=True)
    print("WROTE", out, flush=True)
    if not report["all_numerical_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
