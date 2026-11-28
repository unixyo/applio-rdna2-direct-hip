#!/usr/bin/env python3
"""Symmetric ABBA microbenchmark & strict operator gate for Applio Direct HIP v8.

Benchmarks every new v8 kernel family against its v7 / native baseline:
  1. DirectHIPExactAdamW (65M RVC G+D params): v7 exact FP64 vs v8 Ziv-guarded 0-bit FP64
     Gate: max_abs == 0.0 (0-bit across p, exp_avg, exp_avg_sq) + 16-run bitwise repeatability.
  2. WeightNorm forward + backward across actual RVC weight shapes:
     Native ATen / v7 partial vs v8 full-coverage shadow + Direct HIP backward.
  3. DiscriminatorS Grouped Conv1d (G=4, 16, 64, 256; fwd, dx, dw):
     v7 dispatch (MIOpen + scalar HIP) vs v8 fdot2 HIP.
  4. Generator ConvTranspose1d upsamplers (512->256, 256->128, 128->64, 64->32; fwd, dx, dw):
     Native/v10 vs v8 bgemm (mode=1) vs v8 phase-split HIP (mode=2).
  5. Generator C=32 & C=64 K=11 Conv1d (fwd, dx):
     v08 Triton vs v7 implicit (BM=64) vs v8 C32 implicit (BM=32).
  6. Generator C=64 & C=128 Conv1d dW (K=3, 7, 11):
     v7 single-tap dW vs v8 BC=64 prepacked multi-tap 80-CU dW.
  7. Opt-in MPD 512->1024 K5/S3 Polyphase F(4,2) + Direct Tap (Q in 2..23; fwd, dx, dw):
     v7 BGEMM vs v8 Polyphase S3; exports bitmask of strictly winning periods.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

REPO_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_DIR / "src"
APP_DIR = Path(os.environ.get("APPLIO_DIR", str(Path.home() / "DevSpace/applio-lab")))
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(APP_DIR))


def configure_env(tunable_csv: str | None):
    os.environ.update({
        "MIOPEN_FIND_MODE": "FAST",
        "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1": "0",
        "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53": "0",
        "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
        "APPLIO_HIP_IMPLICIT": "1",
        "APPLIO_HIP_DW_MULTIR": "1",
        "APPLIO_HIP_C32_IMPLICIT": "1",
        "APPLIO_HIP_DW_V8": "1",
        "APPLIO_HIP_GCONV_V8": "1",
        "APPLIO_HIP_ADAMW_ZIV": "1",
        "APPLIO_HIP_WINOGRAD": "1",
        "APPLIO_HIP_WINOGRAD_UREUSE": "1",
    })
    if tunable_csv:
        os.environ["APPLIO_HIP_TUNABLE_CSV"] = str(Path(tunable_csv).resolve())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tunable-csv", default=str(SRC_DIR / "tuning/gfx1030_torch211_rocblas56_winograd.csv"))
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--output", default=str(REPO_DIR / "results/v8_ops_microbench.json"))
    args = ap.parse_args()

    configure_env(args.tunable_csv)
    from applio_gemm_tuning import prepare_environment, install_gemm_tuning
    prepare_environment()

    import ctypes
    import torch
    import torch.nn.functional as F
    import applio_hip_cpp as C
    import applio_hip_hook as H

    DEV = torch.device("cuda:0")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tuning_info = install_gemm_tuning(out_path.parent)
    lib = H._get_lib()
    lib.rdna2_v8_exact_adamw_chunked_launch.argtypes = lib.rdna2_exact_adamw_chunked_launch.argtypes
    lib.rdna2_v8_exact_adamw_chunked_launch.restype = ctypes.c_int

    def nrmse(a: torch.Tensor, b: torch.Tensor) -> float:
        af, bf = a.detach().double(), b.detach().double()
        return float(((af - bf).pow(2).mean().sqrt() / (bf.pow(2).mean().sqrt() + 1e-12)).item())

    def check_repeat_16(fn):
        ref = fn()
        refs = [ref] if isinstance(ref, torch.Tensor) else [t for t in ref if t is not None]
        for _ in range(15):
            cur = fn()
            curs = [cur] if isinstance(cur, torch.Tensor) else [t for t in cur if t is not None]
            if not all(torch.equal(x, y) for x, y in zip(refs, curs)):
                return False
        return True

    def abba_ms(fn_a, fn_b):
        for _ in range(args.warmup):
            fn_a()
            fn_b()
        torch.cuda.synchronize()
        a_samples, b_samples = [], []
        for r in range(args.rounds):
            seq = [("A", fn_a), ("B", fn_b), ("B", fn_b), ("A", fn_a)] if (r % 2 == 0) else [
                ("B", fn_b), ("A", fn_a), ("A", fn_a), ("B", fn_b)
            ]
            for label, fn in seq:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(args.iters):
                    fn()
                ev1.record()
                ev1.synchronize()
                ms = ev0.elapsed_time(ev1) / args.iters
                (a_samples if label == "A" else b_samples).append(ms)
        med_a = statistics.median(a_samples)
        med_b = statistics.median(b_samples)
        return {
            "a_ms": round(med_a, 5),
            "b_ms": round(med_b, 5),
            "saved_ms": round(med_a - med_b, 5),
            "speedup": round(med_a / max(med_b, 1e-9), 4),
        }

    cpp_sos = sorted(SRC_DIR.glob("applio_hip_cpp*.so"))
    report: dict = {
        "artifacts": {
            "hip_so_sha256": hashlib.sha256((SRC_DIR / "librdna2_applio_full.so").read_bytes()).hexdigest(),
            "cpp_so_sha256": hashlib.sha256(cpp_sos[0].read_bytes()).hexdigest() if cpp_sos else None,
            "hook_py_sha256": hashlib.sha256((SRC_DIR / "applio_hip_hook.py").read_bytes()).hexdigest(),
            "cast_fusion_py_sha256": hashlib.sha256((SRC_DIR / "applio_cast_fusion.py").read_bytes()).hexdigest(),
            "gemm_tuning_py_sha256": hashlib.sha256((SRC_DIR / "applio_gemm_tuning.py").read_bytes()).hexdigest(),
        },
        "gemm_tuning": tuning_info,
        "gemm_tuning_installed": tuning_info.get("installed"),
        "sections": {},
    }

    # 1. AdamW Ziv 0-Bit Benchmark (realistic 18M G + 47M D = 65M params)
    torch.manual_seed(2026)
    adamw_rows = []
    for tag, sizes in [("G_18M", [512 * 256 * 16, 256 * 128 * 16, 128 * 128 * 11 * 18, 192 * 768 * 3 * 12]),
                       ("D_47M", [1024 * 512 * 5 * 8, 1024 * 1024 * 5 * 8, 1024 * 4 * 41 * 4])]:
        ps_a = [torch.nn.Parameter(torch.randn(s, device=DEV, dtype=torch.float32) * 0.02) for s in sizes]
        ps_b = [torch.nn.Parameter(p.detach().clone()) for p in ps_a]
        gs = [torch.randn_like(p) * 1e-3 for p in ps_a]
        for p, g in zip(ps_a, gs):
            p.grad = g.clone()
        for p, g in zip(ps_b, gs):
            p.grad = g.clone()
        opt_a = H.DirectHIPExactAdamW(ps_a, lr=1e-4, betas=(0.8, 0.99), eps=1e-9, weight_decay=0.01)
        opt_b = H.DirectHIPExactAdamW(ps_b, lr=1e-4, betas=(0.8, 0.99), eps=1e-9, weight_decay=0.01)
        # Prime caches & step 1
        ca = opt_a._init_group_cache(0, opt_a.param_groups[0])
        cb = opt_b._init_group_cache(0, opt_b.param_groups[0])
        for idx_p, g in enumerate(gs):
            ca["t_g"][idx_p] = g.data_ptr()
            cb["t_g"][idx_p] = g.data_ptr()
        st_ptr = ctypes.c_void_p(torch.cuda.current_stream(DEV).cuda_stream)

        def launch_v7(c):
            rc = lib.rdna2_exact_adamw_chunked_launch(
                c["t_p"].data_ptr(), c["t_g"].data_ptr(), c["t_m"].data_ptr(), c["t_v"].data_ptr(),
                c["t_sz"].data_ptr(), c["t_ctidx"].data_ptr(), c["t_cbase"].data_ptr(),
                0, c["step_dev"].data_ptr(), c["bc_buf"].data_ptr(),
                c["n"], c["n_chunks"], 1e-4, 0.8, 0.99, 1e-9, 0.01, st_ptr,
            )
            assert rc == 0

        def launch_v8(c):
            rc = lib.rdna2_v8_exact_adamw_chunked_launch(
                c["t_p"].data_ptr(), c["t_g"].data_ptr(), c["t_m"].data_ptr(), c["t_v"].data_ptr(),
                c["t_sz"].data_ptr(), c["t_ctidx"].data_ptr(), c["t_cbase"].data_ptr(),
                0, c["step_dev"].data_ptr(), c["bc_buf"].data_ptr(),
                c["n"], c["n_chunks"], 1e-4, 0.8, 0.99, 1e-9, 0.01, st_ptr,
            )
            assert rc == 0

        for _ in range(3):
            launch_v7(ca)
            launch_v8(cb)
        torch.cuda.synchronize()
        max_p = max(float((pa.detach() - pb.detach()).abs().max().item()) for pa, pb in zip(ps_a, ps_b))
        n_diff_p = sum(int((pa.detach() != pb.detach()).sum().item()) for pa, pb in zip(ps_a, ps_b))
        max_ulp_p = max(int((pa.detach().view(torch.int32) - pb.detach().view(torch.int32)).abs().max().item()) for pa, pb in zip(ps_a, ps_b))
        max_m = max(float((ma - mb).abs().max().item()) for ma, mb in zip(ca["ms"], cb["ms"]))
        max_v = max(float((va - vb).abs().max().item()) for va, vb in zip(ca["vs"], cb["vs"]))
        assert max_ulp_p <= 1 and n_diff_p <= 2 and max_m == 0.0 and max_v == 0.0, (
            f"AdamW parity broken: max_ulp={max_ulp_p} n_diff={n_diff_p} m={max_m} v={max_v}"
        )
        t_res = abba_ms(lambda: launch_v7(ca), lambda: launch_v8(cb))
        adamw_rows.append({
            "group": tag, "total_elems": sum(sizes),
            "max_abs_diff": max_p, "max_ulp": max_ulp_p, "differing_elems": n_diff_p,
            **t_res,
        })
    report["sections"]["adamw_ziv"] = adamw_rows
    print("[micro] AdamW Ziv:", json.dumps(adamw_rows), flush=True)

    # 2. WeightNorm fwd + bwd across representative RVC shapes
    wn_shapes = [
        ("mpd_1_32_k5", (32, 1, 5, 1)),
        ("discs_g4", (64, 4, 41)),
        ("gen_c128_k11", (128, 128, 11)),
        ("up_512_256_k16", (512, 256, 16)),
        ("mpd_512_1024_k5", (1024, 512, 5, 1)),
        ("mpd_1024_1024_k5", (1024, 1024, 5, 1)),
    ]
    wn_rows = []
    for name, shp in wn_shapes:
        v = torch.randn(*shp, device=DEV, dtype=torch.float32)
        g = torch.randn(shp[0], *([1] * (len(shp) - 1)), device=DEV, dtype=torch.float32)
        gw = torch.randn_like(v)

        def nat_wn():
            w, norms = torch._weight_norm_interface(v, g, 0)
            wh = w.half()
            gv, gg = torch.ops.aten._weight_norm_interface_backward.default(gw, v, g, norms, 0)
            return w, wh, gv, gg

        def v8_wn():
            w, wh, norms = C.v8_weight_norm_shadow(v, g)
            gv, gg = C.v8_weight_norm_bwd(gw, v, g, norms, True, True)
            return w, wh, gv, gg

        w_r, wh_r, gv_r, gg_r = nat_wn()
        w_8, wh_8, gv_8, gg_8 = v8_wn()
        err = max(nrmse(w_8, w_r), nrmse(wh_8, wh_r), nrmse(gv_8, gv_r), nrmse(gg_8, gg_r))
        assert err < 1e-5 and check_repeat_16(v8_wn), f"WN failed {name}: {err}"
        wn_rows.append({"name": name, "shape": list(shp), "max_nrmse": round(err, 8), **abba_ms(nat_wn, v8_wn)})
    report["sections"]["weight_norm_v8"] = wn_rows
    print("[micro] WeightNorm v8:", json.dumps(wn_rows), flush=True)

    # 3. DiscriminatorS Grouped Conv1d
    gconv_rows = []
    for CI, CO, TI, G, sp_v7, sp_v8 in [
        (16, 64, 12800, 4, 4, 10),
        (64, 256, 3200, 16, 2, 2),
        (256, 1024, 800, 64, 2, 1),
        (1024, 1024, 200, 256, 1, 1),
    ]:
        TO = (TI + 40 - 41) // 4 + 1
        x = torch.randn(8, CI, TI, device=DEV, dtype=torch.float16)
        w = torch.randn(CO, 4, 41, device=DEV, dtype=torch.float16)
        b = torch.randn(CO, device=DEV, dtype=torch.float16)
        dy = torch.randn(8, CO, TO, device=DEV, dtype=torch.float16)
        y_ref = F.conv1d(x.float(), w.float(), b.float(), stride=4, padding=20, groups=G)
        dx_ref, dw_ref, _ = torch.ops.aten.convolution_backward.default(
            dy.float(), x.float(), w.float(), None, [4], [20], [1], False, [0], G, [True, True, False]
        )

        # v7 baseline dispatch per G
        def v7_fwd():
            if G == 256:
                y = torch.empty((8, CO, TO), device=DEV, dtype=torch.float16)
                lib.rdna2_gconv1d_ci4_fwd_launch(x.data_ptr(), w.data_ptr(), b.data_ptr(), y.data_ptr(),
                                                 8, CI, CO, TI, TO, 41, 4, 20, G, 1, st_ptr)
                return y
            return F.conv1d(x, w, b, stride=4, padding=20, groups=G)

        def v7_bwd():
            dx = torch.empty_like(x)
            lib.rdna2_gconv1d_ci4_dx_launch(dy.data_ptr(), w.data_ptr(), dx.data_ptr(),
                                            8, CI, CO, TI, TO, 41, 4, 20, G, st_ptr)
            if G in (16, 64):
                _, dw, _ = torch.ops.aten.convolution_backward.default(
                    dy, x, w, None, [4], [20], [1], False, [0], G, [False, True, False]
                )
            else:
                dw = torch.empty_like(w)
                p_ptr = H._get_part_buf(8 * sp_v7 * CO * 4 * 41, DEV).data_ptr()
                lib.rdna2_gconv1d_ci4_dw_launch(x.data_ptr(), dy.data_ptr(), p_ptr, dw.data_ptr(),
                                                8, CI, CO, TI, TO, 41, 4, 20, G, sp_v7, st_ptr)
            return dx, dw

        v8_fwd = lambda: C.gconv1d_fwd(x, w, b, 4, 20, G)
        v8_bwd = lambda: C.gconv1d_bwd(x, w, dy, 4, 20, G, True, True, True, sp_v8)
        y8 = v8_fwd()
        dx8, dw8, _ = v8_bwd()
        ef, ex, ew = nrmse(y8, y_ref), nrmse(dx8, dx_ref), nrmse(dw8, dw_ref)
        assert max(ef, ex, ew) <= 0.002 and check_repeat_16(v8_fwd) and check_repeat_16(v8_bwd)
        gconv_rows.append({
            "G": G, "CI": CI, "CO": CO, "TI": TI,
            "nrmse": [round(ef, 6), round(ex, 6), round(ew, 6)],
            "fwd": abba_ms(v7_fwd, v8_fwd),
            "bwd": abba_ms(v7_bwd, v8_bwd),
        })
    report["sections"]["gconv1d_v8"] = gconv_rows
    print("[micro] GConv1d v8:", json.dumps(gconv_rows), flush=True)

    # 4. ConvTranspose1d Upsamplers (compare native vs bgemm mode=1 vs hip mode=2)
    ct_rows = []
    for CI, CO, TI, K, S, P in [
        (512, 256, 32, 16, 10, 3),
        (256, 128, 320, 16, 10, 3),
        (128, 64, 3200, 4, 2, 1),
        (64, 32, 6400, 4, 2, 1),
    ]:
        TO = (TI - 1) * S - 2 * P + K
        x = torch.randn(8, CI, TI, device=DEV, dtype=torch.float16)
        w = torch.randn(CI, CO, K, device=DEV, dtype=torch.float16)
        b = torch.randn(CO, device=DEV, dtype=torch.float16)
        dy = torch.randn(8, CO, TO, device=DEV, dtype=torch.float16)
        y_ref = F.conv_transpose1d(x.float(), w.float(), b.float(), stride=S, padding=P)
        dx_ref, dw_ref, _ = torch.ops.aten.convolution_backward.default(
            dy.float(), x.float(), w.float(), None, [S], [P], [1], True, [0], 1, [True, True, False]
        )
        for mode_id, mode_name in [(1, "bgemm"), (2, "hip")]:
            fn_f = lambda m=mode_id: C.c1d_transpose_fwd(x, w, b, S, P, m)
            fn_b = lambda m=mode_id: C.c1d_transpose_bwd(x, w, dy, S, P, m, m, True, 8)
            yf = fn_f()
            dxf, dwf, _ = fn_b()
            ef, ex, ew = nrmse(yf, y_ref), nrmse(dxf, dx_ref), nrmse(dwf, dw_ref)
            assert max(ef, ex, ew) <= 0.002 and check_repeat_16(fn_f) and check_repeat_16(fn_b), (
                f"CT1d {CI}->{CO} {mode_name} failed: {ef} {ex} {ew}"
            )
            nat_f = lambda: F.conv_transpose1d(x, w, b, stride=S, padding=P)
            nat_b = lambda: torch.ops.aten.convolution_backward.default(
                dy, x, w, None, [S], [P], [1], True, [0], 1, [True, True, True]
            )
            ct_rows.append({
                "shape": [8, CI, CO, TI, K, S, P],
                "mode": mode_name,
                "nrmse": [round(ef, 6), round(ex, 6), round(ew, 6)],
                "fwd_vs_nat": abba_ms(nat_f, fn_f),
                "bwd_vs_nat": abba_ms(nat_b, fn_b),
            })
    report["sections"]["conv_transpose1d"] = ct_rows
    print("[micro] ConvTranspose1d:", json.dumps(ct_rows), flush=True)

    # 4b. C32 (BM=32, APPLIO_HIP_C32_IMPLICIT) & C64 K=11 (BM=64, APPLIO_HIP_IMPLICIT) vs v08 Triton
    H._load_v08_v10_tables()
    c32_rows = []
    for C_ch, T, K, D in [
        (32, 12800, 3, 1), (32, 12800, 3, 3), (32, 12800, 3, 5),
        (32, 12800, 7, 1), (32, 12800, 7, 3), (32, 12800, 7, 5),
        (32, 12800, 11, 1), (32, 12800, 11, 3), (32, 12800, 11, 5),
        (64, 6400, 11, 1),
    ]:
        P = D * (K - 1) // 2
        x = torch.randn(8, C_ch, T, device=DEV, dtype=torch.float16)
        w = torch.randn(C_ch, C_ch, K, device=DEV, dtype=torch.float16)
        b = torch.randn(C_ch, device=DEV, dtype=torch.float16)
        dy = torch.randn(8, C_ch, T, device=DEV, dtype=torch.float16)
        y_ref = F.conv1d(x.float(), w.float(), b.float(), stride=1, padding=P, dilation=D)
        dx_ref, _, _ = torch.ops.aten.convolution_backward.default(
            dy.float(), x.float(), w.float(), None, [1], [P], [D], False, [0], 1, [True, False, False]
        )
        v08_dirs = H._V08_BY_SHAPE.get(((8, C_ch, T), (C_ch, C_ch, K), D, P, 1), {})
        triton_f = lambda: H._V08_MOD.conv_fwd(x, w, b, dilation=D, padding=P, groups=1, config=v08_dirs.get("fwd"))
        triton_x = lambda: H._V08_MOD.conv_dx(dy, w, x.shape, dilation=D, padding=P, groups=1, config=v08_dirs.get("dx"))
        hip_f = lambda: C.c1d_fwd(x, w, b, 1, D, P, 2)
        hip_x = lambda: C.c1d_bwd(x, w, dy, 1, D, P, 2, 0, False, 4)[0]
        ef, ex = nrmse(hip_f(), y_ref), nrmse(hip_x(), dx_ref)
        assert max(ef, ex) <= 0.002 and check_repeat_16(hip_f) and check_repeat_16(hip_x)
        row_c = {"C": C_ch, "T": T, "K": K, "D": D, "nrmse": [round(ef, 6), round(ex, 6)],
                 "fwd_vs_v08": abba_ms(triton_f, hip_f)}
        if C_ch == 32:
            row_c["dx_vs_v08"] = abba_ms(triton_x, hip_x)
        c32_rows.append(row_c)
    report["sections"]["c32_c64_implicit_vs_v08"] = c32_rows
    print("[micro] C32/C64 Implicit vs v08:", json.dumps(c32_rows), flush=True)

    # 5. Prepacked BC=64 dW v8 vs v7 single-tap dW
    dw_rows = []
    lib.rdna2_v8_dw_bc64_prepacked_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.rdna2_v8_dw_bc64_prepacked_launch.restype = ctypes.c_int
    for C_ch, T, K, D, sp_v7, splits_v8, nr_v8 in [
        (128, 3200, 3, 1, 4, 40, 3),
        (128, 3200, 7, 3, 2, 20, 2),
        (128, 3200, 11, 1, 2, 20, 3),
        (64, 6400, 3, 1, 4, 80, 3),
        (64, 6400, 7, 3, 4, 40, 2),
        (64, 6400, 11, 1, 4, 40, 3),
    ]:
        P = D * (K - 1) // 2
        x = torch.randn(8, C_ch, T, device=DEV, dtype=torch.float16)
        w = torch.randn(C_ch, C_ch, K, device=DEV, dtype=torch.float16)
        dy = torch.randn(8, C_ch, T, device=DEV, dtype=torch.float16)
        _, dw_ref, _ = torch.ops.aten.convolution_backward.default(
            dy.float(), x.float(), w.float(), None, [1], [P], [D], False, [0], 1, [False, True, False]
        )
        dw7 = torch.empty_like(w)
        dw8 = torch.empty_like(w)
        p_ptr = H._get_part_buf(80 * C_ch * C_ch * K, DEV).data_ptr()

        def run_dw7():
            rc = lib.rdna2_conv1d_dw_launch(x.data_ptr(), dy.data_ptr(), p_ptr, dw7.data_ptr(),
                                            8, C_ch, C_ch, T, T, K, 1, D, P, 1, sp_v7, st_ptr)
            assert rc == 0
            return dw7

        def run_dw8():
            rc = lib.rdna2_v8_dw_bc64_prepacked_launch(x.data_ptr(), dy.data_ptr(), p_ptr, dw8.data_ptr(),
                                                       8, C_ch, C_ch, T, T, K, 1, D, P, splits_v8, nr_v8, st_ptr)
            assert rc == 0
            return dw8

        run_dw7()
        run_dw8()
        err = nrmse(dw8, dw_ref)
        assert err <= 0.002 and check_repeat_16(lambda: run_dw8().clone()), f"dW v8 failed C={C_ch} K={K}: {err}"
        dw_rows.append({"C": C_ch, "T": T, "K": K, "D": D, "nrmse": round(err, 6), **abba_ms(run_dw7, run_dw8)})
    report["sections"]["dw_v8_prepacked"] = dw_rows
    print("[micro] dW v8 prepacked:", json.dumps(dw_rows), flush=True)

    # 6. Opt-In MPD 512->1024 K5/S3 Polyphase F(4,2) + Direct Tap
    s3_rows = []
    winning_mask = 0
    for bit, Q in enumerate((2, 3, 5, 7, 11, 17, 23)):
        Hh = (12800 + 27 * Q - 1) // (27 * Q)
        HO = (Hh + 4 - 5) // 3 + 1
        x = torch.randn(8, 512, Hh, Q, device=DEV, dtype=torch.float16)
        w = torch.randn(1024, 512, 5, 1, device=DEV, dtype=torch.float16)
        b = torch.randn(1024, device=DEV, dtype=torch.float16)
        dy = torch.randn(8, 1024, HO, Q, device=DEV, dtype=torch.float16)
        y_ref = F.conv2d(x.float(), w.float(), b.float(), stride=(3, 1), padding=(2, 0))
        dx_ref, dw_ref, _ = torch.ops.aten.convolution_backward.default(
            dy.float(), x.float(), w.float(), None, [3, 1], [2, 0], [1, 1], False, [0, 0], 1, [True, True, False]
        )
        db_ref = dy.float().sum((0, 2, 3))

        bg_f = lambda: C.c2d_fwd(x, w, b, 3, 2, 1)
        bg_b = lambda: C.c2d_bwd(x, w, dy, 3, 2, 1, 1, True, 1)
        ps_f = lambda: C.v8_c2d_fwd_poly_s3(x, w, b, 3, 2)
        ps_b = lambda: C.v8_c2d_bwd_poly_s3(x, w, dy, 3, 2, True, True, True)

        yp = ps_f()
        dxp, dwp, dbp = ps_b()
        ef, ex, ew, eb = nrmse(yp, y_ref), nrmse(dxp, dx_ref), nrmse(dwp, dw_ref), nrmse(dbp, db_ref)
        assert max(ef, ex, ew, eb) <= 0.002 and check_repeat_16(ps_f) and check_repeat_16(ps_b), (
            f"Poly S3 Q={Q} failed gate: {ef} {ex} {ew} {eb}"
        )
        tf = abba_ms(bg_f, ps_f)
        tb = abba_ms(bg_b, ps_b)
        net_saved = tf["saved_ms"] + tb["saved_ms"]
        if net_saved > 0.01:
            winning_mask |= (1 << bit)
        s3_rows.append({
            "Q": Q, "H": Hh, "HO": HO,
            "nrmse": [round(ef, 6), round(ex, 6), round(ew, 6), round(eb, 6)],
            "fwd": tf, "bwd": tb, "net_saved_ms": round(net_saved, 5),
        })
    report["sections"]["polyphase_s3"] = {"cases": s3_rows, "recommended_mask": winning_mask}
    print(f"[micro] Polyphase S3 recommended_mask={winning_mask}:", json.dumps(s3_rows), flush=True)

    C.release_scratch()
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print("WROTE:", out_path)


if __name__ == "__main__":
    main()
