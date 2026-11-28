#!/usr/bin/env python3
"""Offline rocBLAS TunableOp sweep + fresh-process replay for untuned v8 Half GEMMs.

Extends the immutable 56-row v7 Winograd table (src/tuning/gfx1030_torch211_rocblas56_winograd.csv)
without modifying it, tuning and replay-validating untuned RVC40k/B8 GEMM shapes:
  1. MPD 512->1024 K5/S3 missing N=1280 (Q=2,5 fwd/dx/dw) + missing N=1320,1480 dx + N=1360 dw.
  2. MPD 128->512 K5/S3 missing periods (fwd & dx).
  3. Generator C=128 T=3200 K=7,11 (fwd & dx) and C=256 T=320 K=11 (fwd).
  4. Generator ConvTranspose1d 512->256 K16/S10 (N=256) & 256->128 K16/S10 (N=2560) & 128->64 (dw).
  5. Opt-in Polyphase S3 batched GEMMs (B=5, M=1024, K=1024, Nt in 320..408) & W2 direct GEMMs.

Two-phase serial subprocess design:
  --phase tune  : runs TunableOp tuning (1e-3 screen) on disjoint new keys, writes candidates.csv.
  --phase replay: fresh process loads fixed + candidates read-only, verifies 16-run bitwise
                  repeatability + FP32 Conv/GEMM NRMSE <= 0.002 + symmetric ABBA whole-call win.
Exports strictly winning combined table to src/tuning/gfx1030_torch211_rocblas56_v8.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
from applio_gemm_tuning import csv_manifest, display_path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, validators, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerows([["Validator", *v] for v in validators])
        writer.writerows(sorted(rows))


def row_map(rows):
    res = {}
    for row in rows:
        key = tuple(row[:2])
        if len(row) != 4 or key in res:
            raise ValueError(f"Malformed/duplicate solution: {row}")
        res[key] = list(row)
    return res


def build_specs(include_poly_s3: bool):
    specs = []
    # 1. MPD 512->1024 K5/S3 (all 8 periods fwd/dx/dw; already-present keys will be filtered out cleanly)
    for q in (2, 3, 5, 7, 11, 17, 23, 37):
        h = (12800 + 27 * q - 1) // (27 * q)
        for d in ("fwd", "dx", "dw"):
            specs.append({"kind": "c2d", "B": 8, "CI": 512, "CO": 1024, "H": h, "Q": q, "K": 5, "S": 3, "D": 1, "P": 2, "dir": d})
    # 2. MPD 128->512 K5/S3 (fwd & dx; dw uses Direct HIP)
    for q in (2, 3, 5, 7, 11, 17, 23, 37):
        h = (12800 + 9 * q - 1) // (9 * q)
        for d in ("fwd", "dx"):
            specs.append({"kind": "c2d", "B": 8, "CI": 128, "CO": 512, "H": h, "Q": q, "K": 5, "S": 3, "D": 1, "P": 2, "dir": d})
    # 3. Generator BGEMM Conv1d shapes
    for CI, CO, T, K, D in [
        (128, 128, 3200, 11, 1),
        (128, 128, 3200, 7, 1),
        (256, 256, 320, 11, 1),
        (256, 256, 320, 7, 1),
        (256, 256, 320, 3, 1),
    ]:
        P = D * (K - 1) // 2
        for d in ("fwd", "dx", "dw"):
            if CI == 128 and d == "dw":
                continue
            specs.append({"kind": "c1d", "B": 8, "CI": CI, "CO": CO, "H": T, "Q": 1, "K": K, "S": 1, "D": D, "P": P, "dir": d})
    # 4. ConvTranspose1d BGEMM upsamplers
    for CI, CO, TI, K, S, P, dirs in [
        (512, 256, 32, 16, 10, 3, ("fwd", "dx", "dw")),
        (256, 128, 320, 16, 10, 3, ("fwd", "dx", "dw")),
        (128, 64, 3200, 4, 2, 1, ("dw",)),
    ]:
        for d in dirs:
            specs.append({"kind": "ct1d", "B": 8, "CI": CI, "CO": CO, "H": TI, "Q": 1, "K": K, "S": S, "D": 1, "P": P, "dir": d})
    # 5. Opt-in Polyphase S3 GEMMs
    if include_poly_s3:
        for q in (2, 3, 5, 7, 11, 17, 23):
            h = (12800 + 27 * q - 1) // (27 * q)
            for d in ("fwd", "dx", "dw"):
                specs.append({"kind": "poly_s3", "B": 8, "CI": 512, "CO": 1024, "H": h, "Q": q, "K": 5, "S": 3, "D": 1, "P": 2, "dir": d})
    return specs


def configure_env(phase: str):
    for k in list(os.environ):
        if k.startswith("PYTORCH_TUNABLEOP_"):
            os.environ.pop(k)
    os.environ.pop("APPLIO_HIP_TUNABLE_CSV", None)
    os.environ.update({
        "PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED": "0",
        "PYTORCH_TUNABLEOP_ROCBLAS_ENABLED": "1",
        "PYTORCH_TUNABLEOP_ROTATING_BUFFER_SIZE": "0",
        "PYTORCH_TUNABLEOP_VERBOSE": "0",
        "APPLIO_DIRECT_HIP": "0",
        "APPLIO_HIP_WINOGRAD": "0",
        "APPLIO_HIP_WINOGRAD_S3": "0",
        "MIOPEN_FIND_MODE": "FAST",
        "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1": "0",
        "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53": "0",
        "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
    })


def worker(args):
    configure_env(args.phase)
    import torch
    import torch.nn.functional as F
    import torch.cuda.tunable as tunable
    import applio_hip_cpp as C

    torch.set_num_threads(1)
    DEV = torch.device("cuda:0")
    fixed = csv_manifest(args.baseline_csv)
    fixed_rows = row_map(fixed["source_solutions"])

    out_dir = Path(args.output_dir).resolve()
    tmp_priv_dir = Path(tempfile.mkdtemp(prefix=f"applio_tune_{args.phase}_{os.getpid()}_"))
    private = tmp_priv_dir / "auto.csv"
    tunable.set_filename(str(private), insert_device_ordinal=False)
    tunable.enable(False)
    tunable.tuning_enable(False)
    tunable.record_untuned_enable(False)
    tunable.set_rotating_buffer_size(0)
    tunable.set_max_tuning_duration(args.tuning_ms)
    tunable.set_max_tuning_iterations(args.tuning_iters)
    tunable.set_numerical_check_tolerances(True, 1e-3, 1e-3)
    validators = [list(v) for v in tunable.get_validators()]
    if dict(validators) != dict(fixed["source_validators"]):
        raise RuntimeError("Validator mismatch against fixed baseline CSV")
    if not tunable.read_file(str(args.baseline_csv)):
        raise RuntimeError("Failed to load fixed baseline CSV")

    cand_csv = out_dir / "candidates.csv"
    cand_rows = {}
    if args.phase == "replay":
        cm = csv_manifest(cand_csv)
        cand_rows = row_map(cm["source_solutions"])
        if not tunable.read_file(str(cand_csv)):
            raise RuntimeError("Failed to load candidate CSV")

    def make_call_and_ref(spec):
        knd, B, CI, CO, Hh, Q, K, S, D, P, d = (
            spec["kind"], spec["B"], spec["CI"], spec["CO"], spec["H"],
            spec["Q"], spec["K"], spec["S"], spec["D"], spec["P"], spec["dir"],
        )
        torch.manual_seed(1000 + CI + CO + Hh + Q)
        if knd == "c2d":
            HO = (Hh + 2 * P - K) // S + 1
            x = torch.randn(B, CI, Hh, Q, device=DEV, dtype=torch.float16)
            w = torch.randn(CO, CI, K, 1, device=DEV, dtype=torch.float16)
            b = torch.randn(CO, device=DEV, dtype=torch.float16)
            dy = torch.randn(B, CO, HO, Q, device=DEV, dtype=torch.float16)
            if d == "fwd":
                fn = lambda: C.c2d_fwd(x, w, b, S, P, 1)
                ref = F.conv2d(x.float(), w.float(), b.float(), stride=(S, 1), padding=(P, 0)) if args.phase == "replay" else None
            elif d == "dx":
                fn = lambda: C.c2d_bwd(x, w, dy, S, P, 1, 0, False, 1)[0]
                ref = torch.ops.aten.convolution_backward.default(
                    dy.float(), x.float(), w.float(), None, [S, 1], [P, 0], [1, 1], False, [0, 0], 1, [True, False, False]
                )[0] if args.phase == "replay" else None
            else:
                fn = lambda: C.c2d_bwd(x, w, dy, S, P, 0, 1, False, 1)[1]
                ref = torch.ops.aten.convolution_backward.default(
                    dy.float(), x.float(), w.float(), None, [S, 1], [P, 0], [1, 1], False, [0, 0], 1, [False, True, False]
                )[1] if args.phase == "replay" else None
            return fn, ref
        if knd == "c1d":
            x = torch.randn(B, CI, Hh, device=DEV, dtype=torch.float16)
            w = torch.randn(CO, CI, K, device=DEV, dtype=torch.float16)
            b = torch.randn(CO, device=DEV, dtype=torch.float16)
            dy = torch.randn(B, CO, Hh, device=DEV, dtype=torch.float16)
            if d == "fwd":
                fn = lambda: C.c1d_fwd(x, w, b, S, D, P, 1)
                ref = F.conv1d(x.float(), w.float(), b.float(), stride=S, padding=P, dilation=D) if args.phase == "replay" else None
            elif d == "dx":
                fn = lambda: C.c1d_bwd(x, w, dy, S, D, P, 1, 0, False, 1)[0]
                ref = torch.ops.aten.convolution_backward.default(
                    dy.float(), x.float(), w.float(), None, [S], [P], [D], False, [0], 1, [True, False, False]
                )[0] if args.phase == "replay" else None
            else:
                fn = lambda: C.c1d_bwd(x, w, dy, S, D, P, 0, 1, False, 1)[1]
                ref = torch.ops.aten.convolution_backward.default(
                    dy.float(), x.float(), w.float(), None, [S], [P], [D], False, [0], 1, [False, True, False]
                )[1] if args.phase == "replay" else None
            return fn, ref
        if knd == "ct1d":
            TO = (Hh - 1) * S - 2 * P + K
            x = torch.randn(B, CI, Hh, device=DEV, dtype=torch.float16)
            w = torch.randn(CI, CO, K, device=DEV, dtype=torch.float16)
            b = torch.randn(CO, device=DEV, dtype=torch.float16)
            dy = torch.randn(B, CO, TO, device=DEV, dtype=torch.float16)
            if d == "fwd":
                fn = lambda: C.c1d_transpose_fwd(x, w, b, S, P, 1)
                ref = F.conv_transpose1d(x.float(), w.float(), b.float(), stride=S, padding=P) if args.phase == "replay" else None
            elif d == "dx":
                fn = lambda: C.c1d_transpose_bwd(x, w, dy, S, P, 1, 0, False, 1)[0]
                ref = torch.ops.aten.convolution_backward.default(
                    dy.float(), x.float(), w.float(), None, [S], [P], [1], True, [0], 1, [True, False, False]
                )[0] if args.phase == "replay" else None
            else:
                fn = lambda: C.c1d_transpose_bwd(x, w, dy, S, P, 0, 1, False, 1)[1]
                ref = torch.ops.aten.convolution_backward.default(
                    dy.float(), x.float(), w.float(), None, [S], [P], [1], True, [0], 1, [False, True, False]
                )[1] if args.phase == "replay" else None
            return fn, ref
        # poly_s3
        HO = (Hh + 2 * P - K) // S + 1
        x = torch.randn(B, CI, Hh, Q, device=DEV, dtype=torch.float16)
        w = torch.randn(CO, CI, K, 1, device=DEV, dtype=torch.float16)
        b = torch.randn(CO, device=DEV, dtype=torch.float16)
        dy = torch.randn(B, CO, HO, Q, device=DEV, dtype=torch.float16)
        if d == "fwd":
            fn = lambda: C.v8_c2d_fwd_poly_s3(x, w, b, S, P)
            ref = F.conv2d(x.float(), w.float(), b.float(), stride=(S, 1), padding=(P, 0)) if args.phase == "replay" else None
        elif d == "dx":
            fn = lambda: C.v8_c2d_bwd_poly_s3(x, w, dy, S, P, True, False, False)[0]
            ref = torch.ops.aten.convolution_backward.default(
                dy.float(), x.float(), w.float(), None, [S, 1], [P, 0], [1, 1], False, [0, 0], 1, [True, False, False]
            )[0] if args.phase == "replay" else None
        else:
            fn = lambda: C.v8_c2d_bwd_poly_s3(x, w, dy, S, P, False, True, False)[1]
            ref = torch.ops.aten.convolution_backward.default(
                dy.float(), x.float(), w.float(), None, [S, 1], [P, 0], [1, 1], False, [0, 0], 1, [False, True, False]
            )[1] if args.phase == "replay" else None
        return fn, ref

    def nrmse(a, b):
        af, bf = a.double(), b.double()
        return float(((af - bf).square().mean().sqrt() / bf.square().mean().sqrt().clamp_min(1e-30)).item())

    specs = build_specs(args.include_poly_s3)
    cases_out = []
    with torch.no_grad():
        for idx, spec in enumerate(specs):
            fn, ref = make_call_and_ref(spec)
            if args.phase == "tune":
                tunable.enable(True)
                tunable.tuning_enable(False)
                before = row_map(tunable.get_results())
                # Probe whether any untuned GEMM occurs by enabling tuning
                tunable.tuning_enable(True)
                try:
                    fn()
                    torch.cuda.synchronize()
                finally:
                    tunable.tuning_enable(False)
                after = row_map(tunable.get_results())
                # Verify fixed baseline rows were never mutated
                for k, v in fixed_rows.items():
                    if after.get(k, [None, None, None])[2] != v[2]:
                        raise RuntimeError(f"Fixed row mutated: {k}")
                added = [v for k, v in after.items() if k not in before]
                all_new = [v for k, v in after.items() if k not in fixed_rows]
                write_csv(cand_csv, validators, all_new)
                cases_out.append({"index": idx, "spec": spec, "added": added})
            else:
                # Replay: compare TunableOp OFF (default rocBLAS) vs ON (loaded table)
                # Note: only evaluate specs whose GEMMs are not already in fixed_rows, or measure whole call cleanly
                tunable.enable(False)
                out_off = fn()
                err_off = nrmse(out_off, ref)
                rep_off = all(torch.equal(out_off, fn()) for _ in range(15))
                tunable.enable(True)
                out_on = fn()
                err_on = nrmse(out_on, ref)
                rep_on = all(torch.equal(out_on, fn()) for _ in range(15))
                valid = (err_off <= 0.002 and err_on <= 0.002 and rep_off and rep_on)

                for state in (False, True):
                    tunable.enable(state)
                    for _ in range(args.warmup):
                        fn()
                torch.cuda.synchronize()
                off_t, on_t = [], []
                for r in range(args.rounds):
                    seq = [False, True, True, False] if (r % 2 == 0) else [True, False, False, True]
                    for st_flag in seq:
                        tunable.enable(st_flag)
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record()
                        for _ in range(args.iters):
                            fn()
                        e1.record()
                        e1.synchronize()
                        (on_t if st_flag else off_t).append(e0.elapsed_time(e1) / args.iters)
                med_off = statistics.median(off_t)
                med_on = statistics.median(on_t)
                cases_out.append({
                    "index": idx, "spec": spec, "valid": valid,
                    "err_off": err_off, "err_on": err_on,
                    "off_ms": med_off, "on_ms": med_on, "saved_ms": med_off - med_on,
                })

    C.release_scratch()
    tunable.enable(False)
    tunable.tuning_enable(False)
    shutil.rmtree(tmp_priv_dir, ignore_errors=True)
    report = {
        "phase": args.phase,
        "validators": validators,
        "cases": cases_out,
        "baseline_unchanged": sha(args.baseline_csv) == fixed["source_sha256"],
    }
    write_json(out_dir / f"{args.phase}.json", report)
    if not report["baseline_unchanged"]:
        raise RuntimeError("Baseline CSV mutated!")
    return 0


def merge_winners(args):
    out_dir = Path(args.output_dir).resolve()
    fixed = csv_manifest(args.baseline_csv)
    fixed_rows = row_map(fixed["source_solutions"])
    cand = csv_manifest(out_dir / "candidates.csv")
    cand_rows = row_map(cand["source_solutions"])
    tune_rep = json.loads((out_dir / "tune.json").read_text())
    replay_rep = json.loads((out_dir / "replay.json").read_text())

    # Map each newly added key to the replay case(s) where it first appeared
    key_cases: dict[tuple[str, str], list[dict]] = {}
    for tc, rc in zip(tune_rep["cases"], replay_rep["cases"]):
        for row in tc["added"]:
            key_cases.setdefault(tuple(row[:2]), []).append(rc)

    accepted, rejected = [], []
    for key, row in sorted(cand_rows.items()):
        if key in fixed_rows:
            continue
        cases = key_cases.get(key, [])
        reasons = []
        if row[2] == "Default":
            reasons.append("default_solution")
        if not cases or not all(c["valid"] for c in cases):
            reasons.append("invalid_or_unmapped")
        if cases and any(c["saved_ms"] < -0.002 for c in cases):
            reasons.append("regresses_whole_call")
        if cases and not any(c["saved_ms"] >= 0.003 or (c["saved_ms"] / max(c["off_ms"], 1e-6)) >= 0.015 for c in cases):
            reasons.append("below_saving_threshold")
        (rejected if reasons else accepted).append({"row": row, "reasons": reasons})

    combined_rows = list(fixed_rows.values()) + [x["row"] for x in accepted]
    out_csv = Path(args.export_csv).resolve()
    write_csv(out_csv, fixed["source_validators"], combined_rows)
    checked = csv_manifest(out_csv)
    selection = {
        "baseline_rows": len(fixed_rows),
        "new_accepted": len(accepted),
        "new_rejected": len(rejected),
        "total_rows": checked["source_row_count"],
        "export_csv": display_path(out_csv),
        "export_sha256": checked["source_sha256"],
        "accepted": accepted,
        "rejected": rejected,
    }
    write_json(out_dir / "selection.json", selection)
    print(json.dumps({k: selection[k] for k in ("baseline_rows", "new_accepted", "new_rejected", "total_rows", "export_csv", "export_sha256")}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline-csv", default=str(SRC / "tuning/gfx1030_torch211_rocblas56_winograd.csv"))
    ap.add_argument("--output-dir", default=str(ROOT / "results/v8_gemm_tuning"))
    ap.add_argument("--export-csv", default=str(SRC / "tuning/gfx1030_torch211_rocblas56_v8.csv"))
    ap.add_argument("--include-poly-s3", action="store_true")
    ap.add_argument("--tuning-ms", type=int, default=80)
    ap.add_argument("--tuning-iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--phase", choices=("tune", "replay"), help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.phase:
        return worker(args)

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_sha = sha(args.baseline_csv)
    for ph in ("tune", "replay"):
        log_path = out_dir / f"{ph}.log"
        with log_path.open("w") as lf:
            rc = subprocess.call([sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:], "--phase", ph],
                                 cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
        if rc != 0:
            print(log_path.read_text(errors="replace")[-3000:], flush=True)
            raise SystemExit(rc)
    assert sha(args.baseline_csv) == base_sha, "Immutable baseline CSV changed!"
    merge_winners(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
