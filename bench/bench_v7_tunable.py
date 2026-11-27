"""Tune selected existing C++ GEMMs, then replay the CSV in a fresh process.

The parent starts one GPU worker at a time: verbose tuning, then quiet replay.
Replay compares the same full C++ convolution calls with TunableOp off/on.
Half input/output and the installed rocBLAS FP32 compute path are retained.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--families", default="mpd", help="Comma-separated mpd,c1d,k1,extra; extra selects only --extra-convs.")
    p.add_argument("--periods", default="2,7,37", help="Bounded MPD subset; accepts all eight periods.")
    p.add_argument("--directions", default="fwd", help="fwd,dx,dw,bwd; bwd includes dx,dw,db.")
    p.add_argument("--mpd-ci", type=int, default=1024)
    p.add_argument("--mpd-co", type=int, default=1024)
    p.add_argument("--mpd-stride", type=int, default=1)
    p.add_argument("--extra-convs", default="",
                   help="Append comma-separated CI:CO:K:T:D:S Conv1d BGEMM cases.")
    p.add_argument("--c1d-cases", default="128:7,128:11,256:3,256:7,256:11")
    p.add_argument("--k1-cases", default="192:192:148,192:384:148",
                   help="CI:CO:T tuples from frequent observed K1 GEMMs.")
    p.add_argument("--dilation", type=int, default=1)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--iters", type=int, default=12)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeat-checks", type=int, default=4)
    p.add_argument("--tuning-ms", type=int, default=30)
    p.add_argument("--tuning-iters", type=int, default=100)
    p.add_argument("--numeric-atol", type=float, default=1e-5)
    p.add_argument("--numeric-rtol", type=float, default=1e-5)
    p.add_argument("--output-dir", default="results/v7_tunable")
    p.add_argument("--replay-only", action="store_true",
                   help="Read existing selected.csv without any tuning or CSV changes.")
    p.add_argument("--phase", choices=("tune", "replay"), help=argparse.SUPPRESS)
    a = p.parse_args()
    assert a.samples >= 2 and a.samples % 2 == 0
    assert min(a.iters, a.warmup, a.repeat_checks, a.tuning_ms, a.tuning_iters, a.dilation) > 0
    # This is an autotuner candidate filter, independent of the unchanged
    # final FP32-convolution NRMSE <= 0.002 gate. 1e-5 is the default strict
    # screen; an explicit 1e-3 screen permits FP16 last-bit rounding changes.
    assert 0 <= a.numeric_atol <= 1e-3 and 0 <= a.numeric_rtol <= 1e-3
    assert set(a.families.split(",")) <= {"mpd", "c1d", "k1", "extra"}
    assert set(a.directions.split(",")) <= {"fwd", "dx", "dw", "bwd"}
    a.out = (ROOT / a.output_dir).resolve()
    return a


def cases(a):
    rows = []
    if "mpd" in a.families.split(","):
        # Each prior same-padded stride-3 MPD layer contributes a factor of 3.
        # ceil(ceil(12800/Q)/factor) == ceil(12800/(Q*factor)).
        upstream = {(1,32,3): 1, (32,128,3): 3, (128,512,3): 9,
                    (512,1024,3): 27, (1024,1024,1): 81}
        key = (a.mpd_ci, a.mpd_co, a.mpd_stride)
        assert key in upstream, f"Unsupported actual MPD layer {key}; expected one of {list(upstream)}"
        factor = upstream[key]
        for q in map(int, a.periods.split(",")):
            assert q in (2, 3, 5, 7, 11, 17, 23, 37)
            rows.append(dict(family="mpd", b=8, ci=a.mpd_ci, co=a.mpd_co,
                             h=(12800 + factor*q - 1)//(factor*q), q=q, k=5,
                             d=1, s=a.mpd_stride, upstream_stride=factor))
    if "c1d" in a.families.split(","):
        for pair in a.c1d_cases.split(","):
            c, k = map(int, pair.split(":"))
            assert c in (128, 256) and k in (3, 7, 11)
            rows.append(dict(family="c1d", b=8, ci=c, co=c, h=3200 if c == 128 else 320,
                             q=1, k=k, d=a.dilation, s=1))
    if "k1" in a.families.split(","):
        for item in a.k1_cases.split(","):
            ci, co, t = map(int, item.split(":"))
            assert min(ci, co, t) > 0
            rows.append(dict(family="k1", b=8, ci=ci, co=co, h=t, q=1, k=1, d=1, s=1))
    if a.extra_convs:
        for item in a.extra_convs.split(","):
            ci, co, k, t, d, s = map(int, item.split(":"))
            assert min(ci, co, k, t, d, s) > 0
            rows.append(dict(family="extra", b=8, ci=ci, co=co, h=t, q=1, k=k, d=d, s=s))
    assert rows
    return rows


def screening_metadata(a):
    return {
        "comparison": "elementwise allclose against the default Half GEMM output",
        "enabled": True, "atol": a.numeric_atol, "rtol": a.numeric_rtol,
        "default_atol": 1e-5, "default_rtol": 1e-5,
        "explicitly_broadened": a.numeric_atol > 1e-5 or a.numeric_rtol > 1e-5,
        "purpose": "candidate search only; broader explicit screening admits Half last-bit rounding differences",
        "compute_dtype_unchanged": "FP32 accumulation with Half inputs/outputs",
        "final_fp32_convolution_nrmse_limit": 0.002,
        "official_mpd_dstep_nrmse_limit": 0.0007,
        "mpd_gate_executed_by_this_bench": False,
    }


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def configure_worker(a):
    # API toggles must not be overridden by inherited cached environment values.
    for key in list(os.environ):
        if key.startswith("PYTORCH_TUNABLEOP_"):
            os.environ.pop(key)
    os.environ.update({
        "PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED": "0",
        "PYTORCH_TUNABLEOP_ROCBLAS_ENABLED": "1",
        "PYTORCH_TUNABLEOP_ROTATING_BUFFER_SIZE": "0",
        "PYTORCH_TUNABLEOP_VERBOSE": "3" if a.phase == "tune" else "0",
        "PYTORCH_TUNABLEOP_UNTUNED_FILENAME": str(a.out / (a.phase + "_untuned.csv")),
        "MIOPEN_FIND_MODE": "FAST",
        "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1": "0",
        "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53": "0",
        # Isolate the existing BGEMM path, independent of other candidate switches.
        "APPLIO_HIP_IMPLICIT": "0", "APPLIO_HIP_DW_MULTIR": "0",
        "APPLIO_HIP_CPP_AUTOGRAD": "0",
        "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
    })


def worker(a):
    configure_worker(a)
    import torch
    import torch.nn.functional as F
    import torch.cuda.tunable as tunable
    sys.path.insert(0, str(ROOT / "src"))
    import applio_hip_cpp as C

    torch.manual_seed(270711)
    torch.set_num_threads(1)
    tunable.set_filename(str(a.out / (a.phase + "_automatic.csv")), insert_device_ordinal=False)
    tunable.enable(False)
    tunable.tuning_enable(False)
    tunable.record_untuned_enable(a.phase == "replay")
    tunable.set_rotating_buffer_size(0)
    tunable.set_max_tuning_duration(a.tuning_ms)
    tunable.set_max_tuning_iterations(a.tuning_iters)
    tunable.set_numerical_check_tolerances(True, a.numeric_atol, a.numeric_rtol)
    selected = a.out / "selected.csv"
    if a.phase == "replay":
        assert selected.is_file(), selected
        assert tunable.read_file(str(selected)), "Tunable CSV validator/load failure"
        assert list(tunable.get_results()), "No selected solutions were loaded"

    report = {
        "phase": a.phase, "torch": torch.__version__, "hip": torch.version.hip,
        "device": torch.cuda.get_device_name(), "cases": [],
        "comparison": "same existing full allocating CPP call; TunableOp off versus on",
        "numerical_check": {"enabled": True, "atol": a.numeric_atol, "rtol": a.numeric_rtol},
        "candidate_screen": screening_metadata(a),
        "candidate_screen_executed": a.phase == "tune",
        "rotating_buffer": 0, "hipblaslt_enabled": False,
        "compute_contract": "Half input/output; installed GemmRocblas.h Half compute_type=f32",
        "validators": list(tunable.get_validators()),
        "source_sha256": {
            str(p.relative_to(ROOT)): sha(p)
            for p in sorted((ROOT / "src").rglob("*"))
            if p.is_file() and p.suffix in (".py", ".cpp", ".hip", ".h", ".hpp", ".so")
        },
    }

    if a.phase == "replay":
        prior = a.out / "tune.json"
        if prior.is_file():
            recorded = json.loads(prior.read_text())
            report["csv_selection_screen"] = recorded.get("candidate_screen", recorded.get("numerical_check"))
        else:
            report["csv_selection_screen"] = None

    def nrmse(x, y):
        x, y = x.double(), y.double()
        return float(((x-y).square().mean().sqrt() / (y.square().mean().sqrt()+1e-12)).item())

    def tensors(result):
        return [result] if isinstance(result, torch.Tensor) else [x for x in result if x is not None]

    def assert_parity(result, refs):
        rr, ff = tensors(result), tensors(refs)
        assert len(rr) == len(ff)
        errors = [nrmse(x, y) for x, y in zip(rr, ff)]
        assert all(torch.isfinite(x).all().item() for x in rr + ff)
        assert all(x <= 0.002 for x in errors), errors
        return errors

    def repeatable(fn, enabled):
        tunable.enable(enabled)
        first = tensors(fn())
        for _ in range(a.repeat_checks - 1):
            current = tensors(fn())
            assert all(torch.equal(x, y) for x, y in zip(first, current)), \
                "Fixed-input GEMM replay is not bitwise repeatable"
        return first

    def time_fn(fn):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(a.iters):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / a.iters

    for spec in cases(a):
        fam, b, ci, co, h, q, k, d, s = (spec[key] for key in ("family", "b", "ci", "co", "h", "q", "k", "d", "s"))
        p = d*(k-1)//2
        ho = (h + 2*p - d*(k-1) - 1)//s + 1
        assert ho > 0
        use2d = fam == "mpd"
        ish = (b,ci,h,q) if use2d else (b,ci,h)
        wsh = (co,ci,k,1) if use2d else (co,ci,k)
        osh = (b,co,ho,q) if use2d else (b,co,ho)
        x = torch.randn(ish, device="cuda", dtype=torch.float16)
        w = torch.randn(wsh, device="cuda", dtype=torch.float16)
        bias = torch.randn(co, device="cuda", dtype=torch.float16)
        dy = torch.randn(osh, device="cuda", dtype=torch.float16)
        for direction in a.directions.split(","):
            nx, nw, nb = direction in ("dx","bwd"), direction in ("dw","bwd"), direction == "bwd"
            if direction == "fwd":
                if use2d:
                    fn = lambda: C.c2d_fwd(x,w,bias,s,p,1)
                elif fam == "k1":
                    fn = lambda: C.c1d_k1_fwd(x,w,bias)
                else:
                    fn = lambda: C.c1d_fwd(x,w,bias,s,d,p,1)
            elif use2d:
                fn = lambda: C.c2d_bwd(x,w,dy,s,p,int(nx),int(nw),nb,1)
            elif fam == "k1":
                fn = lambda: C.c1d_k1_bwd(x,w,dy,nx,nw,nb)
            else:
                fn = lambda: C.c1d_bwd(x,w,dy,s,d,p,int(nx),int(nw),nb,1)
            row = dict(spec, direction=direction, padding=p, output_height=ho,
                       input_shape=ish, weight_shape=wsh, output_shape=osh)
            tunable.enable(False)
            for _ in range(a.warmup):
                fn()
            torch.cuda.synchronize()
            if a.phase == "tune":
                before = {(r[0],r[1]): list(r) for r in tunable.get_results()}
                tunable.enable(True)
                tunable.tuning_enable(True)
                start = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                row["tuning_wall_s"] = time.perf_counter() - start
                tunable.tuning_enable(False)
                after = {(r[0],r[1]): list(r) for r in tunable.get_results()}
                row["solutions_added"] = [v for key,v in after.items() if key not in before]
                assert after, "The requested CPP call produced no TunableOp result"
                with selected.open("w", newline="") as f:
                    writer = csv.writer(f, lineterminator="\n")
                    writer.writerows([["Validator", *v] for v in tunable.get_validators()])
                    writer.writerows(sorted(after.values()))
            else:
                tunable.enable(False)
                strides, pads, ds = ([s,1],[p,0],[1,1]) if use2d else ([s],[p],[d])
                if direction == "fwd":
                    conv = F.conv2d if use2d else F.conv1d
                    ref = conv(x.float(),w.float(),bias.float(),stride=strides,padding=pads,dilation=ds)
                else:
                    ref = torch.ops.aten.convolution_backward.default(
                        dy.float(),x.float(),w.float(),[co],strides,pads,ds,False,
                        [0]*len(strides),1,[nx,nw,nb])
                row["baseline_nrmse"] = assert_parity(fn(), ref)
                tunable.enable(True)
                row["tuned_nrmse"] = assert_parity(fn(), ref)
                del ref
                off = repeatable(fn, False)
                on = repeatable(fn, True)
                row["on_vs_off_nrmse"] = [nrmse(v,r) for v,r in zip(on,off)]
                row["repeat_checks_per_mode"] = a.repeat_checks
                row["bitwise_repeatable_off_on"] = True
                del off, on
                for enabled in (False, True):
                    tunable.enable(enabled)
                    for _ in range(a.warmup):
                        fn()
                torch.cuda.synchronize()
                pairs = []
                for index in range(a.samples):
                    pair = {}
                    order = (False,True) if index % 2 == 0 else (True,False)
                    for enabled in order:
                        tunable.enable(enabled)
                        assert tunable.is_enabled() == enabled
                        assert not tunable.tuning_is_enabled()
                        pair["on" if enabled else "off"] = time_fn(fn)
                    pair["order"] = list(order)
                    pairs.append(pair)
                row["pairs"] = pairs
                row["off_ms"] = statistics.median(p["off"] for p in pairs)
                row["on_ms"] = statistics.median(p["on"] for p in pairs)
                row["speedup"] = row["off_ms"]/row["on_ms"]
                row["saved_ms"] = row["off_ms"]-row["on_ms"]
            report["cases"].append(row)
            report["selected_results"] = list(tunable.get_results())
            print(json.dumps(row), flush=True)
            write_json(a.out / (a.phase + ".json"), report)
        del x, w, bias, dy
    tunable.enable(False)
    tunable.tuning_enable(False)
    return 0


def parse_tuning_log(path, a):
    groups, current = [], None
    for line in path.read_text(errors="replace").splitlines():
        m = re.search(r"finding fastest for (.+?)\((.*?)\) out of (\d+) candidates", line)
        if m:
            current = dict(op=m[1], signature=m[2], registered=int(m[3]),
                           unsupported=0, slow_skipped=0, numerics_rejected=0,
                           numerics_passed=0)
            groups.append(current)
        elif current is not None:
            if "unsupported id=" in line:
                current["unsupported"] += 1
            elif "skip slow instance" in line:
                current["slow_skipped"] += 1
            elif "numerics check failed for id=" in line:
                current["numerics_rejected"] += 1
            elif "verify numerics: PASSED" in line:
                current["numerics_passed"] += 1
    return {"groups": groups, "verbose_candidate_log_available": bool(groups),
            "candidate_screen": screening_metadata(a),
            "note": f"Numerical rejection under allclose atol={a.numeric_atol:g}, rtol={a.numeric_rtol:g} "
                    "is not evidence of no faster FP32-compute solution. "
                    "Candidate screening is separate from unchanged final convolution/MPD gates."}


def main():
    a = parse()
    if a.phase:
        return worker(a)
    a.out.mkdir(parents=True, exist_ok=True)
    selected = a.out / "selected.csv"
    if not a.replay_only and selected.exists():
        raise RuntimeError("Use a fresh output directory, or --replay-only for the existing CSV.")
    phases = ("replay",) if a.replay_only else ("tune", "replay")
    argv = [x for x in sys.argv[1:] if x != "--replay-only"]
    summary = {"cases_requested": cases(a), "phases": {}, "csv": str(selected),
               "candidate_screen": screening_metadata(a)}
    for phase in phases:
        before = sha(selected) if phase == "replay" else None
        log = a.out / (phase + ".log")
        with log.open("w") as f:
            rc = subprocess.call([sys.executable, "-B", str(Path(__file__).resolve()),
                                  *argv, "--phase", phase], stdout=f, stderr=subprocess.STDOUT)
        summary["phases"][phase] = {"rc": rc, "log": str(log)}
        if phase == "tune":
            summary["tuning_log_summary"] = parse_tuning_log(log, a)
            write_json(a.out / "tuning_log_summary.json", summary["tuning_log_summary"])
        if phase == "replay":
            summary["csv_unchanged_after_replay"] = before == sha(selected)
            assert summary["csv_unchanged_after_replay"], "Replay changed selected.csv"
            missing = []
            for path in sorted(a.out.glob("replay_untuned*.csv")):
                with path.open(newline="") as f:
                    missing += [r for r in csv.reader(f) if r and r[0].startswith(("GemmTunableOp_", "GemmStridedBatchedTunableOp_"))]
            summary["replay_untuned_rows"] = missing
            if missing:
                rc = rc or 1
                summary["phases"][phase]["error"] = "CSV misses: replay used untuned GEMMs"
        write_json(a.out / "summary.json", summary)
        print(json.dumps(summary["phases"][phase]), flush=True)
        if rc:
            print(log.read_text(errors="replace")[-7000:], flush=True)
            return rc
    print(json.dumps({"summary": str(a.out/"summary.json"), "selected_csv": str(selected)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
