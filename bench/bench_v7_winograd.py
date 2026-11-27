#!/usr/bin/env python3
"""Full-allocation HIP Winograd F(2,5)/F(4,5) versus existing MPD BGEMM.

This is a microbench, not a production dispatch switch. Run on an idle GPU.
Numerical/repeatability failures are recorded for every case; speed is not a gate.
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
import time

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PERIODS = (2,3,5,7,11,17,23,37)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--tile", type=int, choices=(2,4))
    group.add_argument("--tiles", default=None, help="Comma-separated tile sizes; default 2,4.")
    p.add_argument("--periods", default="2,3,5,7,11,17,23,37")
    p.add_argument("--directions", default="fwd,dx,dw",
                   help="fwd,dx,dw,bwd; bwd includes dx,dw,db and exact db comparison.")
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--iters", type=int, default=12)
    p.add_argument("--abba-rounds", type=int, default=4)
    p.add_argument("--repeat-checks", type=int, default=16)
    p.add_argument("--seed", type=int, default=270711)
    p.add_argument("--tunable-csv", type=Path, default=None,
                   help="Immutable selected CSV applied identically to baseline and Winograd; tuning stays off.")
    p.add_argument("--output", type=Path, default=ROOT/"results/v7_winograd.json")
    a = p.parse_args()
    a.tiles = [a.tile] if a.tile is not None else list(map(int,(a.tiles or "2,4").split(",")))
    a.periods = list(map(int,a.periods.split(",")))
    a.directions = a.directions.split(",")
    if (not a.tiles or len(a.tiles) != len(set(a.tiles)) or not set(a.tiles) <= {2,4}):
        p.error("--tiles must contain unique values from 2,4")
    if (not a.periods or len(a.periods) != len(set(a.periods)) or not set(a.periods) <= set(PERIODS)):
        p.error("--periods must be a unique subset of 2,3,5,7,11,17,23,37")
    if (not a.directions or len(a.directions) != len(set(a.directions)) or
            not set(a.directions) <= {"fwd","dx","dw","bwd"}):
        p.error("--directions must be a unique subset of fwd,dx,dw,bwd")
    if min(a.warmup,a.iters,a.abba_rounds,a.repeat_checks) < 1:
        p.error("warmup, iters, ABBA rounds, and repeat checks must be positive")
    a.output = a.output.resolve()
    if a.tunable_csv is not None:
        a.tunable_csv = a.tunable_csv.resolve(strict=True)
    return a


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def write_report(path, report):
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


def main():
    a = parse_args()
    sys.path.insert(0,str(SRC))
    from applio_gemm_tuning import (
        CSV_ENV, prepare_environment, install_gemm_tuning,
        tuning_state, assert_readonly_state,
    )
    if a.tunable_csv is not None:
        os.environ[CSV_ENV] = str(a.tunable_csv)
    prepare_environment(enabled=a.tunable_csv is not None)
    os.environ.update({
        "MIOPEN_FIND_MODE":"FAST",
        "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1":"0",
        "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53":"0",
        "APPLIO_HIP_WINOGRAD":"0",
        "HSA_DISABLE_COREDUMP_ON_EXCEPTION":"1",
    })

    import torch
    import torch.nn.functional as F
    import torch.cuda.tunable as tunable
    import applio_hip_cpp as C

    torch.set_num_threads(1)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.tunable_csv is None:
        tunable.enable(False)
        tunable.tuning_enable(False)
        tunable.record_untuned_enable(False)
    initial_tuning = install_gemm_tuning(a.output.parent)
    if not hasattr(C,"v7_c2d_fwd_winograd") or not hasattr(C,"v7_c2d_bwd_winograd"):
        raise RuntimeError("Rebuild with v7_winograd_cpp.h and register_v7_winograd first")
    files = [SRC/"v7_winograd.hip", SRC/"v7_winograd_cpp.h",
             SRC/"rdna2_applio_full.hip", SRC/"applio_hip_cpp.cpp",
             SRC/"librdna2_applio_full.so", Path(C.__file__), Path(__file__)]
    report = {
        "schema":"applio_v7_winograd_microbench",
        "status":"RUNNING",
        "torch":str(torch.__version__), "hip":torch.version.hip,
        "device":torch.cuda.get_device_name(),
        "tiles":a.tiles,"periods":a.periods,"directions":a.directions,
        "warmup":a.warmup,"iterations_per_block":a.iters,
        "abba_rounds":a.abba_rounds,"repeat_checks":a.repeat_checks,
        "nrmse_limit":0.002,
        "comparison":"Same full allocating C++ call; existing c2d BGEMM versus Winograd",
        "timing_includes":["tensor allocations","input transform","weight transform",
                           "full-batch Half batched GEMM","inverse transform","bias when requested"],
        "baseline_modes":{"fwd":1,"dx":1,"dw":1},
        "winograd_compute":"FP32 transforms rounded to Half; Half GEMM operands/output with FP32 accumulation; FP32 inverse",
        "dweight_reduction":"One full-batch/tile/period GEMM per transform point; no Half per-batch partial sum",
        "new_batched_gemm_tuning":False,
        "tunable_same_for_both_paths":True,
        "gemm_tuning_initial":initial_tuning,
        "source_sha256":{str(p.relative_to(ROOT)):file_sha(p) for p in files if p.is_file()},
        "cases":[],
        "production_dispatch_installed_by_this_bench":False,
        "official_mpd_gradient_gate_executed":False,
    }
    write_report(a.output,report)

    def tensor_list(result):
        return [result] if isinstance(result,torch.Tensor) else [v for v in result if v is not None]

    def compare(result, reference):
        got, ref = tensor_list(result), tensor_list(reference)
        if len(got) != len(ref):
            return dict(pass_gate=False,error="Output count mismatch")
        errors, finite, shapes, dtypes = [], [], [], []
        for value, expected in zip(got,ref):
            ok = bool(torch.isfinite(value).all()) and bool(torch.isfinite(expected).all())
            finite.append(ok)
            shapes.append(list(value.shape))
            dtypes.append(str(value.dtype))
            if ok:
                av,bv = value.detach().double(),expected.detach().double()
                err = float((av-bv).square().mean().sqrt() /
                            bv.square().mean().sqrt().clamp_min(1e-30))
                errors.append(err if math.isfinite(err) else None)
            else:
                errors.append(None)
        return dict(pass_gate=all(finite) and all(e is not None and e <= .002 for e in errors),
                    nrmse=errors,all_finite=all(finite),output_shapes=shapes,output_dtypes=dtypes)

    def repeatable(fn, reference):
        expected = tensor_list(reference)
        for i in range(1,a.repeat_checks):
            actual = tensor_list(fn())
            if len(actual) != len(expected) or not all(torch.equal(v,z) for v,z in zip(actual,expected)):
                return dict(pass_gate=False,observations=i+1,requested=a.repeat_checks)
        return dict(pass_gate=True,observations=a.repeat_checks,requested=a.repeat_checks)

    def timed(fn):
        torch.cuda.synchronize()
        start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        wall_start = time.perf_counter()
        start.record()
        for _ in range(a.iters):
            fn()
        end.record()
        end.synchronize()
        return dict(event_ms=start.elapsed_time(end)/a.iters,
                    host_wall_ms=(time.perf_counter()-wall_start)*1000/a.iters)

    def time_abba(baseline,candidate):
        for _ in range(a.warmup):
            baseline()
            candidate()
        torch.cuda.synchronize()
        samples = []
        for round_id in range(a.abba_rounds):
            for pos,label in enumerate(("baseline","winograd","winograd","baseline")):
                samples.append(dict(round=round_id,position=pos,arm=label,
                                    **timed(baseline if label=="baseline" else candidate)))
        result = {"blocks":samples}
        for label in ("baseline","winograd"):
            sub = [r for r in samples if r["arm"]==label]
            result[label] = {key:statistics.median(r[key] for r in sub)
                             for key in ("event_ms","host_wall_ms")}
        result["speedup"] = result["baseline"]["event_ms"]/result["winograd"]["event_ms"]
        result["saved_ms"] = result["baseline"]["event_ms"]-result["winograd"]["event_ms"]
        result["faster_in_this_microbench"] = result["speedup"]>1
        return result

    try:
        with torch.no_grad():
            for q in a.periods:
                # Four preceding same-padded stride-3 stages: ceil(12800/(81*Q)).
                b,ci,co,h = 8,1024,1024,(12800+81*q-1)//(81*q)
                torch.manual_seed(a.seed+q)
                x = torch.randn((b,ci,h,q),device="cuda",dtype=torch.float16)
                w = torch.randn((co,ci,5,1),device="cuda",dtype=torch.float16)
                bias = torch.randn(co,device="cuda",dtype=torch.float16)
                dy = torch.randn((b,co,h,q),device="cuda",dtype=torch.float16)
                xf,wf,bf,dyf = x.float(),w.float(),bias.float(),dy.float()
                yref = F.conv2d(xf,wf,bf,stride=(1,1),padding=(2,0))
                grads_ref = torch.ops.aten.convolution_backward.default(
                    dyf,xf,wf,[co],[1,1],[2,0],[1,1],False,[0,0],1,[True,True,True])
                for tile in a.tiles:
                    for direction in a.directions:
                        nx,nw,nb = (direction in ("dx","bwd"),direction in ("dw","bwd"),direction=="bwd")
                        if direction=="fwd":
                            baseline = lambda:C.c2d_fwd(x,w,bias,1,2,1)
                            candidate = lambda:C.v7_c2d_fwd_winograd(x,w,bias,1,2,tile)
                            reference = yref
                        else:
                            baseline = lambda:C.c2d_bwd(x,w,dy,1,2,int(nx),int(nw),nb,1)
                            candidate = lambda:C.v7_c2d_bwd_winograd(x,w,dy,1,2,nx,nw,nb,tile)
                            reference = tuple(v for v,needed in zip(grads_ref,(nx,nw,nb)) if needed)
                        row = dict(tile=tile,alpha=tile+4,period=q,B=b,CI=ci,CO=co,H=h,Q=q,
                                   tiles_per_column=(h+tile-1)//tile,
                                   transformed_N=b*((h+tile-1)//tile)*q,
                                   direction=direction,input_shape=list(x.shape),weight_shape=list(w.shape))
                        base_out,candidate_out = baseline(),candidate()
                        row["baseline_vs_fp32"] = compare(base_out,reference)
                        row["winograd_vs_fp32"] = compare(candidate_out,reference)
                        row["winograd_vs_baseline"] = compare(candidate_out,base_out)
                        row["baseline_repeatability"] = repeatable(baseline,base_out)
                        row["winograd_repeatability"] = repeatable(candidate,candidate_out)
                        reasons = []
                        for key in ("baseline_vs_fp32","winograd_vs_fp32",
                                    "baseline_repeatability","winograd_repeatability"):
                            if not row[key]["pass_gate"]:
                                reasons.append(key)
                        if direction=="bwd":
                            row["bias_grad_bitwise_equal"] = bool(torch.equal(base_out[2],candidate_out[2]))
                            try:
                                assert row["bias_grad_bitwise_equal"], "Winograd BCL db differs from existing BGEMM CN db"
                            except AssertionError as exc:
                                reasons.append(str(exc))
                        row["timing"] = time_abba(baseline,candidate)
                        row["status"] = "PASS" if not reasons else "FAIL"
                        row["failure_reasons"] = reasons
                        report["cases"].append(row)
                        write_report(a.output,report)
                        print(json.dumps({k:v for k,v in row.items() if k!="timing"}),flush=True)
                        print(json.dumps(dict(tile=tile,period=q,direction=direction,
                                              **{k:v for k,v in row["timing"].items() if k!="blocks"})),flush=True)
                del x,w,bias,dy,xf,wf,bf,dyf,yref,grads_ref
        report["status"] = "PASS" if all(r["status"]=="PASS" for r in report["cases"]) else "FAIL"
    except Exception as exc:
        report["status"] = "ERROR"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["gemm_tuning_final"] = tuning_state()
        report["effective_tunable_flags"] = dict(enabled=tunable.is_enabled(),
            tuning_enabled=tunable.tuning_is_enabled(),record_untuned_enabled=tunable.record_untuned_is_enabled())
        report["source_sha256_after"] = {str(p.relative_to(ROOT)):file_sha(p) for p in files if p.is_file()}
        report["source_unchanged"] = report["source_sha256_after"]==report["source_sha256"]
        write_report(a.output,report)
    assert_readonly_state(report["gemm_tuning_final"])
    if a.tunable_csv is None:
        assert report["effective_tunable_flags"]==dict(enabled=False,tuning_enabled=False,record_untuned_enabled=False)
    print(json.dumps(dict(status=report["status"],cases=len(report["cases"]),
                          passed=sum(r["status"]=="PASS" for r in report["cases"]),
                          failed=sum(r["status"]=="FAIL" for r in report["cases"]),
                          output=str(a.output)),indent=2))
    return 0 if report["status"]=="PASS" else 1


if __name__=="__main__":
    raise SystemExit(main())
