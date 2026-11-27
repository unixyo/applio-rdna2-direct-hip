#!/usr/bin/env python3
"""Offline tuning of actual HIP Winograd F(4,5) batched GEMMs.

Tune and fresh-process replay are serial child processes. Replay measures full
allocating C++ convolutions: existing BGEMM + immutable fixed CSV, default
Winograd, and tuned Winograd. Only replay-validated whole-call wins are exported
under results; this script never changes the production CSV or dispatch.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
from applio_gemm_tuning import csv_manifest
from bench_v7_tunable import parse_tuning_log, screening_metadata

PERIODS = (2,3,5,7,11,17,23,37)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def write_csv(path, validators, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerows([["Validator", *v] for v in validators])
        writer.writerows(sorted(rows))


def row_map(rows):
    result = {}
    for row in rows:
        key = tuple(row[:2])
        if len(row) != 4 or key in result:
            raise ValueError(f"Malformed/duplicate solution: {row}")
        result[key] = list(row)
    return result


def ids(rows):
    return {key: value[2] for key, value in rows.items()}


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tile", type=int, choices=(4,), default=4)
    p.add_argument("--periods", default="2,3,5,7,11,17,23,37")
    p.add_argument("--directions", default="fwd,dx,dw")
    p.add_argument("--baseline-csv", type=Path, default=SRC/"tuning/gfx1030_torch211_rocblas56.csv")
    p.add_argument("--output-dir", type=Path, default=ROOT/"results/v7_winograd_tuning")
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--iters", type=int, default=12)
    p.add_argument("--rounds", type=int, default=3,
                   help="Symmetric three-arm timing rounds; 3 rotates every arm through every position.")
    p.add_argument("--repeat-checks", type=int, default=16)
    p.add_argument("--tuning-ms", type=int, default=100)
    p.add_argument("--tuning-iters", type=int, default=20)
    p.add_argument("--numeric-atol", type=float, default=1e-3)
    p.add_argument("--numeric-rtol", type=float, default=1e-3)
    p.add_argument("--min-relative-saving", type=float, default=.02)
    p.add_argument("--min-saved-ms", type=float, default=.005)
    p.add_argument("--seed", type=int, default=270711)
    p.add_argument("--replay-only", action="store_true")
    p.add_argument("--phase", choices=("tune","replay"), help=argparse.SUPPRESS)
    a = p.parse_args()
    a.periods = list(map(int, a.periods.split(",")))
    a.directions = a.directions.split(",")
    if (not a.periods or len(set(a.periods)) != len(a.periods) or not set(a.periods) <= set(PERIODS) or
            not a.directions or len(set(a.directions)) != len(a.directions) or
            not set(a.directions) <= {"fwd","dx","dw"}):
        p.error("Expected unique actual periods and fwd/dx/dw directions")
    if min(a.warmup,a.iters,a.rounds,a.tuning_ms,a.tuning_iters) < 1 or a.repeat_checks < 16:
        p.error("Positive timing parameters and at least 16 repeats are required")
    if not (0 <= a.numeric_atol <= .001 and 0 <= a.numeric_rtol <= .001 and
            0 <= a.min_relative_saving < 1 and a.min_saved_ms >= 0):
        p.error("Invalid screening/selection thresholds")
    a.out = a.output_dir.resolve()
    a.baseline_csv = a.baseline_csv.resolve(strict=True)
    return a


def cases(a):
    result = []
    for q in a.periods:
        h = (12800+81*q-1)//(81*q)
        nt = 8*((h+a.tile-1)//a.tile)*q
        for direction in a.directions:
            if direction == "dw":
                op, signature = "TN", f"tn_1024_1024_{nt}_B_{a.tile+4}_ld_{nt}_{nt}_1024"
            elif direction == "dx":
                # New wrapper retains the coalesced [alpha,CO,CI] weight
                # transform and uses bmm(U.transpose(1,2), V) for dX.
                op, signature = "NT", f"nt_{nt}_1024_1024_B_{a.tile+4}_ld_{nt}_1024_{nt}"
            else:
                op, signature = "NN", f"nn_{nt}_1024_1024_B_{a.tile+4}_ld_{nt}_1024_{nt}"
            result.append(dict(tile=a.tile,alpha=a.tile+4,period=q,B=8,CI=1024,CO=1024,H=h,Q=q,
                               transformed_N=nt,direction=direction,
                               gemm_key=[f"GemmStridedBatchedTunableOp_Half_{op}",signature]))
    return result


def configure(a):
    for key in list(os.environ):
        if key.startswith("PYTORCH_TUNABLEOP_"):
            os.environ.pop(key)
    os.environ.pop("APPLIO_HIP_TUNABLE_CSV", None)
    os.environ.update({
        "PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED":"0",
        "PYTORCH_TUNABLEOP_ROCBLAS_ENABLED":"1",
        "PYTORCH_TUNABLEOP_ROTATING_BUFFER_SIZE":"0",
        "PYTORCH_TUNABLEOP_VERBOSE":"3" if a.phase == "tune" else "0",
        "APPLIO_DIRECT_HIP":"0", "APPLIO_HIP_WINOGRAD":"0",
        "APPLIO_HIP_IMPLICIT":"0", "APPLIO_HIP_DW_MULTIR":"0",
        "APPLIO_HIP_WN_FUSED":"0", "APPLIO_HIP_CAST_FUSED":"0",
        "APPLIO_HIP_CPP_AUTOGRAD":"0",
        "MIOPEN_FIND_MODE":"FAST",
        "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1":"0",
        "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53":"0",
        "HSA_DISABLE_COREDUMP_ON_EXCEPTION":"1",
    })


def worker(a):
    configure(a)
    import torch
    import torch.nn.functional as F
    import torch.cuda.tunable as tunable
    import applio_hip_cpp as C

    torch.set_num_threads(1)
    fixed = csv_manifest(a.baseline_csv)
    fixed_rows = row_map(fixed["source_solutions"])
    expected_keys = {tuple(c["gemm_key"]) for c in cases(a)}
    if expected_keys & fixed_rows.keys():
        raise RuntimeError("Fixed baseline already covers a Winograd key; OFF is no longer an equivalent default control")
    private = a.out/f"{a.phase}_automatic_{os.getpid()}_{time.time_ns()}.csv"
    tunable.set_filename(str(private), insert_device_ordinal=False)
    tunable.enable(False)
    tunable.tuning_enable(False)
    tunable.record_untuned_enable(False)
    tunable.set_rotating_buffer_size(0)
    tunable.set_max_tuning_duration(a.tuning_ms)
    tunable.set_max_tuning_iterations(a.tuning_iters)
    tunable.set_numerical_check_tolerances(True,a.numeric_atol,a.numeric_rtol)
    validators = [list(v) for v in tunable.get_validators()]

    def strict_load(path, manifest, expected):
        if len(validators) != len(manifest["source_validators"]) or dict(validators) != dict(manifest["source_validators"]):
            raise RuntimeError(f"Exact runtime/CSV validator mismatch: {path}")
        if not tunable.read_file(str(path)):
            raise RuntimeError(f"Strict TunableOp CSV validation failed: {path}")
        loaded = row_map(tunable.get_results())
        if ids(loaded) != ids(expected):
            raise RuntimeError("Loaded solution IDs/keys differ from the requested table")
        if sha(path) != manifest["source_sha256"]:
            raise RuntimeError(f"CSV changed during load: {path}")

    strict_load(a.baseline_csv,fixed,fixed_rows)
    candidate_path = a.out/"candidates.csv"
    candidate_manifest = None
    if a.phase == "replay":
        candidate_manifest = csv_manifest(candidate_path)
        candidate_rows = row_map(candidate_manifest["source_solutions"])
        if set(candidate_rows) != expected_keys or set(candidate_rows) & set(fixed_rows):
            raise RuntimeError("Candidate CSV keys do not exactly match requested Winograd shapes")
        strict_load(candidate_path,candidate_manifest,{**fixed_rows,**candidate_rows})

    files = [SRC/"v7_winograd.hip",SRC/"v7_winograd_cpp.h",
             SRC/"rdna2_applio_full.hip",SRC/"applio_hip_cpp.cpp",
             SRC/"librdna2_applio_full.so",Path(C.__file__),Path(__file__),
             ROOT/"bench/bench_v7_tunable.py"]
    source_hashes = {str(p.relative_to(ROOT)):sha(p) for p in files}
    if a.phase == "replay":
        prior = json.loads((a.out/"tune.json").read_text())
        if prior["source_sha256"] != source_hashes:
            raise RuntimeError("Source or binary changed between tuning and fresh replay")
    report = dict(
        phase=a.phase,status="RUNNING",torch=str(torch.__version__),hip=torch.version.hip,
        device=torch.cuda.get_device_name(),cases=[],validators=validators,
        source_sha256=source_hashes,baseline_manifest=fixed,
        candidate_manifest=candidate_manifest,candidate_screen=screening_metadata(a),
        candidate_screen_executed=a.phase=="tune",fixed_keys_disjoint_from_winograd=True,
        tuning_ms_limit=a.tuning_ms,tuning_iteration_limit=a.tuning_iters,
        source_csvs_read_only=True,automatic_output_csv=str(private),
        iterations_per_timing_block=a.iters,symmetric_timing_rounds=a.rounds,
        repeat_checks=a.repeat_checks,
        comparison="Full allocating C++ calls: BGEMM with fixed CSV, default Winograd, tuned Winograd",
        compute_contract="Half transformed operands/output, FP32 accumulation; full-batch dW reduction",
        official_mpd_gradient_gate_executed=False,production_dispatch_installed=False,
        effective_environment={k:v for k,v in os.environ.items()
                               if k.startswith(("PYTORCH_TUNABLEOP_","APPLIO_HIP_"))},
    )
    write_json(a.out/(a.phase+".json"),report)

    def tensors(value):
        return [value] if isinstance(value,torch.Tensor) else [t for t in value if t is not None]

    def compare(value, reference):
        actual, refs = tensors(value),tensors(reference)
        errors=[]
        finite=len(actual)==len(refs)
        half=all(t.dtype==torch.float16 for t in actual)
        for t,r in zip(actual,refs):
            ok=tuple(t.shape)==tuple(r.shape) and bool(torch.isfinite(t).all()) and bool(torch.isfinite(r).all())
            finite=finite and ok
            if ok:
                td,rd=t.double(),r.double()
                err=float((td-rd).square().mean().sqrt()/rd.square().mean().sqrt().clamp_min(1e-30))
                errors.append(err if math.isfinite(err) else None)
            else:
                errors.append(None)
        return dict(nrmse=errors,all_finite=finite,outputs_half=half,
                    pass_gate=finite and half and all(e is not None and e<=.002 for e in errors))

    def repeat(fn,enabled,first):
        tunable.enable(enabled)
        ref=tensors(first)
        for i in range(1,a.repeat_checks):
            got=tensors(fn())
            if len(got)!=len(ref) or not all(torch.equal(x,y) for x,y in zip(got,ref)):
                return dict(pass_gate=False,observations=i+1,requested=a.repeat_checks)
        return dict(pass_gate=True,observations=a.repeat_checks,requested=a.repeat_checks)

    def timed(fn,enabled):
        tunable.enable(enabled)
        assert tunable.is_enabled()==enabled and not tunable.tuning_is_enabled() and not tunable.record_untuned_is_enabled()
        torch.cuda.synchronize()
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        wall=time.perf_counter()
        start.record()
        for _ in range(a.iters):
            fn()
        end.record()
        end.synchronize()
        return dict(event_ms=start.elapsed_time(end)/a.iters,
                    host_wall_ms=(time.perf_counter()-wall)*1000/a.iters)

    def time_three(native,wino):
        arms={"bgemm_fixed":(native,True),"winograd_default":(wino,False),"winograd_tuned":(wino,True)}
        labels=list(arms)
        for fn,enabled in arms.values():
            tunable.enable(enabled)
            for _ in range(a.warmup):
                fn()
        blocks=[]
        for round_id in range(a.rounds):
            forward=labels[round_id%3:]+labels[:round_id%3]
            for position,label in enumerate(forward+forward[::-1]):
                fn,enabled=arms[label]
                blocks.append(dict(round=round_id,position=position,arm=label,**timed(fn,enabled)))
        result={"blocks":blocks}
        for label in labels:
            result[label]={k:statistics.median(b[k] for b in blocks if b["arm"]==label)
                           for k in ("event_ms","host_wall_ms")}
        off,on=result["winograd_default"]["event_ms"],result["winograd_tuned"]["event_ms"]
        result.update(saved_ms=off-on,relative_time_saved=(off-on)/off,tuning_speedup=off/on,
                      tuned_vs_bgemm_speedup=result["bgemm_fixed"]["event_ms"]/on)
        return result

    first_seen={}
    try:
        with torch.no_grad():
            current_period=None
            for spec in cases(a):
                q,h=spec["period"],spec["H"]
                if current_period!=q:
                    torch.manual_seed(a.seed+q)
                    x=torch.randn((8,1024,h,q),device="cuda",dtype=torch.float16)
                    w=torch.randn((1024,1024,5,1),device="cuda",dtype=torch.float16)
                    bias=torch.randn(1024,device="cuda",dtype=torch.float16)
                    dy=torch.randn_like(x)
                    current_period=q
                    if a.phase=="replay":
                        tunable.enable(False)
                        xf,wf=x.float(),w.float()
                        yref=F.conv2d(xf,wf,bias.float(),stride=(1,1),padding=(2,0)) if "fwd" in a.directions else None
                        mask=["dx" in a.directions,"dw" in a.directions,False]
                        gref=torch.ops.aten.convolution_backward.default(
                            dy.float(),xf,wf,[1024],[1,1],[2,0],[1,1],False,[0,0],1,mask) if any(mask) else None
                direction=spec["direction"]
                nx,nw=direction=="dx",direction=="dw"
                if direction=="fwd":
                    wino=lambda:C.v7_c2d_fwd_winograd(x,w,bias,1,2,a.tile)
                    native=lambda:C.c2d_fwd(x,w,bias,1,2,1)
                    reference=yref if a.phase=="replay" else None
                else:
                    wino=lambda:C.v7_c2d_bwd_winograd(x,w,dy,1,2,nx,nw,False,a.tile)
                    native=lambda:C.c2d_bwd(x,w,dy,1,2,int(nx),int(nw),False,1)
                    reference=(gref[0] if nx else gref[1]) if a.phase=="replay" else None
                key=tuple(spec["gemm_key"])
                row=dict(spec)
                if a.phase=="tune":
                    tunable.enable(False)
                    for _ in range(a.warmup):
                        wino()
                    torch.cuda.synchronize()
                    before=row_map(tunable.get_results())
                    tunable.enable(True)
                    tunable.tuning_enable(True)
                    start=time.perf_counter()
                    try:
                        wino()
                        torch.cuda.synchronize()
                    finally:
                        tunable.tuning_enable(False)
                    row["tuning_wall_s"]=time.perf_counter()-start
                    after=row_map(tunable.get_results())
                    if any(after.get(k,[None,None,None])[2]!=v[2] for k,v in fixed_rows.items()):
                        raise RuntimeError("Offline tuning changed a fixed baseline solution")
                    added={k:v for k,v in after.items() if k not in before}
                    if set(added)-{key} or key not in after:
                        raise RuntimeError(f"Unexpected actual Winograd BMM key; expected {key}, added {list(added)}")
                    first_seen.setdefault(key,len(report["cases"]))
                    row.update(solutions_added=list(added.values()),selected_solution=after[key],
                               first_seen_case_index=first_seen[key],reused_signature=not bool(added))
                    new_rows={k:v for k,v in after.items() if k not in fixed_rows}
                    if not set(new_rows)<=expected_keys:
                        raise RuntimeError("Offline tuning captured an unrelated GEMM")
                    report["selected_results"]=list(new_rows.values())
                    write_csv(candidate_path,validators,new_rows.values())
                else:
                    row["selected_solution"]=candidate_rows[key]
                    tunable.enable(True)
                    base=native()
                    row["bgemm_vs_fp32"]=compare(base,reference)
                    row["bgemm_repeatability"]=repeat(native,True,base)
                    tunable.enable(False)
                    off=wino()
                    row["default_vs_fp32"]=compare(off,reference)
                    row["default_repeatability"]=repeat(wino,False,off)
                    tunable.enable(True)
                    on=wino()
                    row["tuned_vs_fp32"]=compare(on,reference)
                    row["tuned_repeatability"]=repeat(wino,True,on)
                    row["tuned_vs_default"]=compare(on,off)
                    row["validation_pass"]=all(row[k]["pass_gate"] for k in (
                        "bgemm_vs_fp32","bgemm_repeatability","default_vs_fp32",
                        "default_repeatability","tuned_vs_fp32","tuned_repeatability"))
                    row["timing"]=time_three(native,wino) if row["validation_pass"] else None
                    del base,off,on
                report["cases"].append(row)
                write_json(a.out/(a.phase+".json"),report)
                print(json.dumps(dict(phase=a.phase,period=q,direction=direction,
                    solution=row["selected_solution"][2],
                    validation_pass=row.get("validation_pass"),
                    saved_ms=row.get("timing",{}).get("saved_ms") if row.get("timing") else None,
                    tuned_vs_bgemm_speedup=row.get("timing",{}).get("tuned_vs_bgemm_speedup") if row.get("timing") else None)),flush=True)
        if a.phase=="tune" and set(row_map(report["selected_results"]))!=expected_keys:
            raise RuntimeError("Tuning did not cover every requested Winograd BMM key")
        report["status"]="COMPLETED"
        if a.phase=="replay":
            report["all_validation_pass"]=all(c["validation_pass"] for c in report["cases"])
    except Exception as exc:
        report["status"]="ERROR"
        report["error"]=f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["effective_flags_at_end"]=dict(enabled=tunable.is_enabled(),
            tuning_enabled=tunable.tuning_is_enabled(),record_untuned_enabled=tunable.record_untuned_is_enabled())
        report["baseline_sha256_after"]=sha(a.baseline_csv)
        report["baseline_unchanged"]=report["baseline_sha256_after"]==fixed["source_sha256"]
        report["source_sha256_after"]={str(p.relative_to(ROOT)):sha(p) for p in files}
        report["source_unchanged"]=report["source_sha256_after"]==source_hashes
        if candidate_manifest:
            report["candidate_sha256_after"]=sha(candidate_path)
            report["candidate_unchanged"]=report["candidate_sha256_after"]==candidate_manifest["source_sha256"]
        write_json(a.out/(a.phase+".json"),report)
        tunable.enable(False)
        tunable.tuning_enable(False)
        tunable.record_untuned_enable(False)
    if not report["baseline_unchanged"] or not report["source_unchanged"] or not report.get("candidate_unchanged",True):
        raise RuntimeError("An immutable input/source changed during the worker")
    return 0


def export_winners(a):
    fixed=csv_manifest(a.baseline_csv)
    candidate=csv_manifest(a.out/"candidates.csv")
    replay=json.loads((a.out/"replay.json").read_text())
    if replay["status"]!="COMPLETED" or not replay["baseline_unchanged"] or not replay["candidate_unchanged"]:
        raise RuntimeError("Cannot select winners from an incomplete/mutating replay")
    grouped={}
    for case in replay["cases"]:
        grouped.setdefault(tuple(case["gemm_key"]),[]).append(case)
    accepted,rejected=[],[]
    for row in candidate["source_solutions"]:
        measurements=grouped[tuple(row[:2])]
        reasons=[]
        if row[2]=="Default":
            reasons.append("default_solution")
        if not all(c["validation_pass"] for c in measurements):
            reasons.append("full_conv_accuracy_or_16_repeat_failure")
        timings=[c["timing"] for c in measurements if c.get("timing")]
        if not timings or not any(t["saved_ms"]>0 and (
                t["relative_time_saved"]>=a.min_relative_saving or t["saved_ms"]>=a.min_saved_ms) for t in timings):
            reasons.append("no_whole_call_win_at_threshold")
        if any(t["saved_ms"]<0 for t in timings):
            reasons.append("a_matching_full_conv_case_regresses")
        record=dict(solution_row=row,case_indices=[replay["cases"].index(c) for c in measurements],
                    rejection_reasons=reasons)
        (rejected if reasons else accepted).append(record)
    winners=a.out/"winners.csv"
    combined=a.out/"combined_winners.csv"
    write_csv(winners,candidate["source_validators"],[r["solution_row"] for r in accepted])
    write_csv(combined,candidate["source_validators"],
              fixed["source_solutions"]+[r["solution_row"] for r in accepted])
    result=dict(
        schema="applio_v7_offline_winograd_bmm_winners",
        baseline_csv=str(a.baseline_csv),baseline_sha256=fixed["source_sha256"],
        candidate_csv_sha256=candidate["source_sha256"],replay_json_sha256=sha(a.out/"replay.json"),
        validators=candidate["source_validators"],
        accepted=accepted,rejected=rejected,accepted_rows=len(accepted),rejected_rows=len(rejected),
        measured_cases=len(replay["cases"]),all_validation_pass=replay["all_validation_pass"],
        policy=dict(min_relative_time_saved=a.min_relative_saving,min_saved_ms=a.min_saved_ms,
                    combination="OR",all_matching_cases_nonregressing=True,minimum_bitwise_repeats=16,
                    fp32_convolution_nrmse=.002,official_mpd_gate_executed=False),
        winners_csv=str(winners),winners_csv_sha256=sha(winners),
        combined_csv=str(combined),combined_csv_sha256=sha(combined),
        no_production_csv_edited=True,
        scope="Full-Conv microbench validation, not an epoch-time or aggregate MPD-gradient result",
    )
    write_json(a.out/"selection.json",result)
    return result


def main():
    a=parse()
    if a.phase:
        return worker(a)
    a.out.mkdir(parents=True,exist_ok=True)
    candidates=a.out/"candidates.csv"
    if not a.replay_only and candidates.exists():
        raise RuntimeError("Use a fresh output directory or --replay-only")
    fixed_hash=sha(a.baseline_csv)
    summary=dict(baseline_csv=str(a.baseline_csv),baseline_sha256=fixed_hash,
                 cases_requested=cases(a),phases={},candidate_screen=screening_metadata(a))
    phases=("replay",) if a.replay_only else ("tune","replay")
    argv=[v for v in sys.argv[1:] if v!="--replay-only"]
    for phase in phases:
        before=sha(candidates) if phase=="replay" else None
        log=a.out/(phase+".log")
        with log.open("w") as f:
            rc=subprocess.call([sys.executable,"-B",str(Path(__file__).resolve()),*argv,"--phase",phase],
                               cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        summary["phases"][phase]=dict(rc=rc,log=str(log))
        summary["baseline_unchanged"]=sha(a.baseline_csv)==fixed_hash
        if phase=="tune":
            parsed=parse_tuning_log(log,a)
            write_json(a.out/"tuning_log_summary.json",parsed)
            summary["tuning_log_summary_file"]=str(a.out/"tuning_log_summary.json")
        else:
            summary["candidates_unchanged_after_replay"]=sha(candidates)==before
        write_json(a.out/"summary.json",summary)
        if rc or not summary["baseline_unchanged"] or not summary.get("candidates_unchanged_after_replay",True):
            print(json.dumps(summary["phases"][phase]),flush=True)
            print(log.read_text(errors="replace")[-4000:],flush=True)
            return rc or 1
    selection=export_winners(a)
    summary.update(selection_file=str(a.out/"selection.json"),
                   accepted_rows=selection["accepted_rows"],rejected_rows=selection["rejected_rows"],
                   all_validation_pass=selection["all_validation_pass"])
    write_json(a.out/"summary.json",summary)
    print(json.dumps(dict(summary=str(a.out/"summary.json"),
                          accepted_rows=selection["accepted_rows"],rejected_rows=selection["rejected_rows"],
                          all_validation_pass=selection["all_validation_pass"],
                          combined_csv=selection["combined_csv"]),indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
