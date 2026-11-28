#!/usr/bin/env python3
"""One bounded offline pass over the currently selected v9 coset B=6 BMM keys.

The standard-library coordinator launches tune and fresh replay workers serially.
The immutable v8 CSV is copied byte-for-byte and only accepted B=6 rows are
appended to a new CSV under the results directory. No production file is edited.
Run only after the root GPU queue is idle. This script never launches training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import selectors
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if Path(__file__).resolve().parent != ROOT / "bench" or not (SRC / "v9_policy.h").is_file():
    raise SystemExit("Install this pending file as <isolated repo>/bench/tune_v9_coset_gemms.py first.")
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT / "bench"))
from applio_gemm_tuning import csv_manifest
from v9_harness_common import frozen_artifacts, gpu_idle_gate, isolated_environment

CHANNELS = (256, 128, 64, 32)
KERNELS = (3, 7, 11)
DILATIONS = (1, 3, 5)
MASK_ENVS = {
    "train_fwd": "APPLIO_HIP_V9_COSET_TRAIN_FWD_MASK",
    "train_dx": "APPLIO_HIP_V9_COSET_TRAIN_DX_MASK",
    "infer_fwd": "APPLIO_HIP_V9_COSET_INFER_FWD_MASK",
}
FINDING = re.compile(r"finding fastest for (.+?)\((.*?)\) out of (\d+) candidates")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def write_csv(path, validators, rows):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerows([["Validator", *row] for row in validators])
    writer.writerows(sorted(rows, key=lambda row: tuple(row[:2])))
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(buffer.getvalue())
    temp.replace(path)


def row_map(rows):
    result = {}
    for row in rows:
        if len(row) != 4 or tuple(row[:2]) in result:
            raise RuntimeError("Malformed or duplicate TunableOp row")
        result[tuple(row[:2])] = list(row)
    return result


def solution_ids(rows):
    return {key: row[2] for key, row in rows.items()}


def policy_defaults():
    source = (SRC / "v9_policy.h").read_text()
    masks = {}
    for name, env in MASK_ENVS.items():
        match = re.search(r'mask\("' + re.escape(env) + r'",\s*(\d+)\)', source)
        if match is None:
            raise RuntimeError("Cannot read the measured policy default for " + env)
        masks[name] = int(match.group(1))
    return masks


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-csv", type=Path,
                        default=SRC / "tuning/gfx1030_torch211_rocblas56_v8.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/v9/coset_gemm_tuning")
    parser.add_argument("--sets", default="train,infer")
    parser.add_argument("--train-fwd-mask", type=lambda value: int(value, 0))
    parser.add_argument("--train-dx-mask", type=lambda value: int(value, 0))
    parser.add_argument("--infer-fwd-mask", type=lambda value: int(value, 0))
    parser.add_argument("--tuning-ms", type=int, default=20,
                        help="Per-candidate TunableOp duration cap, not a whole-key wall-time cap.")
    parser.add_argument("--tuning-iters", type=int, default=6)
    parser.add_argument("--max-keys", type=int, default=28)
    parser.add_argument("--max-registered-candidates", type=int, default=900,
                        help="Fail closed if a verbose registry header exceeds this bound.")
    parser.add_argument("--phase-timeout", type=float, default=180.0,
                        help="Hard wall-time limit for each of tune and replay, in seconds.")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeat-checks", type=int, default=16)
    parser.add_argument("--cache", choices=("both", "cold", "warm"), default="both")
    parser.add_argument("--min-relative-saving", type=float, default=.015)
    parser.add_argument("--min-saved-ms", type=float, default=.002)
    parser.add_argument("--seed", type=int, default=280928)
    parser.add_argument("--plan-only", action="store_true", help="CPU only; print keys and budget, create no files.")
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--phase", choices=("tune", "replay"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.sets = args.sets.split(",")
    if not args.sets or len(set(args.sets)) != len(args.sets) or not set(args.sets) <= {"train", "infer"}:
        parser.error("--sets must be train, infer, or train,infer")
    if not (1 <= args.tuning_ms <= 100 and 1 <= args.tuning_iters <= 20 and
            1 <= args.max_keys <= 28 and 1 <= args.max_registered_candidates <= 1024 and
            10 <= args.phase_timeout <= 600 and 1 <= args.warmup <= 20 and
            1 <= args.iters <= 50 and 1 <= args.rounds <= 6 and 16 <= args.repeat_checks <= 32):
        parser.error("A bounded tuning/timing parameter is out of range")
    if not (0 <= args.min_relative_saving < 1 and args.min_saved_ms >= 0):
        parser.error("Invalid selection thresholds")
    args.out = args.output_dir.resolve()
    if not args.out.is_relative_to(ROOT / "results") or args.out == ROOT / "results":
        parser.error("Output directory must be a dedicated directory below <repo>/results")
    args.baseline_csv = args.baseline_csv.resolve(strict=True)
    required = (SRC / "tuning/gfx1030_torch211_rocblas56_v8.csv").resolve(strict=True)
    if args.baseline_csv != required:
        parser.error("The baseline must be this repository's immutable v8 CSV")
    defaults = policy_defaults()
    args.masks = {}
    for name, env in MASK_ENVS.items():
        explicit = getattr(args, name + "_mask")
        value = explicit if explicit is not None else int(os.environ.get(env, str(defaults[name])), 0)
        if value < 0 or value & ~defaults[name]:
            parser.error("Only subsets of the currently measured policy masks may be tuned: " + env)
        args.masks[name] = value
    return args


def build_plan(args):
    cases = []
    for scope in args.sets:
        B = 8 if scope == "train" else 1
        lengths = {256: 320, 128: 3200, 64: 6400, 32: 12800} if scope == "train" else {
            256: 4000, 128: 40000, 64: 80000, 32: 160000}
        for ci, C in enumerate(CHANNELS):
            for ki, K in enumerate(KERNELS):
                for di, D in enumerate(DILATIONS):
                    bit = ci * 9 + ki * 3 + di
                    for direction in (("fwd", "dx") if scope == "train" else ("fwd",)):
                        if not (args.masks[scope + "_" + direction] & (1 << bit)):
                            continue
                        T = lengths[C]
                        Nt = B * ((T + 4 * D - 1) // (4 * D)) * D
                        reduction = ((K + 2) // 3) * C
                        op = "NN" if direction == "fwd" else "NT"
                        ldb = reduction if direction == "fwd" else C
                        signature = f"{op.lower()}_{Nt}_{C}_{reduction}_B_6_ld_{Nt}_{ldb}_{Nt}"
                        cases.append(dict(
                            id=f"{scope}_c{C}_k{K}_d{D}_{direction}", scope=scope,
                            B=B, C=C, T=T, K=K, D=D, P=D * (K - 1) // 2,
                            direction=direction, mask_bit=bit, transformed_N=Nt, reduction=reduction,
                            gemm_key=[f"GemmStridedBatchedTunableOp_Half_{op}", signature],
                            gemm_flops=12 * C * reduction * Nt))
    # Large inference calls first; each exact key is tuned once, all aliases replay.
    cases.sort(key=lambda spec: (spec["scope"] != "infer", -spec["gemm_flops"],
                                  spec["direction"], spec["K"], spec["D"], spec["C"]))
    grouped = {}
    for spec in cases:
        grouped.setdefault(tuple(spec["gemm_key"]), []).append(spec)
    if not grouped or len(grouped) > args.max_keys:
        raise RuntimeError(f"Requested {len(grouped)} unique keys, limit {args.max_keys}")
    keys = [dict(gemm_key=list(key), representative=aliases[0],
                 alias_ids=[spec["id"] for spec in aliases]) for key, aliases in grouped.items()]
    baseline = csv_manifest(args.baseline_csv)
    fixed = row_map(baseline["source_solutions"])
    if len(fixed) != 64 or set(grouped) & set(fixed):
        raise RuntimeError("Expected the disjoint immutable 64-row v8 table")
    if any("_B_6_" in key[1] for key in fixed):
        raise RuntimeError("The baseline unexpectedly already contains coset B=6 keys")
    return dict(
        schema="applio_v9_coset_bmm_offline_plan", masks=args.masks, cases=cases, keys=keys,
        unique_key_count=len(keys), replay_alias_count=len(cases), baseline_manifest=baseline,
        cache_modes=["cold", "warm"] if args.cache == "both" else [args.cache],
        policy_sha256=sha(SRC / "v9_policy.h"),
        input_contract="Half U/V/M, FP32 GEMM accumulation; unchanged coset transforms.",
        budget=dict(single_pass=True, max_unique_keys=args.max_keys,
                    max_registered_candidates_per_key=args.max_registered_candidates,
                    tuning_ms_per_candidate=args.tuning_ms, tuning_iterations_per_candidate=args.tuning_iters,
                    hard_wall_seconds_per_phase=args.phase_timeout,
                    max_concurrent_gpu_workers=1),
        inference_scope="B1 exact stage lengths 4000/40000/80000/160000 only, as selected by v9_policy.h.",
        current_default_is_control=True,
        numeric_screen=dict(atol=.001, rtol=.001, final_conv_nrmse=.002,
                            repeats=args.repeat_checks, bit_compare="Half storage viewed as int16"))


def configure(args):
    for key in list(os.environ):
        if key.startswith("PYTORCH_TUNABLEOP_"):
            os.environ.pop(key)
    os.environ.pop("APPLIO_HIP_TUNABLE_CSV", None)
    os.environ.update({
        "PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED": "0",
        "PYTORCH_TUNABLEOP_ROCBLAS_ENABLED": "1",
        "PYTORCH_TUNABLEOP_ROTATING_BUFFER_SIZE": "0",
        "PYTORCH_TUNABLEOP_VERBOSE": "3" if args.phase == "tune" else "0",
        "APPLIO_DIRECT_HIP": "0", "APPLIO_HIP_V7": "0", "APPLIO_HIP_V8": "0",
        "APPLIO_HIP_V9": "0", "APPLIO_HIP_WINOGRAD_UREUSE": "1",
    })
    isolated_environment(os.environ, args.out / (args.phase + "_runtime"))


def worker(args, plan):
    configure(args)
    manifest = json.loads((args.out / "manifest.json").read_text())
    if manifest["plan"] != plan or manifest["artifacts"] != frozen_artifacts():
        raise RuntimeError("Worker plan/source identity differs from the coordinator")
    import torch
    import torch.nn.functional as F
    import torch.cuda.tunable as tunable
    import applio_hip_cpp as C

    torch.set_num_threads(1)
    fixed_manifest = plan["baseline_manifest"]
    fixed_rows = row_map(fixed_manifest["source_solutions"])
    expected_keys = {tuple(item["gemm_key"]) for item in plan["keys"]}
    private = args.out / (args.phase + "_runtime") / "automatic.csv"
    tunable.set_filename(str(private), insert_device_ordinal=False)
    tunable.enable(False)
    tunable.tuning_enable(False)
    tunable.record_untuned_enable(False)
    tunable.set_rotating_buffer_size(0)
    tunable.set_max_tuning_duration(args.tuning_ms)
    tunable.set_max_tuning_iterations(args.tuning_iters)
    tunable.set_numerical_check_tolerances(True, .001, .001)
    validators = [list(row) for row in tunable.get_validators()]
    if len(validators) != len(fixed_manifest["source_validators"]) or dict(validators) != dict(fixed_manifest["source_validators"]):
        raise RuntimeError("Exact runtime/v8 validator mismatch")

    def strict_load(path, expected):
        if not tunable.read_file(str(path)):
            raise RuntimeError("TunableOp rejected " + str(path))
        if solution_ids(row_map(tunable.get_results())) != solution_ids(expected):
            raise RuntimeError("Loaded TunableOp keys/IDs differ from the requested table")

    strict_load(args.baseline_csv, fixed_rows)
    candidates_path = args.out / "candidates.csv"
    candidate_manifest = None
    candidates = {}
    if args.phase == "replay":
        tune_report = json.loads((args.out / "tune.json").read_text())
        if tune_report["status"] != "COMPLETED" or not tune_report["source_unchanged"] or not tune_report["baseline_unchanged"]:
            raise RuntimeError("Replay requires a completed immutable tuning pass")
        candidate_manifest = csv_manifest(candidates_path)
        if (len(candidate_manifest["source_validators"]) != len(fixed_manifest["source_validators"]) or
                dict(candidate_manifest["source_validators"]) != dict(fixed_manifest["source_validators"])):
            raise RuntimeError("Candidate validators differ from baseline")
        candidates = row_map(candidate_manifest["source_solutions"])
        if set(candidates) != expected_keys:
            raise RuntimeError("Candidate keys do not exactly cover the requested B=6 keys")
        strict_load(candidates_path, {**fixed_rows, **candidates})

    report = dict(schema="applio_v9_coset_bmm_offline_worker", phase=args.phase, status="RUNNING",
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  hip=torch.version.hip, plan=plan, artifacts=manifest["artifacts"],
                  validators=validators, source_csvs_read_only=True, cases=[],
                  production_dispatch_enabled=False,
                  control="The same raw coset call with default rocBLAS (TunableOp OFF)",
                  candidate="Same call with immutable v8 rows plus the candidate B=6 table",
                  compute_contract="Half transformed operands/output, FP32 rocBLAS accumulation",
                  runtime_tuning_allowed_only_in_tune_phase=True)
    path = args.out / (args.phase + ".json")
    write_json(path, report)

    def make_call(spec, make_reference):
        B, channels, T, K, D, P = (spec[k] for k in ("B", "C", "T", "K", "D", "P"))
        torch.manual_seed(args.seed + channels * 13 + K * 101 + D * 3 + (10000 if B == 1 else 0))
        source = torch.randn(B, channels, T, device="cuda", dtype=torch.float16)
        if spec["direction"] == "dx":
            source = (source * .1).half()
        weight = (torch.randn(channels, channels, K, device="cuda", dtype=torch.float32)
                  / math.sqrt(channels * K)).half()
        bias = (torch.randn(channels, device="cuda", dtype=torch.float32) * .1).half()
        if spec["direction"] == "fwd":
            raw = lambda: C.v9_c1d_fwd_coset(source, weight, bias, 1, D, P)
            reference = F.conv1d(source.float(), weight.float(), bias.float(), padding=P, dilation=D) if make_reference else None
        else:
            raw = lambda: C.v9_c1d_dx_coset(source, weight, D)
            reference = torch.nn.grad.conv1d_input(
                (B, channels, T), weight.float(), source.float(), padding=P, dilation=D
            ) if make_reference else None

        def call(cache_mode):
            if cache_mode == "cold":
                torch.autograd.graph.increment_version(weight)
            return raw()
        return call, reference

    def compare(value, reference):
        finite = bool(torch.isfinite(value).all()) and bool(torch.isfinite(reference).all())
        dtype_shape_ok = value.dtype == torch.float16 and value.shape == reference.shape
        error = None
        if finite and dtype_shape_ok:
            vf, rf = value.double(), reference.double()
            number = float((vf - rf).square().mean().sqrt() / rf.square().mean().sqrt().clamp_min(1e-30))
            error = number if math.isfinite(number) else None
        return dict(nrmse=error, finite=finite, dtype_shape_ok=dtype_shape_ok,
                    pass_gate=error is not None and error <= .002 and dtype_shape_ok)

    def repeat(call, cache_mode, enabled, first):
        tunable.enable(enabled)
        bits = first.view(torch.int16).clone()
        for index in range(1, args.repeat_checks):
            if not torch.equal(bits, call(cache_mode).view(torch.int16)):
                return dict(pass_gate=False, observations=index + 1, requested=args.repeat_checks)
        return dict(pass_gate=True, observations=args.repeat_checks, requested=args.repeat_checks)

    def block(call, cache_mode, enabled):
        tunable.enable(enabled)
        if tunable.tuning_is_enabled() or tunable.record_untuned_is_enabled():
            raise RuntimeError("Runtime tuning/recording appeared during replay")
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start = time.perf_counter()
        e0.record()
        for _ in range(args.iters):
            call(cache_mode)
        e1.record()
        e1.synchronize()
        return dict(event_ms=e0.elapsed_time(e1) / args.iters,
                    host_wall_ms=(time.perf_counter() - start) * 1000 / args.iters)

    def abba(call, cache_mode):
        for enabled in (False, True):
            tunable.enable(enabled)
            for _ in range(args.warmup):
                call(cache_mode)
        records = []
        for round_id in range(args.rounds):
            for position, enabled in enumerate((False, True, True, False)):
                records.append(dict(round=round_id, position=position, arm="B" if enabled else "A",
                                    **block(call, cache_mode, enabled)))
        a = {k: statistics.median(row[k] for row in records if row["arm"] == "A")
             for k in ("event_ms", "host_wall_ms")}
        b = {k: statistics.median(row[k] for row in records if row["arm"] == "B")
             for k in ("event_ms", "host_wall_ms")}
        saved = a["event_ms"] - b["event_ms"]
        return dict(default=a, tuned=b, saved_ms=saved, speedup=a["event_ms"] / b["event_ms"],
                    relative_time_saved=saved / a["event_ms"], blocks=records)

    try:
        with torch.no_grad():
            if args.phase == "tune":
                for item in plan["keys"]:
                    spec, key = item["representative"], tuple(item["gemm_key"])
                    tunable.enable(False)
                    call, _ = make_call(spec, False)
                    for _ in range(2):
                        call("cold")
                    torch.cuda.synchronize()
                    before = row_map(tunable.get_results())
                    if key in before:
                        raise RuntimeError("A requested key was already tuned; refusing a second pass")
                    tunable.enable(True)
                    tunable.tuning_enable(True)
                    start = time.perf_counter()
                    try:
                        call("cold")
                        torch.cuda.synchronize()
                    finally:
                        tunable.tuning_enable(False)
                    elapsed = time.perf_counter() - start
                    after = row_map(tunable.get_results())
                    if any(after.get(k, [None, None, None])[2] != row[2] for k, row in fixed_rows.items()):
                        raise RuntimeError("An immutable v8 solution changed")
                    added = {k: row for k, row in after.items() if k not in before}
                    if set(added) != {key} or not (set(after) - set(fixed_rows)) <= expected_keys:
                        raise RuntimeError(f"Unexpected actual BMM key, expected {key}, got {list(added)}")
                    candidates = {k: row for k, row in after.items() if k not in fixed_rows}
                    row = dict(spec=spec, gemm_key=list(key), alias_ids=item["alias_ids"],
                               selected_solution=after[key], tuning_wall_s=elapsed)
                    report["cases"].append(row)
                    report["selected_results"] = list(candidates.values())
                    write_csv(candidates_path, validators, candidates.values())
                    write_json(path, report)
                    print(json.dumps(dict(phase="tune", case=spec["id"], keys=len(candidates),
                                          solution=after[key][2], tuning_wall_s=elapsed)), flush=True)
                    del call
                if set(candidates) != expected_keys:
                    raise RuntimeError("Incomplete requested-key coverage")
            else:
                for spec in plan["cases"]:
                    tunable.enable(False)
                    call, reference = make_call(spec, True)
                    result = dict(spec=spec, gemm_key=spec["gemm_key"],
                                  selected_solution=candidates[tuple(spec["gemm_key"])], cache_results={})
                    for cache_mode in plan["cache_modes"]:
                        tunable.enable(False)
                        off = call(cache_mode)
                        off_numeric = compare(off, reference)
                        off_repeat = repeat(call, cache_mode, False, off)
                        tunable.enable(True)
                        on = call(cache_mode)
                        on_numeric = compare(on, reference)
                        on_repeat = repeat(call, cache_mode, True, on)
                        cross = compare(on, off)
                        valid = all(check["pass_gate"] for check in
                                    (off_numeric, off_repeat, on_numeric, on_repeat, cross))
                        result["cache_results"][cache_mode] = dict(
                            default_vs_fp32=off_numeric, tuned_vs_fp32=on_numeric,
                            tuned_vs_default=cross, default_repeatability=off_repeat,
                            tuned_repeatability=on_repeat,
                            differing_half_elements=int((off.view(torch.int16) != on.view(torch.int16)).sum()),
                            validation_pass=valid, timing=abba(call, cache_mode) if valid else None)
                        del off, on
                    result["validation_pass"] = all(v["validation_pass"] for v in result["cache_results"].values())
                    report["cases"].append(result)
                    write_json(path, report)
                    print(json.dumps(dict(phase="replay", case=spec["id"],
                                          validation_pass=result["validation_pass"],
                                          saved_ms={k: v["timing"]["saved_ms"] if v["timing"] else None
                                                    for k, v in result["cache_results"].items()})), flush=True)
                    del call, reference
                report["all_validation_pass"] = all(row["validation_pass"] for row in report["cases"])
            report["status"] = "COMPLETED"
    except Exception as exc:
        report["status"] = "ERROR"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["flags_at_end"] = dict(enabled=tunable.is_enabled(),
                                     tuning=tunable.tuning_is_enabled(),
                                     record_untuned=tunable.record_untuned_is_enabled())
        report["baseline_sha256_after"] = sha(args.baseline_csv)
        report["baseline_unchanged"] = report["baseline_sha256_after"] == fixed_manifest["source_sha256"]
        report["artifacts_after"] = frozen_artifacts()
        report["source_unchanged"] = report["artifacts_after"] == manifest["artifacts"]
        if candidate_manifest is not None:
            report["candidate_sha256_after"] = sha(candidates_path)
            report["candidate_unchanged"] = report["candidate_sha256_after"] == candidate_manifest["source_sha256"]
        write_json(path, report)
        tunable.enable(False)
        tunable.tuning_enable(False)
        tunable.record_untuned_enable(False)
        C.release_scratch()
    if not report["baseline_unchanged"] or not report["source_unchanged"] or not report.get("candidate_unchanged", True):
        raise RuntimeError("An immutable input/source changed during a worker")
    return 0


def bounded_worker(args, phase, plan):
    """Run one GPU child; wall and registry budgets are enforced by CPU parent."""
    logfile = args.out / (phase + ".log")
    argv = [arg for arg in sys.argv[1:] if arg != "--replay-only"]
    command = [sys.executable, "-B", str(Path(__file__).resolve()), *argv, "--phase", phase]
    child_env = dict(os.environ)
    isolated_environment(child_env, args.out / (phase + "_runtime"))
    expected_keys = {tuple(item["gemm_key"]) for item in plan["keys"]}
    seen = {}
    tail = b""
    failure = None
    start = time.monotonic()
    before = gpu_idle_gate("v9 coset " + phase + ": before", 100)
    process = subprocess.Popen(command, cwd=ROOT, env=child_env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, start_new_session=True)
    assert process.stdout is not None
    fd = process.stdout.fileno()
    os.set_blocking(fd, False)
    selector = selectors.DefaultSelector()
    selector.register(fd, selectors.EVENT_READ)

    def consume(line):
        nonlocal failure
        text = line.decode("utf-8", errors="replace")
        match = FINDING.search(text)
        if match:
            key, registered = (match.group(1), match.group(2)), int(match.group(3))
            if phase != "tune" or key not in expected_keys or key in seen:
                failure = "Unexpected or repeated tuning registry header: " + repr(key)
            elif registered > args.max_registered_candidates:
                failure = f"Registered candidate budget exceeded: {registered} > {args.max_registered_candidates}"
            seen[key] = registered
        if text.startswith('{"phase":'):
            print(text, flush=True)

    def stop_child():
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)

    try:
        with logfile.open("wb") as stream:
            eof = False
            while not eof:
                if time.monotonic() - start > args.phase_timeout:
                    failure = f"{phase} exceeded {args.phase_timeout:g}s wall budget"
                if failure:
                    stop_child()
                events = selector.select(timeout=.2)
                for _, _ in events:
                    try:
                        chunk = os.read(fd, 65536)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        eof = True
                        break
                    stream.write(chunk)
                    stream.flush()
                    tail += chunk
                    while b"\n" in tail:
                        line, tail = tail.split(b"\n", 1)
                        consume(line)
                if process.poll() is not None and not events:
                    try:
                        chunk = os.read(fd, 65536)
                    except BlockingIOError:
                        chunk = b""
                    if not chunk:
                        eof = True
                    else:
                        stream.write(chunk)
                        stream.flush()
                        tail += chunk
                        while b"\n" in tail:
                            line, tail = tail.split(b"\n", 1)
                            consume(line)
            if tail:
                consume(tail)
            rc = process.wait(timeout=5)
    finally:
        stop_child()
        selector.close()
        process.stdout.close()
    after = gpu_idle_gate("v9 coset " + phase + ": after", 50, wait_seconds=10)
    if phase == "tune" and set(seen) != expected_keys and failure is None:
        failure = "Verbose registry headers did not prove exactly one bounded pass over every key"
    return dict(rc=rc, failure=failure, wall_s=time.monotonic() - start,
                log=str(logfile.relative_to(ROOT)), gpu_before=before, gpu_after=after,
                registry=[dict(gemm_key=list(key), registered=count) for key, count in seen.items()])


def export_winners(args, plan):
    baseline = csv_manifest(args.baseline_csv)
    candidate = csv_manifest(args.out / "candidates.csv")
    replay = json.loads((args.out / "replay.json").read_text())
    if replay["status"] != "COMPLETED" or not all(replay[k] for k in
                                                ("source_unchanged", "baseline_unchanged", "candidate_unchanged")):
        raise RuntimeError("A complete immutable replay is required for export")
    expected = {tuple(item["gemm_key"]) for item in plan["keys"]}
    rows = row_map(candidate["source_solutions"])
    if set(rows) != expected:
        raise RuntimeError("Export candidates differ from the requested keys")
    by_key = {}
    for case in replay["cases"]:
        by_key.setdefault(tuple(case["gemm_key"]), []).append(case)
    if set(by_key) != expected or len(replay["cases"]) != len(plan["cases"]):
        raise RuntimeError("Replay alias coverage is incomplete")
    accepted, rejected = [], []
    for key, row in rows.items():
        cases = by_key[key]
        timings = [v["timing"] for case in cases for v in case["cache_results"].values() if v["timing"]]
        reasons = []
        if row[2] == "Default":
            reasons.append("default_solution")
        if not all(case["validation_pass"] for case in cases):
            reasons.append("full_conv_numeric_or_16_repeat_gate")
        if len(timings) != len(cases) * len(plan["cache_modes"]):
            reasons.append("missing_timing")
        if any(t["saved_ms"] < 0 for t in timings):
            reasons.append("a_matching_alias_or_cache_mode_regressed")
        if not any(t["saved_ms"] > 0 and (t["saved_ms"] >= args.min_saved_ms or
                                         t["relative_time_saved"] >= args.min_relative_saving) for t in timings):
            reasons.append("below_whole_call_saving_threshold")
        item = dict(row=row, alias_ids=[case["spec"]["id"] for case in cases],
                    rejection_reasons=reasons,
                    min_saved_ms=min((t["saved_ms"] for t in timings), default=None),
                    max_saved_ms=max((t["saved_ms"] for t in timings), default=None))
        (rejected if reasons else accepted).append(item)
    winners_path = args.out / "winners.csv"
    write_csv(winners_path, baseline["source_validators"], [item["row"] for item in accepted])
    suffix = io.StringIO(newline="")
    csv.writer(suffix, lineterminator="\n").writerows(sorted(
        (item["row"] for item in accepted), key=lambda row: tuple(row[:2])))
    original = args.baseline_csv.read_bytes()
    combined = original + (b"" if original.endswith(b"\n") else b"\n") + suffix.getvalue().encode()
    combined_path = args.out / "gfx1030_torch211_rocblas56_v9.csv"
    combined_path.write_bytes(combined)
    checked = csv_manifest(combined_path)
    fixed = row_map(baseline["source_solutions"])
    merged = row_map(checked["source_solutions"])
    if not combined.startswith(original) or any(merged.get(key) != row for key, row in fixed.items()):
        raise RuntimeError("Export did not preserve the v8 bytes and complete rows")
    extra = set(merged) - set(fixed)
    if not extra <= expected or any("_B_6_" not in key[1] for key in extra):
        raise RuntimeError("An unrelated operation entered the v9 table")
    selection = dict(
        schema="applio_v9_coset_bmm_winners", accepted=accepted, rejected=rejected,
        accepted_rows=len(accepted), rejected_rows=len(rejected),
        baseline_rows=len(fixed), total_rows=len(merged),
        all_candidate_validation_pass=replay["all_validation_pass"],
        all_exported_rows_valid=True, baseline_bytes_preserved=True,
        baseline_sha256=baseline["source_sha256"], candidates_sha256=candidate["source_sha256"],
        replay_sha256=sha(args.out / "replay.json"), v9_csv=str(combined_path.relative_to(ROOT)),
        v9_csv_sha256=checked["source_sha256"], no_production_file_modified=True,
        policy=dict(min_saved_ms=args.min_saved_ms, min_relative_time_saved=args.min_relative_saving,
                    thresholds_combined="OR", every_alias_and_cache_mode_nonregressing=True,
                    final_conv_nrmse=.002, minimum_bitwise_repeats=16),
        scope="Exact-key full-coset microbench; full-model parity and formal training ABBA remain required.")
    write_json(args.out / "selection.json", selection)
    return selection


def main():
    args = parse()
    plan = build_plan(args)
    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return 0
    if args.phase:
        return worker(args, plan)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    artifacts = frozen_artifacts()
    if args.replay_only:
        manifest = json.loads(manifest_path.read_text())
        if manifest["plan"] != plan or manifest["artifacts"] != artifacts:
            raise RuntimeError("Resume requires identical plan/source/binary")
    else:
        if manifest_path.exists() or (args.out / "candidates.csv").exists():
            raise RuntimeError("Use a fresh output directory or --replay-only")
        manifest = dict(plan=plan, artifacts=artifacts)
        write_json(manifest_path, manifest)
    summary = dict(schema="applio_v9_coset_bmm_one_pass", status="RUNNING", plan=plan, phases={})
    write_json(args.out / "summary.json", summary)
    phases = ("replay",) if args.replay_only else ("tune", "replay")
    for phase in phases:
        print(json.dumps(dict(phase=phase, status="STARTING", keys=plan["unique_key_count"],
                              aliases=plan["replay_alias_count"], hard_wall_seconds=args.phase_timeout)), flush=True)
        result = bounded_worker(args, phase, plan)
        summary["phases"][phase] = result
        summary["baseline_unchanged"] = sha(args.baseline_csv) == plan["baseline_manifest"]["source_sha256"]
        summary["source_unchanged"] = frozen_artifacts() == artifacts
        write_json(args.out / "summary.json", summary)
        if result["rc"] or result["failure"] or not summary["baseline_unchanged"] or not summary["source_unchanged"]:
            summary["status"] = "FAILED"
            write_json(args.out / "summary.json", summary)
            print(json.dumps(result), flush=True)
            print((args.out / (phase + ".log")).read_text(errors="replace")[-5000:], flush=True)
            return 1
    selection = export_winners(args, plan)
    summary.update(status="COMPLETED", selection=selection)
    write_json(args.out / "summary.json", summary)
    print(json.dumps(dict(status=summary["status"], accepted=selection["accepted_rows"],
                          rejected=selection["rejected_rows"], v9_csv=selection["v9_csv"],
                          v9_csv_sha256=selection["v9_csv_sha256"])), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
