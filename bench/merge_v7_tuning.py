"""Reproduce the fixed, read-only gfx1030 rocBLAS Half GEMM selection.

CPU-only: validates completed tune/replay artifacts, maps each complete Conv
measurement to its actual GEMM key, and writes only measured whole-call wins.
No torch import, GPU work, online tuning, or runtime CSV mutation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from applio_gemm_tuning import csv_manifest

DEFAULT_INPUTS = (
    "results/v7_tunable_mpd1024_full",
    "results/v7_tunable_mpd512_full",
    "results/v7_tunable_mpd128_full",
    "results/v7_tunable_generator_fp16_rounding",
)
SPEC_KEYS = ("family", "b", "ci", "co", "h", "q", "k", "d", "s", "direction")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def case_key(case):
    return tuple(case[k] for k in SPEC_KEYS)


def gemm_key(case):
    """Match installed CPP row-major mm/matmul to rocBLAS column-major keys."""
    b, ci, co, h, q, k, d, s = (case[x] for x in ("b", "ci", "co", "h", "q", "k", "d", "s"))
    direction = case["direction"]
    if direction not in ("fwd", "dx", "dw"):
        raise ValueError("Merge requires isolated fwd/dx/dw measurements, not combined bwd")
    ho = (h + 2*case["padding"] - d*(k-1) - 1)//s + 1
    if ho != case["output_height"]:
        raise ValueError(f"Inconsistent output size: {case}")
    batched = case["family"] == "k1" and direction != "dw"
    nt = h if batched else b*ho*q
    kt = ci*k
    if batched and (k, d, s, q, ho) != (1, 1, 1, 1, h):
        raise ValueError("Unexpected K1 batched-matmul shape")
    if direction == "fwd":
        op, dims = "nn", (nt, co, kt, nt, kt, nt)
    elif direction == "dx":
        op, dims = "nt", (nt, kt, co, nt, kt, nt)
    else:
        op, dims = "tn", (kt, co, nt, nt, nt, kt)
    m, n, kk, lda, ldb, ldc = dims
    kind = "GemmStridedBatchedTunableOp" if batched else "GemmTunableOp"
    batch = f"_B_{b}" if batched else ""
    return (f"{kind}_Half_{op.upper()}",
            f"{op}_{m}_{n}_{kk}{batch}_ld_{lda}_{ldb}_{ldc}")


def row_map(rows):
    out = {}
    for row in rows:
        key = tuple(row[:2])
        if len(row) != 4 or key in out:
            raise ValueError(f"Malformed or duplicate solution row: {row}")
        timing = float(row[3])
        if not math.isfinite(timing) or timing < 0:
            raise ValueError(f"Invalid recorded GEMM time: {row}")
        out[key] = list(row)
    return out


def same_solutions(a, b):
    return {k: v[2] for k, v in a.items()} == {k: v[2] for k, v in b.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", nargs="+", default=list(DEFAULT_INPUTS))
    ap.add_argument("--output", default="src/tuning/gfx1030_torch211_rocblas56.csv")
    ap.add_argument("--evidence", default="results/v7_tuning_merge_evidence.json")
    ap.add_argument("--min-relative-saving", type=float, default=0.02)
    ap.add_argument("--min-saved-ms", type=float, default=0.005)
    ap.add_argument("--minimum-repeats", type=int, default=16)
    args = ap.parse_args()
    if not (0 <= args.min_relative_saving < 1 and args.min_saved_ms >= 0 and args.minimum_repeats >= 2):
        raise ValueError("Invalid merge thresholds")

    validators = None
    all_rows, groups, sources = {}, {}, []
    for name in args.inputs:
        directory = (ROOT / name).resolve()
        paths = {k: directory / k for k in ("tune.json", "replay.json", "summary.json", "selected.csv")}
        tune, replay, summary = [json.loads(paths[k].read_text()) for k in ("tune.json", "replay.json", "summary.json")]
        manifest = csv_manifest(paths["selected.csv"])
        if not (summary["phases"]["tune"]["rc"] == 0 and
                summary["phases"]["replay"]["rc"] == 0 and
                summary["csv_unchanged_after_replay"] is True and
                summary["replay_untuned_rows"] == []):
            raise ValueError(f"Input did not complete a clean, read-only replay: {directory}")
        if tune["phase"] != "tune" or replay["phase"] != "replay":
            raise ValueError("Incorrect report phases")
        current_validators = manifest["source_validators"]
        if validators is None:
            validators = current_validators
        for values in (current_validators, tune["validators"], replay["validators"]):
            if len(values) != len(validators) or dict(values) != dict(validators):
                raise ValueError(f"Conflicting/missing validators: {directory}")
        if not (dict(validators).get("GCN_ARCH_NAME") == "gfx1030" and
                dict(validators).get("PT_VERSION") == "2.11.0" and
                dict(validators).get("ROCBLAS_VERSION", "").startswith("5.6.")):
            raise ValueError("This fixed table targets gfx1030 / torch 2.11 / rocBLAS 5.6")
        for field in ("torch", "hip", "device", "compute_contract"):
            if tune[field] != replay[field]:
                raise ValueError(f"Tune/replay {field} mismatch: {directory}")
        if tune["hipblaslt_enabled"] is not False or replay["hipblaslt_enabled"] is not False:
            raise ValueError("Only isolated rocBLAS replay is accepted")
        binary_hashes = {k: v for k, v in tune["source_sha256"].items() if k.endswith(".so")}
        replay_binary_hashes = {k: v for k, v in replay["source_sha256"].items() if k.endswith(".so")}
        if not binary_hashes or binary_hashes != replay_binary_hashes:
            raise ValueError("Loaded kernel/CPP binaries changed between tune and replay")

        selected = row_map(manifest["source_solutions"])
        if not same_solutions(selected, row_map(tune["selected_results"])) or not same_solutions(
                selected, row_map(replay["selected_results"])):
            raise ValueError("CSV and tune/replay selected-solution tables disagree")
        for key, row in selected.items():
            if key in all_rows and all_rows[key][2] != row[2]:
                raise ValueError(f"Conflicting selected solution for {key}")
            all_rows.setdefault(key, row)
        r_cases = {case_key(case): case for case in replay["cases"]}
        if len(r_cases) != len(replay["cases"]) or len(r_cases) != len(tune["cases"]):
            raise ValueError("Missing or duplicate replay case specs")
        first_added = {}
        for index, case in enumerate(tune["cases"]):
            key = gemm_key(case)
            for row in case["solutions_added"]:
                added_key = tuple(row[:2])
                if added_key != key or added_key in first_added or selected.get(key, [None, None, None])[2] != row[2]:
                    raise ValueError(f"Unexpected first-added GEMM mapping: {case}")
                first_added[added_key] = index
            if key not in first_added:
                raise ValueError(f"No earlier solutions_added record for reused signature {key}")
            measured = r_cases[case_key(case)]
            if gemm_key(measured) != key:
                raise ValueError("Tune/replay GEMM shape mapping differs")
            errors = measured["baseline_nrmse"] + measured["tuned_nrmse"]
            if not errors or not all(math.isfinite(e) and 0 <= e <= 0.002 for e in errors):
                raise ValueError(f"Convolution FP32 NRMSE gate failed: {case}")
            if not (measured["bitwise_repeatable_off_on"] is True and
                    measured["repeat_checks_per_mode"] >= args.minimum_repeats):
                raise ValueError(f"Insufficient fixed-input repeatability evidence: {case}")
            off, on = measured["off_ms"], measured["on_ms"]
            if not (math.isfinite(off) and math.isfinite(on) and off > 0 and on > 0):
                raise ValueError("Invalid replay whole-call timings")
            saved, fraction = off-on, (off-on)/off
            if not math.isclose(saved, measured["saved_ms"], rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError("Recorded and recomputed whole-call savings disagree")
            evidence = {
                "input_directory": relative(directory), "tune_case_index": index,
                "first_added_tune_case_index": first_added[key],
                "reused_existing_signature": not bool(case["solutions_added"]),
                "case": {k: case[k] for k in SPEC_KEYS},
                "input_shape": case["input_shape"], "weight_shape": case["weight_shape"],
                "output_shape": case["output_shape"],
                "off_ms": off, "on_ms": on, "saved_ms": saved,
                "relative_time_saved": fraction,
                "meets_saving_threshold": saved > 0 and (
                    fraction >= args.min_relative_saving or saved >= args.min_saved_ms),
                "baseline_nrmse": measured["baseline_nrmse"],
                "tuned_nrmse": measured["tuned_nrmse"],
                "on_vs_off_nrmse": measured["on_vs_off_nrmse"],
                "repeat_checks_per_mode": measured["repeat_checks_per_mode"],
                "bitwise_repeatable_off_on": measured["bitwise_repeatable_off_on"],
                "counterbalanced_pairs": measured["pairs"],
            }
            groups.setdefault(key, []).append(evidence)
        if set(first_added) != set(selected):
            raise ValueError("Selected CSV contains a solution with no measured case")
        sources.append({
            "directory": relative(directory),
            "artifact_sha256": {relative(p): sha(p) for p in paths.values()},
            "candidate_screen": tune["candidate_screen"],
            "replay_csv_selection_screen": replay.get("csv_selection_screen"),
            "cases": len(tune["cases"]), "unique_signatures": len(selected),
            "loaded_binary_sha256": binary_hashes,
        })

    accepted, rejected = [], []
    for key in sorted(groups):
        row = all_rows[key]
        measurements = groups[key]
        reasons = []
        if row[2] == "Default":
            reasons.append("default_solution")
        if not any(m["meets_saving_threshold"] for m in measurements):
            reasons.append("no_whole_call_measurement_meets_saving_threshold")
        if any(m["saved_ms"] < 0 for m in measurements):
            reasons.append("at_least_one_matching_case_regresses")
        item = {"solution_row": row, "measurements": measurements, "rejection_reasons": reasons}
        (rejected if reasons else accepted).append(item)
    if not accepted:
        raise ValueError("No replay-validated whole-call winners qualify")
    out = (ROOT / args.output).resolve()
    evidence_path = (ROOT / args.evidence).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerows([["Validator", *v] for v in validators])
    writer.writerows(item["solution_row"] for item in accepted)
    out.write_bytes(buffer.getvalue().encode("utf-8"))
    report = {
        "schema": "applio_v7_fixed_tunable_selection",
        "merge_script": relative(__file__), "merge_script_sha256": sha(__file__),
        "selection_policy": {
            "default_excluded": True, "minimum_relative_time_saved": args.min_relative_saving,
            "minimum_saved_ms": args.min_saved_ms, "threshold_combination": "OR",
            "reused_signature": "at least one complete Conv replay must qualify; every measured matching case must be nonregressing",
            "minimum_bitwise_repeats_each_mode": args.minimum_repeats,
            "fp32_convolution_nrmse_limit": 0.002,
            "official_mpd_dstep_nrmse_limit_unchanged": 0.0007,
            "official_mpd_gate_executed_by_merge": False,
        },
        "validators": validators, "inputs": sources,
        "accepted_rows": accepted, "rejected_rows": rejected,
        "accepted_row_count": len(accepted), "rejected_row_count": len(rejected),
        "case_count": sum(len(v) for v in groups.values()),
        "output_csv": relative(out), "output_csv_sha256": sha(out),
        "line_endings": "LF",
        "scope": "Microbench selection only. Actual training dispatch can bypass listed GEMMs (including direct-HIP dW); savings are not an epoch-time prediction.",
    }
    evidence_path.write_text(json.dumps(report, indent=2) + "\n")
    # The shared runtime parser checks the final immutable artifact without torch.
    checked = csv_manifest(out)
    if checked["source_row_count"] != len(accepted):
        raise ValueError("Merged CSV verification failed")
    print(json.dumps({
        "output": str(out), "sha256": sha(out), "evidence": str(evidence_path),
        "accepted_rows": len(accepted), "rejected_rows": len(rejected),
        "measured_cases": report["case_count"], "gpu_initialized": False,
    }, indent=2))


if __name__ == "__main__":
    main()
