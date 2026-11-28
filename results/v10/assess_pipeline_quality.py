#!/usr/bin/env python3
"""CPU-only assessment of saved frozen v10 real-pipeline ABBA waveforms."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
import v10_pipeline_abba as harness
from v10_harness_common import frozen_artifacts, inside_repo


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assess(args):
    assert "torch" not in sys.modules
    import numpy as np
    import soundfile as sf
    summary_path = inside_repo(Path(args.summary))
    manifest_path = inside_repo(Path(args.frozen_manifest))
    output_path = inside_repo(Path(args.output)) if args.output else summary_path.parent / "quality_assessment.json"
    assert output_path not in (summary_path, manifest_path)
    source = json.loads(summary_path.read_text())
    frozen = json.loads(manifest_path.read_text())
    expected = frozen["artifacts"]
    assert source["artifacts_before"] == source["artifacts_after"] == expected
    assert all(r["artifacts"] == r["artifacts_after"] == expected for r in source["workers"].values())
    assert sha(ROOT / "results/v10/pipeline_inputs/manifest.json") == frozen["input_manifest_sha256"]
    current_matches = frozen_artifacts() == expected
    source_sha, manifest_sha = sha(summary_path), sha(manifest_path)
    workers = source["workers"]
    pool, wave_info, metric_cache = {}, {}, {}

    def wave(label, case, latest=False):
        row = workers[label]["cases"][case]
        prefix = "latest_wave" if latest else "wave"
        path = inside_repo(Path(row[prefix + "_path"]))
        cache_key = str(path)
        if cache_key not in wave_info:
            assert sha(path) == row[prefix + "_sha256"], cache_key
            values, sample_rate = sf.read(path, dtype="float32")
            assert values.ndim == 1 and sample_rate == row["sample_rate"]
            digest = hashlib.sha256(values.tobytes()).hexdigest()
            if digest not in pool:
                pool[digest] = values
            x = pool[digest].astype(np.float64)
            wave_info[cache_key] = {
                "digest": digest, "samples": len(values), "sample_rate": sample_rate,
                "peak": float(np.abs(x).max()), "rms": float(np.sqrt(np.mean(x*x))),
                "finite": bool(np.isfinite(x).all()), "path": str(path),
            }
        return wave_info[cache_key]

    def metrics(a, b):
        key = (a["digest"], b["digest"])
        if key not in metric_cache:
            if a["digest"] == b["digest"]:
                den = max(b["rms"]**2, 1e-30)
                result = {
                    "shape_match": True, "finite": a["finite"] and b["finite"],
                    "waveform_snr_db": float(10*np.log10(den/1e-30)),
                    "waveform_nrmse": 0.0, "waveform_max_abs": 0.0,
                    "multi_stft_mag_nrmse": [0.0, 0.0, 0.0],
                    "multi_stft_mag_nrmse_mean": 0.0,
                }
            else:
                result = harness.metrics(pool[a["digest"]], pool[b["digest"]])
            metric_cache[key] = result
        return dict(metric_cache[key], raw_samples_equal=a["digest"] == b["digest"])

    def threshold(metric, key, value, lower_bound=False):
        x = metric.get(key)
        return (metric.get("shape_match") is True and metric.get("finite") is True
                and x is not None and (x >= value if lower_bound else x <= value))

    results = {}
    case_names = list(next(iter(workers.values()))["cases"])
    for case in case_names:
        labels = [label for label, record in workers.items() if case in record["cases"]]
        first = {label: wave(label, case) for label in labels}
        latest = {label: wave(label, case, latest=True) for label in labels}
        row_reports = {}
        repeat_guards = []
        all_finite = all(first[l]["finite"] and latest[l]["finite"] for l in labels)
        shape_equal = len({(x["samples"], x["sample_rate"]) for x in first.values()}) == 1
        chunk_sets = []
        for label in labels:
            record = workers[label]
            row = record["cases"][case]
            timed = [r for r in row["rows"] if r["timed"]]
            chunk_sets.extend(tuple(r["chunk_input_samples_16k"]) for r in row["rows"])
            all_finite = all_finite and all(r["finite"] for r in row["rows"])
            repeat = metrics(latest[label], first[label])
            distinct = len(timed) > 1
            if distinct:
                repeat_guards.append(threshold(repeat, "waveform_nrmse", 0.002))
            before, after = row["v10_resblock_before"], row["v10_resblock_after"]
            block_delta = {k: after[k] - before.get(k, 0) for k in after}
            row_reports[label] = {
                "mode": record["mode"], "wave": first[label],
                "warmup_iterations": len(row["rows"]) - len(timed),
                "timed_iterations": len(timed),
                "timed_wall_s": [r["wall_s"] for r in timed],
                "median_wall_s": row["median_wall_s"],
                "chunk_count": row["chunk_count"],
                "chunk_input_samples_16k": row["rows"][0]["chunk_input_samples_16k"],
                "synth_frames": row["rows"][0]["synth_frames"],
                "input_seconds": row["input_seconds"],
                "chunk_purges_skipped": row["chunk_purges_skipped"],
                "v10_resblock_delta": block_delta,
                "within_process_repeat": {"distinct_timed_iterations": distinct, "metrics": repeat},
            }
            if record["mode"].startswith("v10"):
                assert block_delta["calls"] > 0, (label, case)
        same_chunks = len(set(chunk_sets)) == 1
        comparisons, cross_repeats = {}, {}
        for suite in ("primary", "matched"):
            if suite + "_a1" not in first:
                continue
            a1, a2, b1, b2 = [suite + "_" + arm for arm in ("a1", "a2", "b1", "b2")]
            comparisons[suite + "_v10_vs_v9"] = metrics(first[b1], first[a1])
            comparisons[suite + "_v10_vs_v9_second_pair"] = metrics(first[b2], first[a2])
            for name, pair in ((suite + "_v9", (a2, a1)), (suite + "_v10", (b2, b1))):
                m = metrics(first[pair[0]], first[pair[1]])
                cross_repeats[name] = m
                repeat_guards.append(threshold(m, "waveform_nrmse", 0.002))
        if "primary_b1" in first and "matched_b1" in first:
            comparisons["v10_primary_vs_matched"] = metrics(first["primary_b1"], first["matched_b1"])
        has_fp32 = "native_fp32" in first
        has_amp = "native_amp" in first
        native_floor = metrics(first["native_amp"], first["native_fp32"]) if has_fp32 and has_amp else None
        candidates = {}
        for label in labels:
            if not workers[label]["mode"].startswith("v10"):
                continue
            vs_fp32 = metrics(first[label], first["native_fp32"]) if has_fp32 else None
            vs_amp = metrics(first[label], first["native_amp"]) if has_amp else None
            primary_reference = first.get("primary_a1")
            vs_v9_fp32 = metrics(first[label], primary_reference) if primary_reference else None
            matched_reference = first.get("matched_a1")
            vs_v9_amp = metrics(first[label], matched_reference) if matched_reference else None
            loss = native_floor["waveform_snr_db"] - vs_fp32["waveform_snr_db"] if native_floor else None
            guards = {
                "native_fp32_at_least_40db": threshold(vs_fp32, "waveform_snr_db", 40, True) if vs_fp32 else "NOT_MEASURED",
                "native_amp_pair_at_least_55db": threshold(vs_amp, "waveform_snr_db", 55, True) if vs_amp else "NOT_MEASURED",
                "native_quality_minus_0_5db": loss <= 0.5 if loss is not None else "NOT_MEASURED",
                "v9_fp32_pair_at_least_40db": threshold(vs_v9_fp32, "waveform_snr_db", 40, True) if vs_v9_fp32 else "NOT_MEASURED",
                "v9_amp_pair_at_least_55db": threshold(vs_v9_amp, "waveform_snr_db", 55, True) if vs_v9_amp else "NOT_MEASURED",
            }
            candidates[label] = {
                "vs_native_fp32": vs_fp32, "vs_native_amp": vs_amp,
                "vs_v9_fp32": vs_v9_fp32, "vs_v9_amp": vs_v9_amp,
                "snr_loss_relative_to_native_amp_db": loss, "guards": guards,
            }
        finite_gates = {"finite": all_finite, "same_output_shape": shape_equal,
                        "same_silence_chunks": same_chunks,
                        "independent_repeat_nrmse_at_most_0_002": bool(repeat_guards) and all(repeat_guards)}
        candidate_measured_guards = [value for r in candidates.values() for value in r["guards"].values() if isinstance(value, bool)]
        measured_pass = all(finite_gates.values()) and bool(candidate_measured_guards) and all(candidate_measured_guards)
        results[case] = {
            "status": "PASS_MEASURED_GATES" if measured_pass else "FAIL_MEASURED_GATES",
            "native_floor_status": "MEASURED" if native_floor else "NOT_MEASURED",
            "native_amp_vs_native_fp32": native_floor,
            "workers": row_reports, "comparisons": comparisons, "candidates": candidates,
            "fresh_process_repeat_metrics": cross_repeats, "structural_and_repeat_guards": finite_gates,
            "timing": {suite: {k: v for k, v in cases[case].items()
                              if k in ("a_mode", "b_mode", "a_samples_s", "b_samples_s", "a_median_s",
                                       "b_median_s", "speedup", "time_reduction_pct", "chunk_lengths_16k")}
                       for suite, cases in source["comparisons"].items() if case in cases},
        }
        print(json.dumps({"assessed": case, "status": results[case]["status"],
                          "candidate_losses_db": {k: v["snr_loss_relative_to_native_amp_db"] for k,v in candidates.items()}}), flush=True)
        # Cases are independent; release full-song arrays before loading another.
        pool.clear()
        wave_info.clear()
        metric_cache.clear()
    assert "torch" not in sys.modules
    assert sha(summary_path) == source_sha and sha(manifest_path) == manifest_sha
    assessment = {
        "status": "CPU_AUDIO_ASSESSMENT; pipeline gate scope only, not overall release approval",
        "cpu_only": True, "torch_imported": False,
        "summary": str(summary_path), "summary_sha256": source_sha,
        "frozen_manifest_sha256": manifest_sha,
        "frozen_artifact_digest": frozen["artifact_digest_sha256"],
        "records_match_frozen": True, "current_artifacts_match_frozen": current_matches,
        "input_manifest_matches_freeze": True,
        "worker_order": source["worker_order"], "cases": results,
        "all_measured_gates_pass": all(r["status"] == "PASS_MEASURED_GATES" for r in results.values()),
        "worker_final_state": {label: {k: record.get(k) for k in
                                     ("mode", "pipeline_hook", "v10_resblock", "v10_profile", "v10_cache_stats", "gpu_exclusivity")}
                               for label, record in workers.items()},
        "scope": "Unmodified actual pipeline WAVs. Native FP32/AMP references are used only when present. "
                 "Same-seed FP32/AMP includes source dtype/RNG effects; matched AMP comparisons are separate. "
                 "Within-process first/last is independent only for timed_iterations>1; fresh-process ABBA repeats remain independent. "
                 "SNR guards are 40 dB FP32, 55 dB same AMP, native floor minus0.5 dB; repeat NRMSE<=0.002. "
                 "Multi-STFT raw metrics are reported without inventing an extra threshold.",
    }
    write = json.dumps(assessment, indent=2, allow_nan=False) + "\n"
    output_path.write_text(write)
    print(json.dumps({"assessment": str(output_path), "sha256": sha(output_path),
                      "all_measured_gates_pass": assessment["all_measured_gates_pass"]}))
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--frozen-manifest", required=True)
    parser.add_argument("--output")
    return assess(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
