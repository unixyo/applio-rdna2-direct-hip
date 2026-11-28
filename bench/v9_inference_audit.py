"""CPU-only orchestration of fresh v8/v9 inference and MPD GPU workers."""
from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from v9_harness_common import (
    REPO_DIR, frozen_artifacts, gpu_idle_gate, isolated_environment, preset_environment,
    finite_raw_bit_equal, raw_bit_mismatch,
)


def _worker(suite, mode, name, directory, frozen, kind="infer"):
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError("Inference/MPD coordinator already owns a GPU context")
    inherited = dict(os.environ)
    env = {k: v for k, v in inherited.items()
           if not k.startswith(("APPLIO_HIP_", "PYTORCH_TUNABLEOP_"))}
    preset = "v9" if mode.startswith("v9") else ("v8" if mode.startswith("v8") else "v1")
    env.update(preset_environment(preset, inherited))
    env["APPLIO_DIRECT_HIP"] = "0"  # Explicit operator hooks are installed by this worker.
    isolated_environment(env, REPO_DIR / "runtime/verification")
    output = directory / (name + (".pt" if kind == "infer" else ".json"))
    if frozen_artifacts() != frozen:
        raise RuntimeError("Frozen artifact changed before " + name)
    before = gpu_idle_gate(name + ": before", 100)
    cmd = [sys.executable, "-B", str(Path(suite.__file__).resolve()),
           "--infer-worker" if kind == "infer" else "--mpd-worker", mode,
           "--worker-out", str(output)]
    with (directory / (name + ".log")).open("w") as log:
        rc = subprocess.call(cmd, cwd=REPO_DIR, env=env, stdout=log, stderr=subprocess.STDOUT)
    after = gpu_idle_gate(name + ": after", 50, wait_seconds=10.0)
    if rc != 0:
        raise RuntimeError(f"{name} failed rc={rc}; see {directory / (name + '.log')}")
    payload = (torch.load(output, map_location="cpu", weights_only=False)
               if kind == "infer" else json.loads(output.read_text()))
    identity = payload["meta"]["artifacts"] if kind == "infer" else payload["artifacts"]
    if identity != frozen or frozen_artifacts() != frozen:
        raise RuntimeError("Fresh worker artifact identity mismatch: " + name)
    payload["gpu_exclusivity"] = {"before": before, "after": after}
    return payload


def verify_synthesizer_v9_abba(suite):
    import torch
    directory = REPO_DIR / "results/v9_wav_parity"
    directory.mkdir(parents=True, exist_ok=True)
    frozen = frozen_artifacts()
    records = {}
    order = []
    for mode in ("fp32_ref", "native_amp_fp16", "native_fp16"):
        records[mode] = _worker(suite, mode, mode, directory, frozen)
        order.append(mode)
    for precision in ("fp16", "amp"):
        for name, preset in (("a1", "v8"), ("b1", "v9"), ("b2", "v9"), ("a2", "v8")):
            key = f"{precision}_{name}"
            mode = f"{preset}_direct_hip_{precision}"
            records[key] = _worker(suite, mode, key, directory, frozen)
            order.append(key)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU coordinator initialized GPU while loading results")

    # CPU-only comparisons: no parent context may coexist with a future GPU worker.
    native = records["native_fp16"]
    ref = records["fp32_ref"]
    v8, v9 = records["fp16_a1"], records["fp16_b1"]
    for precision in ("fp16", "amp"):
        for preset, arms in (("v8", ("a1", "a2")), ("v9", ("b1", "b2"))):
            keys = tuple(f"{precision}_{arm}" for arm in arms)
            assert all(records[k]["meta"]["rep_16"] for k in keys), preset + ": 16-run repeatability failed"
            assert finite_raw_bit_equal(records[keys[0]]["wav_unmod"], records[keys[1]]["wav_unmod"]), (
                preset + ": fresh-process waveform bits differ",
                raw_bit_mismatch(records[keys[0]]["wav_unmod"], records[keys[1]]["wav_unmod"]))
    metrics = {
        "native_fp16_vs_fp32": suite.multi_stft_metrics(native["wav_matched"], ref["wav_matched"]),
        "v8_fp16_vs_fp32": suite.multi_stft_metrics(v8["wav_matched"], ref["wav_matched"]),
        "v9_fp16_vs_fp32": suite.multi_stft_metrics(v9["wav_matched"], ref["wav_matched"]),
        "v9_fp16_vs_native_fp16": suite.multi_stft_metrics(v9["wav_matched"], native["wav_matched"]),
        "v9_fp16_vs_v8_fp16": suite.multi_stft_metrics(v9["wav_matched"], v8["wav_matched"]),
        "unmodified_infer_v9_vs_native_fp16": suite.multi_stft_metrics(v9["wav_unmod"], native["wav_unmod"]),
        "unmodified_infer_v9_vs_v8_fp16": suite.multi_stft_metrics(v9["wav_unmod"], v8["wav_unmod"]),
    }
    snr_ref = metrics["v9_fp16_vs_fp32"]["waveform_snr_db"]
    assert snr_ref >= 40.0 and snr_ref >= metrics["native_fp16_vs_fp32"]["waveform_snr_db"] - 0.5, metrics
    assert metrics["v9_fp16_vs_native_fp16"]["waveform_snr_db"] >= 55.0, metrics
    assert metrics["unmodified_infer_v9_vs_native_fp16"]["waveform_snr_db"] >= 55.0, metrics
    sr = int(ref["meta"]["sr"])
    exports = {}
    for name, record in (("fp32_ref", ref), ("native_fp16", native), ("v8_fp16", v8), ("v9_fp16", v9)):
        for kind in ("matched", "unmod"):
            tag = f"{name}_{kind}"
            exports[tag] = suite.write_pcm16_wav(directory / f"{tag}_40k.wav", record["wav_" + kind], sr)
    benchmarks = {}
    for precision in ("fp16", "amp"):
        a = [sample for arm in ("a1", "a2") for sample in records[f"{precision}_{arm}"]["meta"]["samples_ms"]]
        b = [sample for arm in ("b1", "b2") for sample in records[f"{precision}_{arm}"]["meta"]["samples_ms"]]
        am, bm = statistics.median(a), statistics.median(b)
        benchmarks[precision] = {
            "order": ["v8", "v9", "v9", "v8"],
            "v8_samples_ms": a, "v9_samples_ms": b,
            "v8_median_ms": am, "v9_median_ms": bm, "speedup": am / bm,
            "v8_mean_ms": statistics.mean(a), "v9_mean_ms": statistics.mean(b),
            "v9_target_22ms_pass": bm < 22.0,
            "v9_x_realtime": 4000.0 / bm,
            "runs": {k: records[f"{precision}_{k}"]["meta"] for k in ("a1", "b1", "b2", "a2")},
        }
    return {
        "measurement_protocol": "3 native controls + symmetric v8/v9 ABBA for pure FP16 and AMP; every worker is a fresh process; CPU coordinator owns no GPU context",
        "worker_order": order, "sample_rate": sr, "audio_duration_s": ref["wav_matched"].numel() / sr,
        "bitwise_16run_repeatable": True, "cross_process_waveform_bits_equal": True,
        "raw_bit_pass": True,
        "parity_metrics": metrics, "wav_exports": exports, "inference_abba": benchmarks,
        "worker_records": {k: {"meta": v["meta"], "gpu_exclusivity": v["gpu_exclusivity"]} for k, v in records.items()},
        "artifacts_before": frozen, "artifacts_after": frozen_artifacts(),
    }


def verify_mpd_controls(suite):
    directory = REPO_DIR / "results/v9_mpd_controls"
    directory.mkdir(parents=True, exist_ok=True)
    frozen = frozen_artifacts()
    results = {}
    for preset in ("v8", "v9"):
        payload = _worker(suite, preset, preset, directory, frozen, kind="mpd")
        raw = payload["result"]["mpd_dstep_grad_nrmse_v8_vs_fp32_raw"]
        if not raw <= 0.0007:
            raise AssertionError(f"{preset}: raw MPD D-step gradient NRMSE {raw} exceeds 0.0007")
        results[preset] = payload
    return results
