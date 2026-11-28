#!/usr/bin/env python3
"""Diagnostic-only CPU/HIP trace of the actual v10 40k / 4s Synthesizer.infer.

Use under the outer v10 GPU lease. Profiler instrumentation changes latency;
none of these times are an official ABBA result or an 18-ms acceptance test.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from functools import wraps
import json
import os
from pathlib import Path
import sys
import traceback

from v10_harness_common import (
    REPO_DIR, SRC_DIR, frozen_artifacts, inside_repo,
    isolated_environment, preset_environment,
)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _annotate(module, label, record_function):
    original = module.forward
    @wraps(original)
    def wrapped(*args, **kwargs):
        with record_function(label):
            return original(*args, **kwargs)
    module.forward = wrapped
    return original


def _op_record(event, iterations):
    device_total = float(getattr(event, "device_time_total", 0.0))
    self_device_total = float(getattr(event, "self_device_time_total", 0.0))
    return {
        "name": event.key, "count": int(event.count),
        "device_type": str(getattr(event, "device_type", "unknown")),
        "cpu_total_ms": float(event.cpu_time_total) / 1000,
        "cpu_self_ms": float(event.self_cpu_time_total) / 1000,
        "device_total_ms": device_total / 1000,
        "device_self_ms": self_device_total / 1000,
        "device_total_ms_per_infer": device_total / 1000 / iterations,
        "device_self_ms_per_infer": self_device_total / 1000 / iterations,
    }


def _trace_kernels(path, iterations):
    trace = json.loads(path.read_text())
    groups = defaultdict(lambda: {"count": 0, "total_us": 0.0, "max_us": 0.0})
    categories = defaultdict(int)
    for event in trace.get("traceEvents", []):
        category = str(event.get("cat", ""))
        categories[category] += 1
        if event.get("ph") != "X" or "kernel" not in category.lower():
            continue
        duration = float(event.get("dur", 0.0))
        group = groups[event.get("name", "<unnamed>")]
        group["count"] += 1
        group["total_us"] += duration
        group["max_us"] = max(group["max_us"], duration)
    kernels = [
        {"name": name, "count": data["count"],
         "total_ms": data["total_us"] / 1000,
         "mean_us": data["total_us"] / data["count"],
         "max_us": data["max_us"],
         "ms_per_infer": data["total_us"] / 1000 / iterations}
        for name, data in groups.items()
    ]
    kernels.sort(key=lambda item: item["total_ms"], reverse=True)
    return kernels, dict(categories)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("results/v10/profile"))
    p.add_argument("--iterations", type=int, default=5)
    args = p.parse_args()
    if args.iterations < 1:
        p.error("--iterations must be positive")
    output = inside_repo(REPO_DIR / args.output)
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary.json"
    trace_path = output / "chrome_trace.json"
    manifest = frozen_artifacts()
    report = {
        "schema": "applio_v10_inference_profile",
        "status": "RUNNING", "diagnostic_only": True,
        "protocol": {
            "scope": "unmodified Synthesizer.infer with record_function annotations",
            "preset": "v10", "precision": "fp16", "sample_rate": 40000,
            "duration_s": 4.0, "frames": 400, "warmup": 5,
            "profiled_iterations": args.iterations,
            "latency_acceptance": "Not evaluated: profiler overhead is present",
            "module_totals": "Inclusive and nested; do not sum enc_p/flow/dec/ResBlocks",
            "kernel_totals": "Sum of kernel durations, not elapsed end-to-end latency",
        },
        "artifacts_before": manifest,
        "trace": str(trace_path.relative_to(REPO_DIR)),
    }
    save(summary_path, report)
    originals = []
    C = None
    try:
        os.environ.update(preset_environment("v10"))
        os.environ["APPLIO_DIRECT_HIP"] = "0"
        os.environ["APPLIO_DIR"] = str(inside_repo(
            Path(os.environ.get("APPLIO_DIR", str(REPO_DIR / "runtime/applio")))))
        isolated_environment(os.environ, output / "runtime")
        sys.path[:0] = [str(SRC_DIR), os.environ["APPLIO_DIR"]]
        from applio_gemm_tuning import (
            prepare_environment, install_gemm_tuning, tuning_state, assert_readonly_state,
        )
        prepare_environment()
        import torch
        import applio_hip_cpp as C
        import applio_hip_hook as H
        from torch.profiler import ProfilerActivity, profile, record_function
        from v10_resblock_hook import statistics as block_statistics
        from v10_inference_audit import _build, _inputs
        from rvc.lib.algorithm.residuals import ResBlock

        assert os.environ["APPLIO_HIP_V10"] == "1"
        assert ProfilerActivity.CUDA in torch.profiler.supported_activities(), (
            "Installed PyTorch profiler cannot collect HIP/CUDA device activities")
        install_gemm_tuning(output)
        H.install_direct_hip_conv()
        H.install_linear1_fix()
        torch.set_num_threads(1)
        device = torch.device("cuda:0")
        report["profile"] = dict(C.v10_profile())
        assert report["profile"]["enabled"], "v10 C++ runtime was not enabled"

        model, mcfg, source = _build(40000, torch, device)
        model = model.to(device).half()
        phone, lengths, pitch, f0, sid, eps = _inputs(400, 4.0, mcfg, torch, device)
        phone = phone.half()
        del eps
        resblocks = [(name, module) for name, module in model.dec.named_modules()
                     if isinstance(module, ResBlock)]
        assert len(resblocks) == 12, ("Unexpected 40k ResBlock count", len(resblocks))
        targets = [(model.enc_p, "applio.enc_p"),
                   (model.flow, "applio.flow"),
                   (model.dec, "applio.dec")]
        targets += [(module, f"applio.dec.resblock_{i:02d}:{name}")
                    for i, (name, module) in enumerate(resblocks)]
        for module, label in targets:
            originals.append((module, _annotate(module, label, record_function)))
        report["module_labels"] = [label for _, label in targets]
        report["model_sources"] = source

        def step():
            return model.infer(phone, lengths, pitch, f0.float(), sid)[0]

        with torch.inference_mode():
            before = block_statistics()
            for _ in range(5):
                result = step()
            torch.cuda.synchronize()
            warm = block_statistics()
            assert warm["calls"] >= before["calls"] + 5 * len(resblocks), (
                "v10 ResBlock did not execute in every warmup", before, warm)
            report["cache_after_warmup"] = dict(C.v10_cache_stats())
            torch.cuda.reset_peak_memory_stats()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                         record_shapes=False, profile_memory=False,
                         with_stack=False) as prof:
                for _ in range(args.iterations):
                    with record_function("applio.Synthesizer.infer"):
                        result = step()
                    prof.step()
                torch.cuda.synchronize()
            after = block_statistics()
            assert after["calls"] >= warm["calls"] + args.iterations * len(resblocks), (
                "v10 ResBlock did not execute in every profiled inference", warm, after)
            assert result.numel() == 160000 and bool(torch.isfinite(result).all())
            report["resblock_statistics"] = {"before": before, "after_warmup": warm, "after": after}
            report["cache_after_profile"] = dict(C.v10_cache_stats())
            report["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20

        prof.export_chrome_trace(str(trace_path))
        operations = [_op_record(event, args.iterations) for event in prof.key_averages()]
        report["modules"] = sorted(
            (item for item in operations if item["name"].startswith("applio.")),
            key=lambda item: item["name"])
        report["top_ops_by_self_device_time"] = sorted(
            operations, key=lambda item: item["device_self_ms"], reverse=True)[:80]
        report["top_ops_by_self_cpu_time"] = sorted(
            operations, key=lambda item: item["cpu_self_ms"], reverse=True)[:80]
        kernels, categories = _trace_kernels(trace_path, args.iterations)
        report["trace_categories"] = categories
        report["kernel_count"] = sum(item["count"] for item in kernels)
        report["summed_kernel_ms_per_infer"] = sum(item["ms_per_infer"] for item in kernels)
        report["top_kernels"] = kernels[:80]
        assert kernels, "Profiler produced no device kernel events; inspect trace and runtime"
        report["tuning"] = tuning_state()
        assert_readonly_state(report["tuning"])
        report["hip_hits"] = dict(H._HITS)
        report["artifacts_after"] = frozen_artifacts()
        report["artifacts_unchanged"] = report["artifacts_after"] == manifest
        assert report["artifacts_unchanged"], "Source or binary changed during profiling"
        report["status"] = "PASS"
    except Exception:
        report["status"] = "FAIL"
        report["error"] = traceback.format_exc()
        raise
    finally:
        for module, original in originals:
            module.forward = original
        if C is not None:
            C.release_scratch()
        save(summary_path, report)
    print(json.dumps({
        "status": report["status"], "diagnostic_only": True,
        "summary": str(summary_path), "trace": str(trace_path),
        "kernel_count": report["kernel_count"],
        "top_kernels": report["top_kernels"][:8],
        "modules": report["modules"],
    }), flush=True)


if __name__ == "__main__":
    main()
