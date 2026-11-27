#!/usr/bin/env python3
"""Verify Winograd reverse-only weights against the original scalar transpose.

Mode 0/1 must remain the old scalar forward/transpose+reverse paths. Mode 2
reverses taps while retaining [CO,CI], so its transpose must match mode 1.
Only running this script launches GPU work. Old failed reports are retained.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=ROOT / "results/v7_winograd_weight_reverse.json")
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--repeat-checks", type=int, default=4)
    ap.add_argument("--no-timing", action="store_true")
    args = ap.parse_args()
    if min(args.iterations, args.warmup, args.rounds, args.repeat_checks) < 1:
        ap.error("Iteration counts must be positive")

    import torch
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    lib_path = SRC / "librdna2_applio_full.so"
    lib = ctypes.CDLL(str(lib_path))
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    functions = {}
    for label, name in (("scalar", "v7_wino_weight_scalar_launch"),
                        ("candidate", "v7_wino_weight_launch")):
        fn = getattr(lib, name)
        fn.argtypes = [pointer, pointer, integer, integer, integer, integer, pointer]
        fn.restype = integer
        functions[label] = fn
    stream = pointer(torch.cuda.current_stream().cuda_stream)

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    files = [SRC / "v7_winograd.hip", lib_path, Path(__file__).resolve()]
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "applio_v7_winograd_weight_reverse",
        "status": "RUNNING",
        "torch": str(torch.__version__), "hip": torch.version.hip,
        "device": torch.cuda.get_device_name(),
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in files},
        "comparison": "Mode2 [alpha,CO,CI].transpose(1,2) versus original mode1 [alpha,CI,CO]",
        "repeatability": "Each implementation compared to its own first output; separate from cross-path bits",
        "correctness_addresses": "Storage offset 17 Half elements, with guards",
        "timing_addresses": "Fresh offset0 tensors, same alignment as production allocations",
        "repeat_checks": args.repeat_checks,
        "timing": {"iterations": args.iterations, "rounds": args.rounds,
                   "scope": "1024x1024 weight kernel only, no allocation or GEMM"},
        "cases": [],
    }

    def save():
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    def launch(label, w, out, ci, co, tile, mode):
        rc = functions[label](pointer(w.data_ptr()), pointer(out.data_ptr()),
                              ci, co, tile, mode, stream)
        if rc:
            raise RuntimeError(f"{label} mode{mode} launch failed: {rc}")

    def bits_equal(a, b):
        return bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))

    def canonical(value, ci, co, tile, mode):
        if mode == 2:
            return value.view(tile + 4, co, ci).transpose(1, 2).contiguous().view(-1)
        return value

    def compare(old, new):
        finite = bool(torch.isfinite(old).all()) and bool(torch.isfinite(new).all())
        count = int(torch.count_nonzero(old.view(torch.int16) != new.view(torch.int16)).item())
        result = {"half_bit_differences": count, "all_finite": finite,
                  "bitwise_equal": count == 0, "nrmse": None, "max_abs_error": None}
        if finite:
            reference, actual = old.float(), new.float()
            delta = actual - reference
            result["nrmse"] = float(delta.square().mean().sqrt() /
                                    reference.square().mean().sqrt().clamp_min(1e-30))
            result["max_abs_error"] = float(delta.abs().max())
        return result

    guard_count, sentinel = 17, 123.0

    def guarded(elements):
        storage = torch.full((elements + 2 * guard_count,), sentinel,
                             dtype=torch.float16, device="cuda")
        return storage, storage[guard_count:guard_count + elements]

    def guards_ok(storage):
        return bool(torch.all(storage[:guard_count] == sentinel)) and bool(
            torch.all(storage[-guard_count:] == sentinel))

    def time_pair(aligned_w, ci, co, tile):
        elements = (tile + 4) * ci * co
        scalar = torch.empty(elements, dtype=torch.float16, device="cuda")
        reverse = torch.empty_like(scalar)
        assert aligned_w.storage_offset() == scalar.storage_offset() == reverse.storage_offset() == 0
        assert aligned_w.data_ptr() % 16 == scalar.data_ptr() % 16 == reverse.data_ptr() % 16 == 0
        paths = {"scalar_transpose": ("scalar", scalar, 1),
                 "reverse_only": ("candidate", reverse, 2)}
        for _ in range(args.warmup):
            for label, value, mode in paths.values():
                launch(label, aligned_w, value, ci, co, tile, mode)
        torch.cuda.synchronize()
        blocks = []
        for round_id in range(args.rounds):
            for position, arm in enumerate(("scalar_transpose", "reverse_only",
                                             "reverse_only", "scalar_transpose")):
                label, value, mode = paths[arm]
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(args.iterations):
                    launch(label, aligned_w, value, ci, co, tile, mode)
                end.record()
                end.synchronize()
                blocks.append({"round": round_id, "position": position, "arm": arm,
                               "event_ms": start.elapsed_time(end) / args.iterations})
        medians = {
            arm: statistics.median(r["event_ms"] for r in blocks if r["arm"] == arm)
            for arm in paths
        }
        return {"blocks": blocks, **medians,
                "speedup": medians["scalar_transpose"] / medians["reverse_only"],
                "saved_ms": medians["scalar_transpose"] - medians["reverse_only"],
                "post_timing_comparison": compare(scalar, canonical(reverse, ci, co, tile, 2)),
                "input_address_mod16": aligned_w.data_ptr() % 16,
                "output_address_mod16": reverse.data_ptr() % 16}

    save()
    try:
        shapes = [(1, 1), (3, 5), (15, 17), (16, 16), (17, 31),
                  (31, 33), (33, 17), (127, 129), (1024, 1024)]
        with torch.no_grad():
            for ci, co in shapes:
                torch.manual_seed(271127 + ci * 17 + co)
                w_storage, w_flat = guarded(ci * co * 5)
                w_flat.copy_(torch.randn(w_flat.shape, dtype=torch.float16, device="cuda"))
                w = w_flat.view(co, ci, 5, 1)
                before = w.clone()  # Offset0 copy is also the production-aligned timing input.
                for tile in (2, 4):
                    for mode in (0, 1, 2):
                        reference_mode = int(mode != 0)
                        elements = (tile + 4) * ci * co
                        old_storage, old = guarded(elements)
                        new_storage, new = guarded(elements)
                        old.fill_(float("nan"))
                        new.fill_(float("nan"))
                        launch("scalar", w, old, ci, co, tile, reference_mode)
                        launch("candidate", w, new, ci, co, tile, mode)
                        torch.cuda.synchronize()
                        initial_old, initial_new = old.clone(), new.clone()
                        cross = compare(old, canonical(new, ci, co, tile, mode))
                        stable_old, stable_new = True, True
                        for _ in range(args.repeat_checks - 1):
                            launch("scalar", w, old, ci, co, tile, reference_mode)
                            launch("candidate", w, new, ci, co, tile, mode)
                            stable_old = stable_old and bits_equal(initial_old, old)
                            stable_new = stable_new and bits_equal(initial_new, new)
                        guard_ok = all(guards_ok(s) for s in (w_storage, old_storage, new_storage))
                        input_ok = bits_equal(w, before)
                        row = {
                            "CI": ci, "CO": co, "tile": tile, "mode": mode,
                            "reference_mode": reference_mode, **cross,
                            "scalar_repeatable": stable_old, "candidate_repeatable": stable_new,
                            "guards_unchanged": guard_ok, "input_unchanged": input_ok,
                            "input_address_mod16": w.data_ptr() % 16,
                            "output_address_mod16": new.data_ptr() % 16,
                            "pass": cross["bitwise_equal"] and cross["all_finite"] and
                                    stable_old and stable_new and guard_ok and input_ok,
                        }
                        if ci == co == 1024 and mode == 2 and not args.no_timing:
                            row["timing"] = time_pair(before, ci, co, tile)
                            row["pass"] = row["pass"] and row["timing"]["post_timing_comparison"][
                                "bitwise_equal"]
                        report["cases"].append(row)
                        save()
                        print(json.dumps({k: v for k, v in row.items() if k != "timing"}), flush=True)
                        if "timing" in row:
                            print(json.dumps({"CI": ci, "CO": co, "tile": tile,
                                              **{k: v for k, v in row["timing"].items() if k != "blocks"}}),
                                  flush=True)
                        del old_storage, new_storage, old, new, initial_old, initial_new
                del w_storage, w_flat, w, before
        report["status"] = "PASS" if all(r["pass"] for r in report["cases"]) else "FAIL"
    except Exception as exc:
        report["status"] = "ERROR"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["source_sha256_after"] = {str(p.relative_to(ROOT)): sha(p) for p in files}
        report["source_unchanged"] = report["source_sha256_after"] == report["source_sha256"]
        if report["status"] == "PASS" and not report["source_unchanged"]:
            report["status"] = "FAIL"
        save()
    print(json.dumps({"status": report["status"], "cases": len(report["cases"]),
                      "output": str(output)}), flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
