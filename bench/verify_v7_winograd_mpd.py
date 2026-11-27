"""Numerical-only balanced Winograd screening at the existing whole-MPD gate.

Process-local replacement of the last 1024->1024 S1 BGEMM directions only.
No production hook modification, HIP implementation, or performance claim.
The established Python autograd boundary is used (CPP_AUTOGRAD=0), preserving
separate Conv Half gradients -> FP32 master gradients and real/fake summation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

os.environ["APPLIO_HIP_CPP_AUTOGRAD"] = "0"
os.environ.setdefault("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1", "0")
os.environ.setdefault("MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53", "0")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import verify_v62_ops as V
import verify_v7_winograd_screen as W
import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transform", choices=("standard", "balanced", "tile4"), default="balanced")
    ap.add_argument("--output", default="results/v7_winograd_mpd.json")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    V.install_gemm_tuning(ROOT / "results")
    W.torch, W.F = torch, V.F
    W.stage_ranges = lambda **values: {}
    matrices = tuple(torch.tensor(m, device="cuda", dtype=torch.float32)
                     for m in W.coefficients(args.transform))
    original_fwd, original_bwd = V.C.c2d_fwd, V.C.c2d_bwd
    hits = {"fwd": 0, "dx": 0, "dw": 0}

    def eligible(x, w, stride, padding):
        return (x.dtype == torch.float16 and w.dtype == torch.float16
                and x.ndim == 4 and tuple(w.shape) == (1024, 1024, 5, 1)
                and x.shape[0] == 8 and stride == 1 and padding == 2)

    def fwd(x, w, bias, stride, padding, mode):
        if mode != 1 or not eligible(x, w, stride, padding):
            return original_fwd(x, w, bias, stride, padding, mode)
        hits["fwd"] += 1
        with torch.amp.autocast("cuda", enabled=False):
            return W.winograd_forward(x, w, bias, matrices, "half")[0]

    def bwd(x, w, dy, stride, padding, dx_mode, dw_mode, need_db, split_t):
        if not eligible(x, w, stride, padding):
            return original_bwd(x, w, dy, stride, padding, dx_mode, dw_mode, need_db, split_t)
        replace_dx, replace_dw = dx_mode == 1, dw_mode == 1
        values = list(original_bwd(x, w, dy, stride, padding,
                                  0 if replace_dx else dx_mode,
                                  0 if replace_dw else dw_mode, need_db, split_t))
        with torch.amp.autocast("cuda", enabled=False):
            if replace_dx:
                hits["dx"] += 1
                flipped = w.transpose(0, 1).flip(2).contiguous()
                values[0] = W.winograd_forward(dy, flipped, None, matrices, "half")[0]
            if replace_dw:
                hits["dw"] += 1
                values[1] = W.winograd_dw(x, dy, matrices, "half")[0]
        return tuple(values)

    report = {
        "schema": "v7_winograd_full_mpd_numerical_screen",
        "transform": args.transform, "device": torch.cuda.get_device_name(),
        "production_changes": False, "performance_measurement": False,
        "scope": "Only existing last-layer 1024 S1 BGEMM calls; native directions unchanged",
        "mpd_dstep_limit_unchanged": 0.0007,
        "cpp_autograd_disabled_for_process_local_interception": True,
        "source_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(W.__file__), Path(V.__file__))
        },
    }
    V.C.c2d_fwd, V.C.c2d_bwd = fwd, bwd
    try:
        report["mpd_and_linear1"] = V.verify_mpd_and_linear1()
        report["gate_pass"] = True
    except AssertionError as exc:
        report["gate_pass"] = False
        report["failure"] = str(exc)
        match = re.search(r"gradient NRMSE ([^ ]+) exceeds", str(exc))
        if match:
            raw = float(match.group(1))
            report["dstep_nrmse"] = raw if raw == raw else None
    finally:
        V.C.c2d_fwd, V.C.c2d_bwd = original_fwd, original_bwd
        report["intercepted_calls"] = hits
        report["gemm_tuning"] = V.tuning_state()
        output = ROOT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    assert all(v > 0 for v in hits.values()), hits
    print(json.dumps({"output": str(output), "gate_pass": report["gate_pass"],
                      "failure": report.get("failure"), "intercepted_calls": hits}, indent=2))
    # A negative precision result is a completed screen, not a runtime failure.


if __name__ == "__main__":
    main()
