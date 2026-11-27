"""V7 CPP dispatch regression: flags off/on, real references and guard fallback.

The parent starts two sequential GPU children, because CPP reads flags once.
Original exported HIP launchers remain independent references for mode 2.
No tensor snapshots or tracked applio-lab files are written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
APP = Path(os.environ.get("APPLIO_DIR", str(Path.home() / "DevSpace/applio-lab")))


def child(arm, output):
    # Import Torch only in one active child at a time.
    import ctypes
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(APP))
    sys.path.insert(0, str(ROOT / "src"))
    from bench_v7_actual_conv import production_direction
    import applio_hip_cpp as C
    import applio_hip_hook as H

    enabled = arm == "on"
    expected = "1" if enabled else "0"
    assert os.environ["APPLIO_HIP_IMPLICIT"] == expected
    assert os.environ["APPLIO_HIP_DW_MULTIR"] == expected
    H._load_v08_v10_tables()
    lib = H._get_lib()
    vp, ci = ctypes.c_void_p, ctypes.c_int
    lib.rdna2_bias_grad_bcl_launch.argtypes = [vp, vp, ci, ci, ci, vp]
    lib.rdna2_bias_grad_bcl_launch.restype = ci
    stream = vp(torch.cuda.current_stream().cuda_stream)
    torch.manual_seed(762770)

    rows = []
    report = {
        "schema": "v7_cpp_dispatch_child", "arm": arm,
        "flags": {k: os.environ[k] for k in
                  ("APPLIO_HIP_IMPLICIT", "APPLIO_HIP_DW_MULTIR")},
        "hip_sha256": hashlib.sha256((ROOT / "src/librdna2_applio_full.so").read_bytes()).hexdigest(),
        "cpp_sha256": hashlib.sha256(Path(C.__file__).read_bytes()).hexdigest(),
        "hook_sha256": hashlib.sha256(Path(H.__file__).read_bytes()).hexdigest(),
        "rows": rows, "complete": False,
    }

    def save():
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")

    def error(value, reference):
        v, r = value.double(), reference.double()
        return float(((v-r).square().mean().sqrt() /
                      r.square().mean().sqrt().clamp_min(1e-12)).item())

    def compare(value, ref32, old, exact=False, production=None):
        assert value is not None
        finite = bool(torch.isfinite(value).all().item())
        e32, eold = error(value, ref32), error(value, old)
        equal = bool(torch.equal(value, old))
        result = {
            "finite": finite, "nrmse_fp32": e32, "nrmse_original_hip": eold,
            "equal_original_hip": equal, "exact_required": exact,
        }
        if production is not None:
            result["nrmse_production"] = error(value, production.reshape_as(value))
        result["pass"] = (
            finite and e32 <= 0.002 and eold <= 0.002 and
            (equal or not exact) and
            result.get("nrmse_production", 0.0) <= 0.002)
        return result

    # Verify the real selector retains all measured per-direction backends.
    measured_path = ROOT / "results/v7_actual_conv.json"
    measured = json.loads(measured_path.read_text())
    assert measured["complete"], "Production timing table is incomplete"
    retained = []
    for row in measured["rows"]:
        B, CI, CO, T, K, D, P = row["shape"]
        dirs = H._V08_BY_SHAPE.get(((B, CI, T), (CO, CI, K), D, P, 1))
        plan = H._select_conv1d_plan(B, CI, CO, T, K, 1, D, P, dirs)
        assert plan is not None
        direction = row["direction"]
        assert plan[direction] == row["production_backend"], (
            row["shape"], direction, row["production_backend"], plan)
        if row["production_backend"] in ("v08", "nat"):
            retained.append({
                "shape": row["shape"], "direction": direction,
                "backend": plan[direction],
            })
    # Native branches absent from the measured winner matrix remain native too.
    native_cases = [
        (8, 32, 32, 1024, 7, 1, 1, 3),
        (8, 1, 64, 12800, 4, 2, 1, 1),
    ]
    for B, CI, CO, T, K, S, D, P in native_cases:
        plan = H._select_conv1d_plan(B, CI, CO, T, K, S, D, P, None)
        assert plan["fwd"] == "nat" and plan["dx"] == "nat", plan
        retained.append({"shape": [B, CI, CO, T, K, S, D, P], "backend": "nat"})
    report["production_plan_retention"] = {
        "measured_table_sha256": hashlib.sha256(measured_path.read_bytes()).hexdigest(),
        "measured_rows_checked": len(measured["rows"]),
        "retained_v08_native": retained, "pass": True,
    }

    cases = []
    for channels, temporal in ((32, 12800), (64, 6400), (128, 3200)):
        for kernel in ((3,) if channels == 128 else (3, 7, 11)):
            for dilation in (1, 3, 5):
                cases.append({
                    "name": f"B8_C{channels}_K{kernel}_D{dilation}",
                    "shape": (8, channels, channels, temporal, kernel, dilation),
                    "guard": False,
                })
    # Each guard case must use exactly the original mode-2 implementation.
    for name, shape in [
        ("batch4_c32_dw", (4, 32, 32, 12800, 7, 1)),
        ("batch6_c32_dw", (6, 32, 32, 12800, 11, 5)),
        ("batch6_c64_implicit", (6, 64, 64, 6400, 3, 3)),
        ("batch4_c128_implicit", (4, 128, 128, 3200, 3, 5)),
        ("odd_length_guard", (8, 32, 32, 12801, 7, 1)),
        ("dilation_guard", (8, 32, 32, 12800, 7, 2)),
        ("kernel_guard", (8, 64, 64, 6400, 5, 1)),
        ("channel_guard", (8, 32, 64, 12800, 7, 1)),
    ]:
        cases.append({"name": name, "shape": shape, "guard": True})

    def checked(rc, name):
        if rc:
            raise RuntimeError(f"{name} returned {rc}")

    for case in cases:
        B, CI, CO, T, K, D = case["shape"]
        P = D * (K-1) // 2
        x = torch.randn(B, CI, T, device="cuda", dtype=torch.float16)
        w = torch.randn(CO, CI, K, device="cuda", dtype=torch.float16)
        bias = torch.randn(CO, device="cuda", dtype=torch.float16)
        dy = torch.randn(B, CO, T, device="cuda", dtype=torch.float16)
        dirs = H._V08_BY_SHAPE.get((tuple(x.shape), tuple(w.shape), D, P, 1))
        plan = H._select_conv1d_plan(B, CI, CO, T, K, 1, D, P, dirs)
        split = (8 if K == 3 else 4) if CI == CO == 32 else (
            2 if CI == CO == 128 and K in (7, 11) else 4)
        part = torch.empty((B*split, CO, CI, K), device="cuda", dtype=torch.float32)
        old_y = torch.empty((B, CO, T), device="cuda", dtype=torch.float16)
        old_dx, old_dw = torch.empty_like(x), torch.empty_like(w)
        old_db = torch.empty_like(bias)
        reference_y = F.conv1d(x.float(), w.float(), padding=P, dilation=D)
        ref_dx, ref_dw, _ = torch.ops.aten.convolution_backward.default(
            dy.float(), x.float(), w.float(), None,
            [1], [P], [D], False, [0], 1, [True, True, False])
        ref_db = dy.float().sum((0, 2))
        checked(lib.rdna2_conv1d_dx_launch(
            dy.data_ptr(), w.data_ptr(), old_dx.data_ptr(),
            B, CI, CO, T, T, K, 1, D, P, 1, stream), "original dx")
        checked(lib.rdna2_conv1d_dw_launch(
            x.data_ptr(), dy.data_ptr(), part.data_ptr(), old_dw.data_ptr(),
            B, CI, CO, T, T, K, 1, D, P, 1, split, stream), "original dw")
        checked(lib.rdna2_bias_grad_bcl_launch(
            dy.data_ptr(), old_db.data_ptr(), B, CO, T, stream), "original db")
        exact_all = not enabled or case["guard"]
        # Only C32 K7/K11 can change dW under the integration contract.
        exact_dw = exact_all or not (B == 8 and CI == CO == 32 and
                                     T == 12800 and K in (7, 11) and D in (1, 3, 5))
        row = {"name": case["name"], "shape": [B, CI, CO, T, K, D, P],
               "guard_fallback": case["guard"], "plan": plan, "fwd": [], "bwd": []}
        for with_bias in (False, True):
            b = bias if with_bias else None
            checked(lib.rdna2_conv1d_fwd_launch(
                x.data_ptr(), w.data_ptr(), b.data_ptr() if b is not None else None,
                old_y.data_ptr(), B, CI, CO, T, T, K, 1, D, P, 1,
                int(with_bias), stream), "original fwd")
            y = C.c1d_fwd(x, w, b, 1, D, P, 2)
            ref_y = reference_y + bias.float().view(1, -1, 1) if with_bias else reference_y
            production = None
            if plan is not None:
                production = production_direction("fwd", plan, dirs, x, w, b, dy, D, P)
            result = compare(y, ref_y, old_y, exact=exact_all, production=production)
            result["bias"] = with_bias
            row["fwd"].append(result)

        prod_dx = production_direction("dx", plan, dirs, x, w, bias, dy, D, P) if plan else None
        masks = [(True, True, True)]
        if case["name"] in ("B8_C32_K7_D1", "B8_C64_K3_D1",
                            "B8_C128_K3_D1", "batch4_c32_dw"):
            masks += [(True, False, False), (False, True, False),
                      (False, False, True), (False, False, False)]
        for need_x, need_w, need_b in masks:
            dx, dw, db = C.c1d_bwd(
                x, w, dy, 1, D, P, 2 if need_x else 0,
                2 if need_w else 0, need_b, split)
            result = {"needs": [need_x, need_w, need_b]}
            if need_x:
                result["dx"] = compare(dx, ref_dx, old_dx, exact_all, prod_dx)
            else:
                assert dx is None, "unrequested dx was materialized"
            if need_w:
                result["dw"] = compare(dw, ref_dw, old_dw, exact_dw)
            else:
                assert dw is None, "unrequested dw was materialized"
            if need_b:
                result["db"] = compare(db, ref_db, old_db, True)
            else:
                assert db is None, "unrequested db was materialized"
            result["pass"] = all(
                result[k]["pass"] for k in ("dx", "dw", "db") if k in result)
            row["bwd"].append(result)
        row["pass"] = all(v["pass"] for v in row["fwd"] + row["bwd"])
        rows.append(row)
        save()
        print(f"{arm}: {case['name']} pass={row['pass']}", flush=True)
        if not row["pass"]:
            raise AssertionError(row)
        del x, w, bias, dy, part, old_y, old_dx, old_dw, old_db
        del reference_y, ref_dx, ref_dw, ref_db, prod_dx, production, y, dx, dw, db

    # Mode 1 must be unaffected by both flags. Compare compact tensor hashes
    # across the two child processes and FP32 accuracy in each child.
    torch.manual_seed(762771)
    x = torch.randn(8, 128, 3200, device="cuda", dtype=torch.float16)
    w = torch.randn(128, 128, 7, device="cuda", dtype=torch.float16)
    bias = torch.randn(128, device="cuda", dtype=torch.float16)
    dy = torch.randn_like(x)
    y = C.c1d_fwd(x, w, bias, 1, 1, 3, 1)
    dx, dw, db = C.c1d_bwd(x, w, dy, 1, 1, 3, 1, 1, True, 2)
    yr = F.conv1d(x.float(), w.float(), bias.float(), padding=3)
    xr, wr, _ = torch.ops.aten.convolution_backward.default(
        dy.float(), x.float(), w.float(), None,
        [1], [3], [1], False, [0], 1, [True, True, False])
    br = dy.float().sum((0, 2))
    mode1 = {}
    for key, value, ref in (("fwd", y, yr), ("dx", dx, xr), ("dw", dw, wr), ("db", db, br)):
        e = error(value, ref)
        assert e <= 0.002, (key, e)
        mode1[key] = {
            "nrmse_fp32": e,
            "sha256": hashlib.sha256(value.cpu().numpy().tobytes()).hexdigest(),
        }
    report["mode1"] = mode1
    changes = {
        "fwd": sum(not v["equal_original_hip"] for r in rows if not r["guard_fallback"]
                   for v in r["fwd"]),
        "dx": sum(not v["dx"]["equal_original_hip"] for r in rows if not r["guard_fallback"]
                  for v in r["bwd"] if "dx" in v),
        "dw": sum(not v["dw"]["equal_original_hip"] for r in rows if not r["guard_fallback"]
                  for v in r["bwd"] if "dw" in v),
    }
    report["eligible_outputs_changed_from_original"] = changes
    # Output equality is valid: measured implicit fwd/dX can be bit-exact.
    # These counts are informational, not proof of which kernel executed.
    report["complete"] = True
    report["pass"] = all(row["pass"] for row in rows)
    save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--arm", choices=["off", "on"])
    ap.add_argument("--output", default="results/v7_dispatch_verification.json")
    args = ap.parse_args()
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    if args.child:
        assert args.arm is not None
        child(args.arm, output)
        return

    outputs = {}
    for arm, value in (("off", "0"), ("on", "1")):
        target = output.with_name(output.stem + "_" + arm + ".json")
        env = os.environ.copy()
        env.update({
            "APPLIO_HIP_IMPLICIT": value, "APPLIO_HIP_DW_MULTIR": value,
            "MIOPEN_FIND_MODE": "FAST",
            "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1": "0",
            "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53": "0",
        })
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--child", "--arm", arm,
             "--output", str(target)], cwd=ROOT, env=env, check=True)
        outputs[arm] = json.loads(target.read_text())
    assert all(r["complete"] and r["pass"] for r in outputs.values())
    assert outputs["off"]["cpp_sha256"] == outputs["on"]["cpp_sha256"]
    assert outputs["off"]["hip_sha256"] == outputs["on"]["hip_sha256"]
    assert all(outputs["off"]["mode1"][k]["sha256"] == outputs["on"]["mode1"][k]["sha256"]
               for k in ("fwd", "dx", "dw", "db")), "mode1 changed under V7 flags"
    report = {
        "schema": "v7_cpp_dispatch_verification",
        "complete": True, "pass": True, "mode1_flag_invariant": True,
        "children": {
            arm: {
                "path": str(output.with_name(output.stem + "_" + arm + ".json")),
                "cases": len(r["rows"]),
                "needs_masks": sum(len(v["bwd"]) for v in r["rows"]),
                "production_retention_pass": r["production_plan_retention"]["pass"],
            } for arm, r in outputs.items()
        },
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
