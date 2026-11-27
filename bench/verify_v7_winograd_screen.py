"""Numerical-only F(m,5) Winograd screen for actual Applio MPD shapes.

This is a PyTorch tensor prototype, not a HIP kernel or a speed benchmark.
Numerical threshold failures are valid screening results and do not change the
exit status. No source hook or tuned-solution CSV is imported or installed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def coefficients(kind):
    if kind == "standard":
        bt = [
            [4, 0, -5, 0, 1, 0],
            [0, -4, -4, 1, 1, 0],
            [0, 4, -4, -1, 1, 0],
            [0, -2, -1, 2, 1, 0],
            [0, 2, -1, -2, 1, 0],
            [0, 4, 0, -5, 0, 1],
        ]
        g = [
            [1/4, 0, 0, 0, 0],
            [-1/6, -1/6, -1/6, -1/6, -1/6],
            [-1/6, 1/6, -1/6, 1/6, -1/6],
            [1/24, 1/12, 1/6, 1/3, 2/3],
            [1/24, -1/12, 1/6, -1/3, 2/3],
            [0, 0, 0, 0, 1],
        ]
        at = [[1, 1, 1, 1, 1, 0], [0, 1, -1, 2, -2, 1]]
        return bt, g, at
    if kind == "balanced":
        a, b = 1/math.sqrt(2), math.sqrt(2)
        points, tile_size = [0.0, a, -a, b, -b], 2
    elif kind == "tile4":
        points, tile_size = [0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0], 4
    else:
        raise ValueError(kind)

    def poly(roots):
        result = [1.0]
        for p in roots:
            new = [0.0]*(len(result)+1)
            for i, value in enumerate(result):
                new[i] -= p*value
                new[i+1] += value
            result = new
        return result

    bt, g = [], []
    for i, p in enumerate(points):
        other = [q for j, q in enumerate(points) if i != j]
        bt.append(poly(other) + [0.0])
        denominator = math.prod(p-q for q in other)
        g.append([p**r/denominator for r in range(5)])
    bt.append(poly(points))
    g.append([0, 0, 0, 0, 1])
    at = [[p**j for p in points] + [float(j == tile_size-1)]
          for j in range(tile_size)]
    return bt, g, at


def stage_ranges(**values):
    result = {}
    for name, value in values.items():
        finite = bool(torch.isfinite(value).all().item())
        maximum = float(value.detach().abs().amax().item())
        result[name] = {
            "dtype": str(value.dtype), "all_finite": finite,
            "max_abs": maximum if math.isfinite(maximum) else None,
        }
    return result


def input_tiles(x, bt, tile_size):
    """V[r, ci, flattened(b, output_tile, q)] = BT @ padded input tiles."""
    b, ci, h, q = x.shape
    alpha = tile_size+4
    tiles = (h+tile_size-1)//tile_size
    tail = (-h) % tile_size
    assert bt.shape == (alpha, alpha)
    padded = F.pad(x.float(), (0, 0, 2, 2+tail))
    d = padded.unfold(2, alpha, tile_size)
    assert d.shape == (b, ci, tiles, q, alpha)
    d = d.permute(4, 1, 0, 2, 3).reshape(alpha, ci, b*tiles*q)
    return torch.einsum("ij,jcl->icl", bt, d).contiguous()


def winograd_forward(x, w, bias, matrices, mode):
    bt, g, at = matrices
    b, _, h, q = x.shape
    co = w.shape[0]
    tile_size = at.shape[0]
    tiles = (h+tile_size-1)//tile_size
    u32 = torch.einsum("rk,ock->roc", g, w[..., 0].float()).contiguous()
    v32 = input_tiles(x, bt, tile_size)
    dtype = torch.float16 if mode == "half" else torch.float32
    u, v = u32.to(dtype), v32.to(dtype)
    product = torch.bmm(u, v)
    # Half GEMM has Half output; convert that rounded result back to FP32
    # before AT. Float32 control keeps U, V, product and final output FP32.
    y_tiles = torch.einsum("ar,rol->aol", at, product.float())
    y = y_tiles.reshape(tile_size, co, b, tiles, q).permute(2, 1, 3, 0, 4)
    y = y.reshape(b, co, tile_size*tiles, q)[:, :, :h, :].contiguous()
    y = y.to(dtype)
    # Preserve existing Conv Half output -> separate Half bias-add rounding.
    if bias is not None:
        y = y + bias.to(dtype).view(1, co, 1, 1)
    return y, stage_ranges(u=u, v=v, product=product, output=y)


def winograd_dw(x, dy, matrices, mode):
    bt, g, at = matrices
    b, ci, h, q = x.shape
    co = dy.shape[1]
    tile_size = at.shape[0]
    tiles = (h+tile_size-1)//tile_size
    v32 = input_tiles(x, bt, tile_size)
    padded_dy = F.pad(dy.float(), (0, 0, 0, (-h) % tile_size))
    dy_tiles = padded_dy.reshape(b, co, tiles, tile_size, q)
    dy_tiles = dy_tiles.permute(3, 1, 0, 2, 4).reshape(tile_size, co, b*tiles*q)
    z32 = torch.einsum("ra,aol->rol", at.t(), dy_tiles).contiguous()
    dtype = torch.float16 if mode == "half" else torch.float32
    z, v = z32.to(dtype), v32.to(dtype)
    # One complete batch/tile/q reduction per transform coordinate. There is
    # no per-sample Half partial gradient followed by a separate batch sum.
    du = torch.bmm(z, v.transpose(1, 2))
    dw = torch.einsum("kr,roc->ock", g.t(), du.float()).unsqueeze(-1).contiguous()
    dw = dw.to(dtype)
    return dw, stage_ranges(z=z, v=v, du=du, output=dw)


def metrics(actual, reference, limit, intermediate):
    output_finite = bool(torch.isfinite(actual).all().item())
    reference_finite = bool(torch.isfinite(reference).all().item())
    stages_finite = all(row["all_finite"] for row in intermediate.values())
    error = maximum = rms = None
    if output_finite and reference_finite:
        a, r = actual.double(), reference.double()
        rms = float(r.square().mean().sqrt().item())
        error = float(((a-r).square().mean().sqrt() / (rms+1e-30)).item())
        maximum = float((a-r).abs().amax().item())
    passed = bool(
        stages_finite and output_finite and reference_finite and
        error is not None and math.isfinite(error) and error <= limit
    )
    return {
        "nrmse": error if error is None or math.isfinite(error) else None,
        "nrmse_limit": limit, "pass": passed, "max_abs_error": maximum,
        "reference_rms": rms, "output_dtype": str(actual.dtype),
        "output_finite": output_finite, "reference_finite": reference_finite,
        "all_intermediates_finite": stages_finite,
        "intermediates": intermediate,
    }


def fp32_references(x, w, bias, dy):
    # Use the original native functional Conv, with no imported Applio hook.
    assert F.conv2d is torch.conv2d, "Native F.conv2d reference was patched"
    with torch.enable_grad():
        wf = w.float().detach().requires_grad_(True)
        fwd = F.conv2d(x.float(), wf, bias.float(), stride=1, padding=(2, 0))
        dw, = torch.autograd.grad(fwd, wf, dy.float())
    reversed_w = w.transpose(0, 1).flip(2).contiguous()
    dx = F.conv2d(dy.float(), reversed_w.float(), stride=1, padding=(2, 0))
    return {"fwd": fwd.detach(), "dx": dx.detach(), "dw": dw.detach()}, reversed_w


def save(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--periods", default="2,7,37")
    ap.add_argument("--modes", default="float32,half",
                    help="float32 control and/or half transformed GEMM")
    ap.add_argument("--transforms", default="standard",
                    help="standard, balanced (tile2), and/or tile4 (points 0,+/-0.5,+/-1,+/-2,infinity)")
    ap.add_argument("--patterns", default="zero,random")
    ap.add_argument("--seed", type=int, default=270711)
    ap.add_argument("--output", default="results/v7_winograd_screen.json")
    args = ap.parse_args()
    periods = list(map(int, args.periods.split(",")))
    modes, transforms, patterns = (getattr(args, k).split(",") for k in ("modes", "transforms", "patterns"))
    if not periods or not set(periods) <= {2, 3, 5, 7, 11, 17, 23, 37}:
        raise ValueError("Expected actual MPD periods")
    if not set(modes) <= {"float32", "half"} or not modes:
        raise ValueError("Invalid modes")
    if not set(transforms) <= {"standard", "balanced", "tile4"} or not transforms:
        raise ValueError("Invalid transforms")
    if not set(patterns) <= {"zero", "random"} or not patterns:
        raise ValueError("Invalid patterns")
    for name in list(os.environ):
        if name.startswith("PYTORCH_TUNABLEOP_"):
            os.environ.pop(name)
    os.environ.pop("APPLIO_HIP_TUNABLE_CSV", None)
    os.environ.update({
        "PYTORCH_TUNABLEOP_ENABLED": "0",
        "PYTORCH_TUNABLEOP_TUNING": "0",
        "PYTORCH_TUNABLEOP_RECORD_UNTUNED": "0",
        "PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED": "0",
        "PYTORCH_TUNABLEOP_ROCBLAS_ENABLED": "1",
        "APPLIO_DIRECT_HIP": "0",
    })
    global torch, F
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    out = (ROOT / args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "applio_v7_winograd_fm_5_numerical_screen",
        "torch": torch.__version__, "hip": torch.version.hip,
        "device": torch.cuda.get_device_name(0), "seed": args.seed,
        "batch_size": 8, "ci": 1024, "co": 1024, "kernel": [5, 1],
        "stride": [1, 1], "padding": [2, 0],
        "height_definition": "ceil(12800 / (81 * period))",
        "performance_measurement": False,
        "implementation": "PyTorch tensor prototype; no HIP performance claim",
        "reference": "unpatched native F.conv2d in FP32; dX uses transposed/flipped weights, dW uses native full-batch autograd",
        "float32_control": "FP32 input/filter transforms, GEMM, output transform and bias; FP32 final output",
        "half_path": "FP32 transforms -> Half U/V -> FP32-accumulating bmm with Half output -> FP32 AT -> Half output -> separate Half bias add",
        "half_dw_path": "FP32 Z=AT.T*dy_tiles and V=BT*x_tiles -> Half Z/V -> full-batch/tile/q bmm with Half dU output -> FP32 G.T*dU -> Half dW",
        "half_dw_extra_rounding": "Z, V and transformed dU are rounded to Half before the final filter-gradient transform",
        "allow_tf32": False, "allow_fp16_reduced_precision_reduction": False,
        "thresholds": {"float32": 1e-5, "half": 0.002},
        "coefficients": {name: dict(zip(("BT", "G", "AT"), coefficients(name))) for name in transforms},
        "cases": [],
    }
    save(out, report)
    with torch.no_grad():
        for q in periods:
            h = (12800+81*q-1)//(81*q)
            shape, weight_shape = (8, 1024, h, q), (1024, 1024, 5, 1)
            for pattern in patterns:
                seed = args.seed + q
                torch.manual_seed(seed)
                if pattern == "zero":
                    x = torch.zeros(shape, device="cuda", dtype=torch.float16)
                    w = torch.zeros(weight_shape, device="cuda", dtype=torch.float16)
                    dy = torch.zeros_like(x)
                    bias = torch.zeros(1024, device="cuda", dtype=torch.float16)
                else:
                    x = torch.randn(shape, device="cuda", dtype=torch.float32).half()
                    w = torch.randn(weight_shape, device="cuda", dtype=torch.float32).half()
                    dy = torch.randn(shape, device="cuda", dtype=torch.float32).half()
                    bias = torch.randn(1024, device="cuda", dtype=torch.float32).half()
                inputs_finite = all(bool(torch.isfinite(t).all().item()) for t in (x, w, dy, bias))
                refs, reversed_w = fp32_references(x, w, bias, dy)
                for name in transforms:
                    matrices = [torch.tensor(c, device="cuda", dtype=torch.float32) for c in coefficients(name)]
                    tile_size = matrices[2].shape[0]
                    for mode in modes:
                        limit = report["thresholds"][mode]
                        row = {
                            "period": q, "height": h, "tile_size": tile_size,
                            "transform_size": tile_size+4,
                            "tiles": (h+tile_size-1)//tile_size,
                            "tail_zero_count": (-h) % tile_size,
                            "input_shape": list(shape), "weight_shape": list(weight_shape),
                            "odd_height_zero_tail": bool(h % 2), "pattern": pattern,
                            "seed": seed, "transform": name, "mode": mode,
                            "inputs_finite": inputs_finite,
                        }
                        y, stats = winograd_forward(x, w, bias, matrices, mode)
                        row["fwd"] = metrics(y, refs["fwd"], limit, stats)
                        del y
                        dx, stats = winograd_forward(dy, reversed_w, None, matrices, mode)
                        row["dx"] = metrics(dx, refs["dx"], limit, stats)
                        del dx
                        dw, stats = winograd_dw(x, dy, matrices, mode)
                        row["dw"] = metrics(dw, refs["dw"], limit, stats)
                        del dw
                        row["pass"] = inputs_finite and all(row[k]["pass"] for k in ("fwd", "dx", "dw"))
                        report["cases"].append(row)
                        save(out, report)
                        print(json.dumps({
                            "period": q, "height": h, "pattern": pattern,
                            "transform": name, "mode": mode,
                            "nrmse": {k: row[k]["nrmse"] for k in ("fwd", "dx", "dw")},
                            "pass": {k: row[k]["pass"] for k in ("fwd", "dx", "dw")},
                        }), flush=True)
                del x, w, dy, bias, refs, reversed_w
    report["completed"] = True
    report["all_numerical_checks_pass"] = all(row["pass"] for row in report["cases"])
    report["failed_checks"] = [
        {"period": row["period"], "pattern": row["pattern"], "transform": row["transform"],
         "mode": row["mode"], "direction": direction, "nrmse": row[direction]["nrmse"],
         "limit": row[direction]["nrmse_limit"]}
        for row in report["cases"] for direction in ("fwd", "dx", "dw")
        if not row[direction]["pass"]
    ]
    save(out, report)
    print(json.dumps({"output": str(out), "completed": True,
                      "all_numerical_checks_pass": report["all_numerical_checks_pass"],
                      "failed_checks": report["failed_checks"],
                      "performance_claim": None}), flush=True)
    # Numeric failures answer the screening question; only runtime errors fail.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
