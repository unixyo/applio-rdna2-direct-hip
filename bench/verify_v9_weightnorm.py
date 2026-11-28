#!/usr/bin/env python3
"""Bitwise v8 parity and full forward/backward ABBA for v9 WeightNorm batching."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

from v9_harness_common import finite_raw_bit_equal, raw_bit_cpu_selfcheck

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default=str(ROOT / "results/v9_weightnorm_verification.json"))
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()
    out = Path(args.output).resolve()
    assert out.is_relative_to(ROOT)
    out.parent.mkdir(parents=True, exist_ok=True)
    vram = int(Path("/sys/class/drm/card1/device/mem_info_vram_used").read_text())
    if vram >= 100 * 1024**2:
        raise RuntimeError(f"GPU already occupied: {vram} bytes")
    os.environ.update({
        "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1": "0",
        "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53": "0",
        "MIOPEN_FIND_MODE": "FAST", "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "APPLIO_DIRECT_HIP": "0",
        "APPLIO_HIP_V9": "0", "APPLIO_HIP_WN_ALL": "1",
        "APPLIO_HIP_CAST_FUSED": "1",
    })
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SRC))
    import torch
    import applio_hip_cpp as C
    import applio_cast_fusion as CF
    import v9_weightnorm as W
    torch.set_num_threads(1)
    torch.manual_seed(9003)

    same = finite_raw_bit_equal
    cpu_raw_bit_check = raw_bit_cpu_selfcheck()

    shapes = [(17, 5), (32, 256), (33, 257), (64, 768), (128, 1792),
              (128, 2816), (512, 4096), (1024, 5120), (16, 6144)]
    vs = [torch.randn(shape, device="cuda", dtype=torch.float32) for shape in shapes]
    # A contiguous unaligned view exercises v8's exact general fallback.
    vs.append(torch.randn(32 * 768 + 1, device="cuda")[1:].view(32, 768))
    vs.append(torch.zeros(16, 17, device="cuda"))
    gs = [torch.randn(v.size(0), 1, device="cuda") for v in vs]
    gws = [torch.randn_like(v) for v in vs]
    old = [C.v8_weight_norm_shadow(v, g) for v, g in zip(vs, gs)]
    ws, hs, ns = C.v9_weightnorm_forward(vs, gs, [False] * len(vs), True)
    parity = [{"shape": list(v.shape), "aligned": v.data_ptr() % 16 == 0,
               "w_equal": same(w, o[0]), "half_equal": same(h, o[1]), "norm_equal": same(n, o[2])}
              for v, w, h, n, o in zip(vs, ws, hs, ns, old)]
    all_equal = all(all(r[k] for k in ("w_equal", "half_equal", "norm_equal")) for r in parity)
    bwd_rows = []
    for nv, ng in ((True, True), (True, False), (False, True)):
        a = [C.v8_weight_norm_bwd(gw, v, g, n, nv, ng)
             for gw, v, g, n in zip(gws, vs, gs, ns)]
        bvs, bgs = C.v9_weightnorm_backward(gws, vs, gs, ns,
                                          [nv] * len(vs), [ng] * len(vs))
        ok = all(same(av, bv) and same(ag, bg) for (av, ag), bv, bg in zip(a, bvs, bgs))
        bwd_rows.append({"need_v": nv, "need_g": ng, "bitwise": ok})
        all_equal &= ok
    # Undefined grad outputs and individually frozen parameters preserve None.
    nv = [i % 3 != 0 for i in range(len(vs))]
    ng = [i % 3 != 1 for i in range(len(vs))]
    mixed = [None if i % 4 == 0 else gw for i, gw in enumerate(gws)]
    bvs, bgs = C.v9_weightnorm_backward(mixed, vs, gs, ns, nv, ng)
    unused_ok = all((bvs[i] is None if mixed[i] is None or not nv[i] else bvs[i] is not None)
                    and (bgs[i] is None if mixed[i] is None or not ng[i] else bgs[i] is not None)
                    for i in range(len(vs)))
    # Half-only output must be initialized; unsupported rows return full FP32.
    hws, hhs, _ = C.v9_weightnorm_forward(vs, gs, [True] * len(vs), False)
    half_only_ok = all(finite_raw_bit_equal(hh, old_i[1]) and torch.isfinite(hw).all().item()
                       for hw, hh, old_i in zip(hws, hhs, old))
    repeat_ok = True
    refs = ([x.clone() for x in ws], [x.clone() for x in hs])
    rbv, rbg = C.v9_weightnorm_backward(gws, vs, gs, ns,
                                      [True] * len(vs), [True] * len(vs))
    bref = [x.clone() for x in rbv + rbg]
    for _ in range(15):
        rw, rh, rn = C.v9_weightnorm_forward(vs, gs, [False] * len(vs), True)
        repeat_ok &= all(finite_raw_bit_equal(a, b) for a, b in zip(refs[0] + refs[1], rw + rh))
        rbv, rbg = C.v9_weightnorm_backward(gws, vs, gs, rn,
                                          [True] * len(vs), [True] * len(vs))
        repeat_ok &= all(finite_raw_bit_equal(a, b) for a, b in zip(bref, rbv + rbg))
    # Cross the 32-descriptor host flush boundary without large allocations.
    tiny_v = [torch.randn(4, 5, device="cuda") for _ in range(35)]
    tiny_g = [torch.randn(4, 1, device="cuda") for _ in tiny_v]
    tw, th, tn = C.v9_weightnorm_forward(tiny_v, tiny_g, [False] * len(tiny_v), True)
    multi_batch_ok = all(finite_raw_bit_equal(w, C.v8_weight_norm_shadow(v, g)[0])
                         for v, g, w in zip(tiny_v, tiny_g, tw))
    all_equal &= multi_batch_ok

    # Multi-output autograd, real/fake calls, and v/g partial freezing.
    autograd_rows = []
    for freeze in ("none", "v", "g", "mixed"):
        base_v = [torch.randn(8, 8, 3, device="cuda") for _ in range(3)]
        base_g = [torch.randn(8, 1, 1, device="cuda") for _ in range(3)]
        va = [v.clone().requires_grad_(freeze != "v" and not (freeze == "mixed" and i in (0, 2)))
              for i, v in enumerate(base_v)]
        ga = [g.clone().requires_grad_(freeze != "g" and not (freeze == "mixed" and i in (1, 2)))
              for i, g in enumerate(base_g)]
        vb = [v.detach().clone().requires_grad_(v.requires_grad) for v in va]
        gb = [g.detach().clone().requires_grad_(g.requires_grad) for g in ga]
        xr = torch.randn(2, 8, 64, device="cuda")
        xf = torch.randn_like(xr)
        coefficient = torch.randn(2, 8, 64, device="cuda")
        def loss(vv, gg, batch):
            weights = W.batch_weight_norm(vv, gg) if batch else [
                CF.weight_norm_shadow(v, g) for v, g in zip(vv, gg)]
            terms = []
            for weight in weights:
                shadow = CF._shadow(weight)
                yr = C.v7_conv_autograd(xr, weight, None, shadow,
                                        [1, 1, 1, 1, 1, 1, 1, 1, 1], True)
                yf = C.v7_conv_autograd(xf, weight, None, shadow,
                                        [1, 1, 1, 1, 1, 1, 1, 1, 1], True)
                terms.append(((yr.float() + yf.float()) * coefficient).sum())
            return sum(terms)
        la = loss(va, ga, False)
        la.backward()
        lb = loss(vb, gb, True)
        lb.backward()
        ok = same(la, lb) and all(same(a.grad, b.grad) for a, b in zip(va + ga, vb + gb))
        autograd_rows.append({"freeze": freeze, "loss_equal": same(la, lb), "gradient_equal": ok})
        all_equal &= ok

    # Full-operator ABBA: include allocations, descriptors, API/launch overhead.
    def baseline():
        current = [C.v8_weight_norm_shadow(v, g) for v, g in zip(vs, gs)]
        return [C.v8_weight_norm_bwd(gw, v, g, n, True, True)
                for gw, v, g, (_, _, n) in zip(gws, vs, gs, current)]
    def batched():
        _, _, normals = C.v9_weightnorm_forward(vs, gs, [False] * len(vs), True)
        return C.v9_weightnorm_backward(gws, vs, gs, normals,
                                       [True] * len(vs), [True] * len(vs))
    for _ in range(8):
        baseline()
        batched()
    samples = {"A": [], "B": []}
    for rnd in range(args.rounds):
        for label in "ABBA" if rnd % 2 == 0 else "BAAB":
            fn = baseline if label == "A" else batched
            begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            begin.record()
            for _ in range(args.iters):
                fn()
            end.record()
            end.synchronize()
            samples[label].append({"gpu_ms": begin.elapsed_time(end) / args.iters,
                                   "wall_ms": (time.perf_counter() - t0) * 1000 / args.iters})
    am = statistics.median(v["wall_ms"] for v in samples["A"])
    bm = statistics.median(v["wall_ms"] for v in samples["B"])
    paths = [SRC / "librdna2_applio_full.so", *sorted(SRC.glob("applio_hip_cpp*.so")),
             SRC / "v9_weightnorm.hip", SRC / "v9_weightnorm_cpp.h",
             SRC / "v9_weightnorm.py", Path(__file__).resolve(),
             ROOT / "bench/v9_harness_common.py"]
    report = {"pre_vram_bytes": vram, "forward": parity, "backward": bwd_rows,
              "raw_bit_cpu_selfcheck": cpu_raw_bit_check,
              "raw_bit_pass": all_equal and unused_ok and half_only_ok and repeat_ok,
              "raw_bit_comparison": "contiguous uint8 bytes (including scalar reshape and signed zero), with separate finite gate",
              "undefined_and_partial_flags": unused_ok, "half_only_initialized": half_only_ok,
              "repeat16": repeat_ok, "descriptor_batch35": multi_batch_ok, "autograd": autograd_rows,
              "abba": {"samples": samples, "a_wall_ms": am, "b_wall_ms": bm,
                       "speedup": am / bm, "saved_ms": am - bm},
              "artifacts": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in paths},
              "passed": all_equal and unused_ok and half_only_ok and repeat_ok}
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
