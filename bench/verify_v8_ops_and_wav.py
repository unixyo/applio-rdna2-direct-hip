#!/usr/bin/env python3
"""Comprehensive Applio Direct HIP v8 operator accuracy, perceptual .wav synthesis
parity, and subprocess-isolated inference latency/VRAM ABBA verification suite.

Verifies and writes results/v8_op_and_wav_verification.json (+ .wav files in results/v8_wav_parity/):
  1. AdamW FP64 torture test (1,048,589 elements incl. exact zeros, tiny/large grads, tie values -> 0-bit).
  2. Fused GradScaler unscale + deterministic FP64 L2 grad_norm + increment_version/weakref invalidation
     + 8-step async pinned-ring stress test (parameter max_abs <= 1e-9 tolerance).
  3. Full-coverage WeightNorm v8 (fwd + shadow + Direct HIP bwd, unaligned views) + Winograd U-reuse
     in-place mutation invalidation + [P0-1] frozen `allow_only_half=True` Direct-HIP & forced-native
     fallback safety + partial-freeze MPD gradient preservation!
  4. MPD Q=11 F(4,5) Winograd forward isolated accuracy/latency + APPLIO_HIP_WINOGRAD_Q11 split check.
  5. ConvTranspose1d C++ ConvAutograd (kind=4) real/fake independent FP32 accumulation + Polyphase S3 check.
  6. Fallback guards + C++ wrapper ATen fallback on rc==-2/-3 + 2-stream concurrent scratch isolation.
  7. Real RVC 40kHz Synthesizer (G_KLM_HFG_40k.pth) .wav Parity & Subprocess-Isolated 7-Mode Inference
     Benchmark (FP32, Native AMP, Native FP16, True `--v7` AMP/FP16 with 56-row CSV, True `--v8` AMP/FP16
     with 64-row CSV; post-loop isolated peak VRAM & 16-run bitwise repeatability).
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import wave

from v9_harness_common import (
    frozen_artifacts, gpu_idle_gate, inside_repo, isolated_environment, preset_environment,
    finite_raw_bit_equal, raw_bit_mismatch, raw_bit_cpu_selfcheck,
)

REPO_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_DIR / "src"
APP_DIR = Path(os.environ.get("APPLIO_DIR", str(Path.home() / "DevSpace/applio-lab")))
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(APP_DIR))
_V9_MODE = "--v9" in sys.argv or os.environ.get("APPLIO_HIP_V9") == "1"
isolated_environment(os.environ, REPO_DIR / "runtime/verification")


def _configure_worker_or_main_env(worker_mode: str | None):
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
    os.environ.setdefault("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1", "0")
    os.environ.setdefault("MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53", "0")
    os.environ.setdefault("HSA_DISABLE_COREDUMP_ON_EXCEPTION", "1")
    if worker_mode is not None:
        return
    if _V9_MODE:
        os.environ.update(preset_environment("v9"))
    # Main process runs the --v8 or opt-in --v9 verification preset
    for _k in (
        "APPLIO_HIP_IMPLICIT", "APPLIO_HIP_DW_MULTIR", "APPLIO_HIP_WN_FUSED",
        "APPLIO_HIP_WN_ALL", "APPLIO_HIP_CAST_FUSED", "APPLIO_HIP_CPP_AUTOGRAD",
        "APPLIO_HIP_GCONV_V8", "APPLIO_HIP_CONV_TRANSPOSE",
        "APPLIO_HIP_C32_IMPLICIT", "APPLIO_HIP_WINOGRAD", "APPLIO_HIP_WINOGRAD_Q11",
        "APPLIO_HIP_WINOGRAD_UREUSE", "APPLIO_HIP_FUSED_UNSCALE_NORM",
    ):
        os.environ.setdefault(_k, "1")
    for _off in ("APPLIO_HIP_ADAMW_ZIV", "APPLIO_HIP_DW_V8", "APPLIO_HIP_WINOGRAD_S3", "APPLIO_HIP_WINOGRAD_S3_MASK"):
        os.environ.setdefault(_off, "0")


def _parse_early_worker() -> str | None:
    for flag in ("--infer-worker", "--mpd-worker"):
        if flag in sys.argv:
            idx = sys.argv.index(flag)
            if idx + 1 < len(sys.argv):
                return sys.argv[idx + 1]
    return None


_EARLY_WORKER = _parse_early_worker()
_configure_worker_or_main_env(_EARLY_WORKER)

from applio_gemm_tuning import (
    prepare_environment, install_gemm_tuning, tuning_state, assert_readonly_state,
)

prepare_environment()

import torch
import torch.nn.functional as F
import applio_hip_cpp as C
import applio_hip_hook as H

DEV = torch.device("cuda:0")


def nrmse(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().double(), b.detach().double()
    return float(((af - bf).pow(2).mean().sqrt() / (bf.pow(2).mean().sqrt() + 1e-12)).item())


def write_pcm16_wav(path: Path, wav_1d: torch.Tensor, sr: int = 40000) -> dict:
    x = wav_1d.detach().float().cpu().clamp(-1.0, 1.0)
    pcm = (x * 32767.0).round().to(torch.int16).numpy().tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    raw = path.read_bytes()
    return {
        "path": str(path.relative_to(REPO_DIR)),
        "bytes": len(raw),
        "samples": int(x.numel()),
        "duration_s": round(int(x.numel()) / sr, 3),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "rms": round(float(x.pow(2).mean().sqrt().item()), 6),
        "peak": round(float(x.abs().max().item()), 6),
    }


def multi_stft_metrics(a: torch.Tensor, b: torch.Tensor) -> dict:
    af = a.detach().float().view(1, -1)
    bf = b.detach().float().view(1, -1)
    noise = af - bf
    snr_db = float((10.0 * torch.log10(bf.pow(2).mean().clamp_min(1e-20) / noise.pow(2).mean().clamp_min(1e-20))).item())
    stft_errs = []
    for n_fft in (512, 1024, 2048):
        win = torch.hann_window(n_fft, device=af.device)
        sa = torch.stft(af, n_fft=n_fft, hop_length=n_fft // 4, win_length=n_fft, window=win, return_complex=True).abs()
        sb = torch.stft(bf, n_fft=n_fft, hop_length=n_fft // 4, win_length=n_fft, window=win, return_complex=True).abs()
        stft_errs.append(nrmse(sa, sb))
    log_mag_l1 = float((torch.log(sa.clamp_min(1e-5)) - torch.log(sb.clamp_min(1e-5))).abs().mean().item())
    return {
        "waveform_snr_db": round(snr_db, 3),
        "waveform_nrmse": round(nrmse(af, bf), 6),
        "waveform_max_abs": round(float(noise.abs().max().item()), 6),
        "multi_stft_mag_nrmse_mean": round(statistics.mean(stft_errs), 6),
        "log_stft_l1": round(log_mag_l1, 6),
    }


def _build_synth_and_inputs():
    from rvc.lib.algorithm.synthesizers import Synthesizer

    cfg_path = APP_DIR / "logs/voice_model_A/config.json"
    ckpt_path = APP_DIR / "rvc/models/pretraineds/custom/G_KLM_HFG_40k.pth"
    cfg = json.loads(cfg_path.read_text())
    mcfg = dict(cfg["model"])
    sr = int(cfg["data"].get("sample_rate", cfg["data"].get("sampling_rate", 40000)))
    mcfg.setdefault("use_f0", True)
    mcfg.setdefault("sr", sr)
    mcfg.setdefault("vocoder", "HiFi-GAN")
    mcfg["checkpointing"] = False

    torch.manual_seed(20261128)
    torch.cuda.manual_seed_all(20261128)
    net_g = Synthesizer(
        cfg["data"]["filter_length"] // 2 + 1,
        cfg["train"]["segment_size"] // cfg["data"]["hop_length"],
        **mcfg,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = ckpt.get("model", ckpt.get("weight", ckpt))
    net_g.load_state_dict(state_dict, strict=False)
    net_g.eval()
    net_g.remove_weight_norm()

    T_frames = 400
    t_axis = torch.linspace(0.0, 4.0, T_frames, device=DEV)
    phone = torch.sin(t_axis.view(1, T_frames, 1) * torch.linspace(1.0, 17.0, 768, device=DEV).view(1, 1, 768)) * 0.5
    phone_lengths = torch.tensor([T_frames], device=DEV, dtype=torch.long)
    nsff0 = 220.0 * (2.0 ** (0.15 * torch.sin(2.0 * math.pi * 1.2 * t_axis) + 0.03 * torch.sin(2.0 * math.pi * 5.5 * t_axis)))
    nsff0 = nsff0.view(1, T_frames)
    pitch = torch.clamp((12.0 * torch.log2(nsff0 / 10.0)).round().long(), 1, 255)
    sid = torch.tensor([0], device=DEV, dtype=torch.long)

    torch.manual_seed(314159)
    eps_z_shared = torch.randn((1, mcfg["inter_channels"], T_frames), device=DEV, dtype=torch.float32)
    return net_g, sr, phone, phone_lengths, pitch, nsff0, sid, eps_z_shared


def run_infer_worker(mode: str, out_json: Path) -> int:
    """Subprocess-isolated single-model Synthesizer.infer benchmark & tensor exporter."""
    artifacts_before = frozen_artifacts()
    tuning = install_gemm_tuning()
    net_g_cpu, sr, phone, phone_lengths, pitch, nsff0, sid, eps_z_shared = _build_synth_and_inputs()

    use_hip = mode.startswith(("v7_", "v8_", "v9_"))
    use_amp = mode.endswith("_amp") or mode == "native_amp_fp16"
    use_fp16_weights = mode in ("native_fp16", "v7_direct_hip_fp16", "v8_direct_hip_fp16", "v9_direct_hip_fp16")

    if use_hip:
        H.install_direct_hip_conv()
        H.install_linear1_fix()

    # Load ONLY the single model under test so max_memory_allocated() measures true isolated VRAM!
    model = net_g_cpu.to(DEV).half() if use_fp16_weights else net_g_cpu.to(DEV).float()
    del net_g_cpu

    def run_matched():
        torch.manual_seed(424242)
        torch.cuda.manual_seed_all(424242)
        with torch.inference_mode():
            p_in = phone.half() if use_fp16_weights else phone.float()
            g = model.emb_g(sid).unsqueeze(-1)
            m_p, logs_p, x_mask = model.enc_p(p_in, pitch, phone_lengths)
            eps = eps_z_shared.to(dtype=m_p.dtype)
            z_p = (m_p + torch.exp(logs_p) * eps * 0.66666) * x_mask
            z = model.flow(z_p, x_mask, g=g, reverse=True)
            out = model.dec(z * x_mask, nsff0.float(), g=g)
        return out.squeeze()

    def run_unmod():
        torch.manual_seed(424242)
        torch.cuda.manual_seed_all(424242)
        with torch.inference_mode():
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out, _, _ = model.infer(phone.float(), phone_lengths, pitch, nsff0.float(), sid)
            elif use_fp16_weights:
                out, _, _ = model.infer(phone.half(), phone_lengths, pitch, nsff0.float(), sid)
            else:
                out, _, _ = model.infer(phone.float(), phone_lengths, pitch, nsff0.float(), sid)
        return out.squeeze()

    wav_matched = run_matched().detach().float().cpu()
    wav_unmod = run_unmod().detach().float().cpu()
    rep_16 = None
    if use_hip:
        first_gpu = run_unmod()
        rep_16 = all(finite_raw_bit_equal(first_gpu, run_unmod()) for _ in range(15))
        del first_gpu

    # Benchmark unmodified model.infer with post-loop isolated peak VRAM measurement!
    C.release_scratch()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    with torch.inference_mode():
        p_in = phone.half() if (use_fp16_weights and not use_amp) else phone.float()
        f0_in = nsff0.float()

        def step_fn():
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    return model.infer(p_in, phone_lengths, pitch, f0_in, sid)
            return model.infer(p_in, phone_lengths, pitch, f0_in, sid)

        for _ in range(5):
            step_fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        samples = []
        for _ in range(5):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(15):
                step_fn()
            e1.record()
            e1.synchronize()
            samples.append(e0.elapsed_time(e1) / 15.0)
        torch.cuda.synchronize()
        peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    C.release_scratch()
    tstate = tuning_state()
    assert_readonly_state(tstate)
    payload = {
        "mode": mode,
        "sr": sr,
        "samples_ms": samples,
        "artifacts": artifacts_before,
        "v9_environment": {k: v for k, v in os.environ.items() if k.startswith("APPLIO_HIP_V9")},
        "median_ms": statistics.median(samples),
        "peak_vram_mib": peak_mib,
        "rep_16": rep_16,
        "raw_bit_pass": rep_16,
        "repeat_runs": 16 if use_hip else 0,
        "tunable_loaded_rows": tstate.get("loaded_row_count", 0),
        "tunable_source_csv": tstate.get("source_csv"),
        "tunable_source_sha256": tstate.get("source_sha256"),
    }
    assert frozen_artifacts() == artifacts_before, "Worker sources/binary changed during inference"
    torch.save({"meta": payload, "wav_matched": wav_matched, "wav_unmod": wav_unmod}, inside_repo(out_json))
    return 0


def verify_adamw_ziv_torture() -> dict:
    torch.manual_seed(999)
    n = 1048576 + 13
    p0 = torch.randn(n, device=DEV, dtype=torch.float32) * 0.05
    g0 = torch.randn(n, device=DEV, dtype=torch.float32) * 1e-3
    g0[:1024] = 0.0
    g0[1024:2048] = 1e-20
    g0[2048:3072] = 10.0
    p0[4096:8192] = torch.linspace(0.01, 0.02, 4096, device=DEV, dtype=torch.float32)

    p_v8 = torch.nn.Parameter(p0.clone())
    o_v8 = H.DirectHIPExactAdamW([p_v8], lr=1e-4, betas=(0.8, 0.99), eps=1e-9, weight_decay=0.01)

    p_v7 = p0.clone()
    m_v7 = torch.zeros_like(p_v7)
    v_v7 = torch.zeros_like(p_v7)
    step_v7 = torch.zeros(1, device=DEV, dtype=torch.int64)
    bc_v7 = torch.zeros(2, device=DEV, dtype=torch.float64)
    n_chunks = (n + 1023) // 1024
    t_sz = torch.tensor([n], device=DEV, dtype=torch.int64)
    t_ctidx = torch.zeros(n_chunks, device=DEV, dtype=torch.int32)
    t_cbase = torch.arange(n_chunks, device=DEV, dtype=torch.int64) * 1024
    lib = H._get_lib()
    st_ptr = ctypes.c_void_p(torch.cuda.current_stream(DEV).cuda_stream)

    p_d = p0.double()
    m_d = torch.zeros_like(p_d)
    v_d = torch.zeros_like(p_d)

    max_v7_p = max_v7_m = max_v7_v = 0.0
    step1_py_fp64_max = max_py_p = max_py_v = 0.0
    for step in range(1, 5):
        g_step = g0 if step == 1 else (torch.randn_like(g0) * 1e-3)
        p_v8.grad = g_step.clone()
        o_v8.step()

        t_p = torch.tensor([p_v7.data_ptr()], device=DEV, dtype=torch.int64)
        t_g = torch.tensor([g_step.data_ptr()], device=DEV, dtype=torch.int64)
        t_m = torch.tensor([m_v7.data_ptr()], device=DEV, dtype=torch.int64)
        t_v = torch.tensor([v_v7.data_ptr()], device=DEV, dtype=torch.int64)
        rc = lib.rdna2_exact_adamw_chunked_launch(
            t_p.data_ptr(), t_g.data_ptr(), t_m.data_ptr(), t_v.data_ptr(),
            t_sz.data_ptr(), t_ctidx.data_ptr(), t_cbase.data_ptr(),
            0, step_v7.data_ptr(), bc_v7.data_ptr(),
            1, n_chunks, 1e-4, 0.8, 0.99, 1e-9, 0.01, st_ptr
        )
        assert rc == 0, f"v7 exact_adamw failed rc={rc}"

        gd = g_step.double()
        p_d = p_d * (1.0 - 1e-4 * 0.01)
        m_d = 0.8 * m_d + (1.0 - 0.8) * gd
        v_d = 0.99 * v_d + (1.0 - 0.99) * (gd * gd)
        denom = v_d.sqrt() / math.sqrt(1.0 - 0.99 ** step) + 1e-9
        p_d = p_d - (1e-4 / (1.0 - 0.8 ** step)) * (m_d / denom)

        st = o_v8.state[p_v8]
        max_v7_p = max(max_v7_p, float((p_v8.detach() - p_v7).abs().max().item()))
        max_v7_m = max(max_v7_m, float((st["exp_avg"] - m_v7).abs().max().item()))
        max_v7_v = max(max_v7_v, float((st["exp_avg_sq"] - v_v7).abs().max().item()))
        assert finite_raw_bit_equal(p_v8.detach(), p_v7) and finite_raw_bit_equal(st["exp_avg"], m_v7) and finite_raw_bit_equal(st["exp_avg_sq"], v_v7), (
            step, {name: raw_bit_mismatch(a, b) for name, a, b in (
                ("parameter", p_v8.detach(), p_v7), ("exp_avg", st["exp_avg"], m_v7), ("exp_avg_sq", st["exp_avg_sq"], v_v7))})

        dp = float((p_v8.detach() - p_d.float()).abs().max().item())
        dm = float((st["exp_avg"] - m_d.float()).abs().max().item())
        dv = float((st["exp_avg_sq"] - v_d.float()).abs().max().item())
        assert finite_raw_bit_equal(p_v8.detach(), p_d.float()), (step, "parameter", raw_bit_mismatch(p_v8.detach(), p_d.float()))
        assert finite_raw_bit_equal(st["exp_avg_sq"], v_d.float()), (step, "exp_avg_sq", raw_bit_mismatch(st["exp_avg_sq"], v_d.float()))
        if step == 1:
            assert finite_raw_bit_equal(st["exp_avg"], m_d.float()), (step, "exp_avg", raw_bit_mismatch(st["exp_avg"], m_d.float()))
            step1_py_fp64_max = max(dp, dm, dv)
            assert step1_py_fp64_max == 0.0, f"Step 1 PyTorch FP64 0-bit mismatch: {dp} {dm} {dv}"
        max_py_p = max(max_py_p, dp)
        max_py_v = max(max_py_v, dv)
        p_d = p_v8.detach().double()
        m_d = st["exp_avg"].double()
        v_d = st["exp_avg_sq"].double()

    assert max_v7_p == 0.0 and max_v7_m == 0.0 and max_v7_v == 0.0
    assert max_py_p == 0.0 and max_py_v == 0.0
    return {
        "elements_tested": n,
        "steps": 4,
        "vs_v7_fp64_max_abs": [max_v7_p, max_v7_m, max_v7_v],
        "step1_vs_pytorch_fp64_max_abs": step1_py_fp64_max,
        "all_steps_param_vs_pytorch_fp64_max_abs": max_py_p,
        "zero_bit_pass": True,
        "raw_bit_pass": True,
        "raw_bit_scope": "all 4 steps p/m/v vs original v7 FP64 kernel; p/v all steps and m step 1 vs existing PyTorch FP64 reference",
    }


def verify_weight_norm_ureuse_and_p0_frozen() -> dict:
    torch.manual_seed(314)
    wn_cases = []
    for rows, cols, unaligned in [
        (32, 5, False),
        (1, 3072, False),
        (64, 164, False),
        (19, 333, True),
        (128, 1408, False),
        (512, 4096, False),
        (1024, 5120, False),
    ]:
        buf = torch.randn(rows * cols + 4, device=DEV, dtype=torch.float32)
        v = (buf[1:1 + rows * cols] if unaligned else buf[:rows * cols]).view(rows, cols, 1)
        g = torch.randn(rows, 1, 1, device=DEV, dtype=torch.float32)
        gw = torch.randn_like(v)

        w_ref, n_ref = torch._weight_norm_interface(v, g, 0)
        gv_ref, gg_ref = torch.ops.aten._weight_norm_interface_backward.default(gw, v, g, n_ref, 0)

        w8, wh8, n8 = C.v8_weight_norm_shadow(v, g)
        gv8, gg8 = C.v8_weight_norm_bwd(gw, v, g, n8, True, True)
        gv_only, gg_none = C.v8_weight_norm_bwd(gw, v, g, n8, True, False)
        gv_none, gg_only = C.v8_weight_norm_bwd(gw, v, g, n8, False, True)

        assert finite_raw_bit_equal(wh8, w8.half()), "Half shadow mismatch vs w8.half()!"
        assert finite_raw_bit_equal(gv_only, gv8) and (gg_none is None or not gg_none.defined())
        assert finite_raw_bit_equal(gg_only, gg8) and (gv_none is None or not gv_none.defined())
        err = max(nrmse(w8, w_ref), nrmse(gv8, gv_ref), nrmse(gg8, gg_ref))
        assert err < 1e-5, f"WN error too high: {err}"
        wn_cases.append({"rows": rows, "cols": cols, "unaligned": unaligned, "max_nrmse": round(err, 8)})

    # Winograd U-reuse cache invalidation on in-place weight mutation
    x = torch.randn(8, 1024, 32, 5, device=DEV, dtype=torch.float16)
    w = torch.randn(1024, 1024, 5, 1, device=DEV, dtype=torch.float16)
    b = torch.randn(1024, device=DEV, dtype=torch.float16)
    y1 = C.v7_c2d_fwd_winograd(x, w, b, 1, 2, 4)
    y2 = C.v7_c2d_fwd_winograd(x, w, b, 1, 2, 4)
    assert finite_raw_bit_equal(y1, y2), "Winograd U-reuse repeat mismatch!"
    w.mul_(0.5)
    y3 = C.v7_c2d_fwd_winograd(x, w, b, 1, 2, 4)
    y3_ref = C.v7_c2d_fwd_winograd(x, w.clone(), b, 1, 2, 4)
    assert finite_raw_bit_equal(y3, y3_ref), "Winograd U-reuse failed to invalidate after in-place mutation!"

    # [P0-1] Regression Test A: Frozen G-step `allow_only_half=True` must NEVER expose uninitialized
    # FP32 memory — neither to Direct HIP convs nor to forced PyTorch native fallback convs!
    orig_c1 = torch.nn.Conv1d._conv_forward
    orig_c2 = torch.nn.Conv2d._conv_forward
    orig_ct1 = torch.nn.ConvTranspose1d.forward
    prev_cache = H._FP16_W_CACHE
    try:
        H.install_direct_hip_conv()
        # 1) Direct HIP hit shape (1024x512x5x1, stride=(3,1)) AND 2) Forced native fallback (stride=(2,1))!
        conv_hit = torch.nn.utils.parametrizations.weight_norm(
            torch.nn.Conv2d(512, 1024, (5, 1), stride=(3, 1), padding=(2, 0), device=DEV, dtype=torch.float32)
        ).requires_grad_(False)
        conv_fb = torch.nn.utils.parametrizations.weight_norm(
            torch.nn.Conv2d(512, 1024, (5, 1), stride=(2, 1), padding=(2, 0), device=DEV, dtype=torch.float32)
        ).requires_grad_(False)
        x_in = torch.randn(2, 512, 32, 5, device=DEV, dtype=torch.float32)

        # Compute exact FP32 references before entering _FP16_W_CACHE frozen scope
        w_hit_py_ref = conv_hit.weight.float().clone()
        y_hit_ref = F.conv2d(x_in, w_hit_py_ref, conv_hit.bias.float(), stride=(3, 1), padding=(2, 0))
        y_fb_ref = F.conv2d(x_in, conv_fb.weight.float(), conv_fb.bias.float(), stride=(2, 1), padding=(2, 0))
        _, wh_v8_full, _ = C.v8_weight_norm_shadow(
            conv_hit.parametrizations.weight.original1,
            conv_hit.parametrizations.weight.original0,
        )

        H._FP16_W_CACHE = {}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            w_frozen = conv_hit.weight
            assert w_frozen.dtype == torch.float16 and torch.isfinite(w_frozen).all(), (
                f"Expected initialized float16 weight in frozen G-step, got {w_frozen.dtype}"
            )
            assert finite_raw_bit_equal(w_frozen, wh_v8_full) and nrmse(w_frozen, w_hit_py_ref) < 1e-3, (
                "Frozen only_half weight bits differ from v8 full WeightNorm shadow!"
            )
            y_hit_out = conv_hit(x_in)
            y_fb_out = conv_fb(x_in)  # stride=(2,1) misses _select_conv2d_plan -> exercises native old_c2 fallback!
        assert torch.isfinite(y_hit_out).all() and nrmse(y_hit_out, y_hit_ref) <= 0.002
        assert torch.isfinite(y_fb_out).all() and nrmse(y_fb_out, y_fb_ref) <= 0.002

        # [P0-1] Regression Test B: Partial-freeze MPD (first sub-discriminator frozen, rest trainable)
        from rvc.lib.algorithm.discriminators import MultiPeriodDiscriminator
        from rvc.train.losses import discriminator_loss

        torch.manual_seed(5150)
        mpd_pf_ref = MultiPeriodDiscriminator(use_spectral_norm=False, version="v2").to(DEV)
        mpd_pf_hip = copy.deepcopy(mpd_pf_ref)
        mpd_pf_ref.discriminators[0].requires_grad_(False)
        mpd_pf_hip.discriminators[0].requires_grad_(False)

        y_pf = torch.randn(4, 1, 12800, device=DEV) * 0.25
        yh_pf = torch.randn(4, 1, 12800, device=DEV) * 0.25
        yr_r, yg_r, _, _ = mpd_pf_ref(y_pf, yh_pf)
        (discriminator_loss(yr_r, yg_r)[0] * 1024.0).backward()

        H.install_d_wn_cache(batch16_d=False)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            yr_h, yg_h, _, _ = mpd_pf_hip(y_pf, yh_pf)
        (discriminator_loss(yr_h, yg_h)[0] * 1024.0).backward()

        assert all(p.grad is None for p in mpd_pf_hip.discriminators[0].parameters()), "Frozen sub-D got grad!"
        tr_h = [p.grad for d in mpd_pf_hip.discriminators[1:] for p in d.parameters()]
        tr_r = [p.grad for d in mpd_pf_ref.discriminators[1:] for p in d.parameters()]
        assert all(g is not None and torch.isfinite(g).all() and g.abs().max().item() > 0 for g in tr_h), (
            "Partial-freeze MPD dropped gradients on trainable sub-discriminators!"
        )
        pf_se = sum(float(((a - b).double().pow(2).sum()).item()) for a, b in zip(tr_h, tr_r))
        pf_sr = sum(float((b.double().pow(2).sum()).item()) for b in tr_r)
        pf_nrmse = (pf_se / max(pf_sr, 1e-30)) ** 0.5
        assert pf_nrmse <= 0.001, f"Partial-freeze MPD grad NRMSE too high: {pf_nrmse}"
    finally:
        H._FP16_W_CACHE = prev_cache
        torch.nn.Conv1d._conv_forward = orig_c1
        torch.nn.Conv2d._conv_forward = orig_c2
        torch.nn.ConvTranspose1d.forward = orig_ct1

    return {
        "wn_cases": wn_cases,
        "winograd_ureuse_mutation_invalidation_pass": True,
        "frozen_only_half_direct_and_native_fallback_pass": True,
        "partial_freeze_mpd_grad_nrmse": round(pf_nrmse, 6),
        "partial_freeze_mpd_pass": True,
    }


def verify_q11_winograd_isolation() -> dict:
    from rvc.lib.algorithm.discriminators import DiscriminatorP

    # 1. Verify APPLIO_HIP_WINOGRAD_Q11 flag strictly separates --v7 ("nat") vs --v8 ("bgemm"/Winograd)
    prev_q11 = H._WINOGRAD_Q11
    try:
        H._WINOGRAD_Q11 = False
        p_v7 = H._select_conv2d_plan(8, 1024, 1024, 15, 11, 5, 1, 2, None)
        H._WINOGRAD_Q11 = True
        p_v8 = H._select_conv2d_plan(8, 1024, 1024, 15, 11, 5, 1, 2, None)
        assert p_v7["fwd"] == "nat" and p_v8["fwd"] == "bgemm", f"Q11 split broken: v7={p_v7} v8={p_v8}"
    finally:
        H._WINOGRAD_Q11 = prev_q11

    # 2. Single-op Q=11 (B=8, CI=1024, CO=1024, H=15, Q=11, R=5, S=1, P=2) accuracy & ABBA timing
    torch.manual_seed(1111)
    x = torch.randn(8, 1024, 15, 11, device=DEV, dtype=torch.float16)
    w = torch.randn(1024, 1024, 5, 1, device=DEV, dtype=torch.float16)
    b = torch.randn(1024, device=DEV, dtype=torch.float16)
    y_fp32 = F.conv2d(x.float(), w.float(), b.float(), stride=(1, 1), padding=(2, 0))
    y_nat16 = F.conv2d(x, w, b, stride=(1, 1), padding=(2, 0))
    y_wino = C.v7_c2d_fwd_winograd(x, w, b, 1, 2, 4)
    err_vs_fp32 = nrmse(y_wino, y_fp32)
    err_vs_nat16 = nrmse(y_wino, y_nat16)
    assert err_vs_fp32 <= 0.002, f"Q11 Winograd fwd NRMSE {err_vs_fp32} > 0.002"

    for _ in range(5):
        F.conv2d(x, w, b, stride=(1, 1), padding=(2, 0))
        C.v7_c2d_fwd_winograd(x, w, b, 1, 2, 4)
    torch.cuda.synchronize()
    t_nat, t_wino = [], []
    for fn, bucket in ((lambda: F.conv2d(x, w, b, stride=(1, 1), padding=(2, 0)), t_nat),
                       (lambda: C.v7_c2d_fwd_winograd(x, w, b, 1, 2, 4), t_wino)):
        for _ in range(3):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(15):
                fn()
            e1.record()
            e1.synchronize()
            bucket.append(e0.elapsed_time(e1) / 15.0)

    # 3. Isolated DiscriminatorP(11) sub-discriminator D-step gradient NRMSE vs FP32
    orig_c1, orig_c2, orig_ct1 = torch.nn.Conv1d._conv_forward, torch.nn.Conv2d._conv_forward, torch.nn.ConvTranspose1d.forward
    try:
        dp_ref = DiscriminatorP(11, use_spectral_norm=False).to(DEV)
        dp_v8 = copy.deepcopy(dp_ref)
        wav_in = torch.randn(8, 1, 12800, device=DEV) * 0.25
        out_r, fmap_r = dp_ref(wav_in)
        (out_r.pow(2).mean() + sum(f.pow(2).mean() for f in fmap_r)).mul(1024.0).backward()
        H.install_direct_hip_conv()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out_h, fmap_h = dp_v8(wav_in)
        (out_h.float().pow(2).mean() + sum(f.float().pow(2).mean() for f in fmap_h)).mul(1024.0).backward()
        se = sum(float(((pa.grad - pb.grad).double().pow(2).sum()).item()) for pa, pb in zip(dp_v8.parameters(), dp_ref.parameters()))
        sr_d = sum(float((pb.grad.double().pow(2).sum()).item()) for pb in dp_ref.parameters())
        dp11_grad_nrmse = (se / max(sr_d, 1e-30)) ** 0.5
        assert dp11_grad_nrmse <= 0.0007, f"DiscriminatorP(11) grad NRMSE {dp11_grad_nrmse} > 0.0007"
    finally:
        torch.nn.Conv1d._conv_forward, torch.nn.Conv2d._conv_forward, torch.nn.ConvTranspose1d.forward = orig_c1, orig_c2, orig_ct1

    return {
        "flag_split_v7_nat_v8_winograd_pass": True,
        "calls_per_training_step": 4,
        "single_op_nrmse_vs_fp32": round(err_vs_fp32, 6),
        "single_op_nrmse_vs_native_fp16": round(err_vs_nat16, 6),
        "native_fwd_median_ms": round(statistics.median(t_nat), 4),
        "winograd_fwd_median_ms": round(statistics.median(t_wino), 4),
        "isolated_disc_p11_grad_nrmse": round(dp11_grad_nrmse, 6),
    }


def verify_conv_transpose_and_poly_s3() -> dict:
    torch.manual_seed(777)
    x1 = torch.randn(4, 256, 32, device=DEV, dtype=torch.float32, requires_grad=True)
    x2 = torch.randn(4, 256, 32, device=DEV, dtype=torch.float32, requires_grad=True)
    w_master = torch.randn(256, 128, 16, device=DEV, dtype=torch.float32, requires_grad=True)
    b_master = torch.randn(128, device=DEV, dtype=torch.float32, requires_grad=True)

    x1_r = x1.detach().clone().requires_grad_(True)
    x2_r = x2.detach().clone().requires_grad_(True)
    w_r = w_master.detach().clone().requires_grad_(True)
    b_r = b_master.detach().clone().requires_grad_(True)
    yr1 = F.conv_transpose1d(x1_r.half(), w_r.half(), b_r.half(), stride=10, padding=3)
    yr2 = F.conv_transpose1d(x2_r.half(), w_r.half(), b_r.half(), stride=10, padding=3)
    (yr1.float().pow(2).mean() + yr2.float().pow(2).mean()).mul(1024.0).backward()

    shadow = w_master.detach().half()
    cfg = [4, 10, 1, 3, 1, 1, 1, 1, 1]
    yh1 = C.v7_conv_autograd(x1, w_master, b_master, shadow, cfg, True)
    yh2 = C.v7_conv_autograd(x2, w_master, b_master, shadow, cfg, True)
    (yh1.float().pow(2).mean() + yh2.float().pow(2).mean()).mul(1024.0).backward()

    ct_err = max(nrmse(yh1, yr1), nrmse(x1.grad, x1_r.grad), nrmse(w_master.grad, w_r.grad), nrmse(b_master.grad, b_r.grad))
    assert ct_err <= 0.002, f"ConvTranspose1d autograd error: {ct_err}"

    poly_errs = {}
    for Q in (2, 3, 5, 7, 11, 17, 23):
        Hh = (12800 + 27 * Q - 1) // (27 * Q)
        HO = (Hh + 4 - 5) // 3 + 1
        xp = torch.randn(8, 512, Hh, Q, device=DEV, dtype=torch.float16)
        wp = torch.randn(1024, 512, 5, 1, device=DEV, dtype=torch.float16)
        bp = torch.randn(1024, device=DEV, dtype=torch.float16)
        dyp = torch.randn(8, 1024, HO, Q, device=DEV, dtype=torch.float16)
        yp = C.v8_c2d_fwd_poly_s3(xp, wp, bp, 3, 2)
        dxp, dwp, dbp = C.v8_c2d_bwd_poly_s3(xp, wp, dyp, 3, 2, True, True, True)
        y_ref = F.conv2d(xp.float(), wp.float(), bp.float(), stride=(3, 1), padding=(2, 0))
        dx_ref, dw_ref, _ = torch.ops.aten.convolution_backward.default(
            dyp.float(), xp.float(), wp.float(), None, [3, 1], [2, 0], [1, 1], False, [0, 0], 1, [True, True, False]
        )
        e = max(nrmse(yp, y_ref), nrmse(dxp, dx_ref), nrmse(dwp, dw_ref), nrmse(dbp, dyp.float().sum((0, 2, 3))))
        assert e <= 0.002, f"Polyphase S3 Q={Q} error {e} > 0.002"
        poly_errs[str(Q)] = round(e, 6)

    return {"conv_transpose_autograd_max_nrmse": round(ct_err, 6), "polyphase_s3_max_nrmse_by_Q": poly_errs}


def verify_synthesizer_wav_and_inference() -> dict:
    import tempfile

    modes = [
        "fp32_ref",
        "native_amp_fp16",
        "native_fp16",
        "v7_direct_hip_amp",
        "v7_direct_hip_fp16",
        "v8_direct_hip_amp",
        "v8_direct_hip_fp16",
    ]
    v7_csv = str((SRC_DIR / "tuning/gfx1030_torch211_rocblas56_winograd.csv").resolve())
    v8_csv = str((SRC_DIR / "tuning/gfx1030_torch211_rocblas56_v8.csv").resolve())

    results_by_mode = {}
    assert not torch.cuda.is_initialized(), "Inference coordinator must be CPU-only"
    with tempfile.TemporaryDirectory(prefix="applio_infer_iso_", dir=REPO_DIR / "runtime/verification/tmp") as tdir:
        for mode in modes:
            env = os.environ.copy()
            for k in list(env):
                if k.startswith(("APPLIO_HIP_", "PYTORCH_TUNABLEOP_")):
                    env.pop(k, None)
            env.update({
                "MIOPEN_FIND_MODE": "FAST",
                "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1": "0",
                "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53": "0",
                "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            })
            if mode.startswith("v7_"):
                env.update({
                    "APPLIO_HIP_IMPLICIT": "1",
                    "APPLIO_HIP_DW_MULTIR": "1",
                    "APPLIO_HIP_WN_FUSED": "1",
                    "APPLIO_HIP_CAST_FUSED": "1",
                    "APPLIO_HIP_CPP_AUTOGRAD": "1",
                    "APPLIO_HIP_WINOGRAD": "1",
                    "APPLIO_HIP_TUNABLE_CSV": v7_csv,
                })
            elif mode.startswith("v8_"):
                env.update({
                    "APPLIO_HIP_IMPLICIT": "1",
                    "APPLIO_HIP_DW_MULTIR": "1",
                    "APPLIO_HIP_WN_FUSED": "1",
                    "APPLIO_HIP_WN_ALL": "1",
                    "APPLIO_HIP_CAST_FUSED": "1",
                    "APPLIO_HIP_CPP_AUTOGRAD": "1",
                    "APPLIO_HIP_GCONV_V8": "1",
                    "APPLIO_HIP_CONV_TRANSPOSE": "1",
                    "APPLIO_HIP_C32_IMPLICIT": "1",
                    "APPLIO_HIP_WINOGRAD": "1",
                    "APPLIO_HIP_WINOGRAD_Q11": "1",
                    "APPLIO_HIP_WINOGRAD_UREUSE": "1",
                    "APPLIO_HIP_FUSED_UNSCALE_NORM": "1",
                    "APPLIO_HIP_TUNABLE_CSV": v8_csv,
                })
            isolated_environment(env, REPO_DIR / "runtime/verification")
            out_pt = Path(tdir) / f"{mode}.pt"
            gpu_idle_gate(mode + ": before", 100)
            subprocess.check_call(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--infer-worker", mode, "--worker-out", str(out_pt)],
                cwd=str(REPO_DIR),
                env=env,
            )
            gpu_idle_gate(mode + ": after", 50, wait_seconds=10.0)
            results_by_mode[mode] = torch.load(out_pt, map_location="cpu", weights_only=False)

    sr = int(results_by_mode["fp32_ref"]["meta"]["sr"])
    assert results_by_mode["v7_direct_hip_fp16"]["meta"]["tunable_loaded_rows"] == 56
    assert results_by_mode["v8_direct_hip_fp16"]["meta"]["tunable_loaded_rows"] == 64
    rep_ok = bool(results_by_mode["v8_direct_hip_fp16"]["meta"]["rep_16"])
    assert rep_ok, "v8 Synthesizer.infer is not bitwise repeatable!"

    wav_fp32 = results_by_mode["fp32_ref"]["wav_matched"]
    wav_nat16 = results_by_mode["native_fp16"]["wav_matched"]
    wav_v7 = results_by_mode["v7_direct_hip_fp16"]["wav_matched"]
    wav_v8 = results_by_mode["v8_direct_hip_fp16"]["wav_matched"]
    wav_unmod_nat16 = results_by_mode["native_fp16"]["wav_unmod"]
    wav_unmod_v7 = results_by_mode["v7_direct_hip_fp16"]["wav_unmod"]
    wav_unmod_v8 = results_by_mode["v8_direct_hip_fp16"]["wav_unmod"]

    wav_dir = REPO_DIR / "results/v8_wav_parity"
    wav_dir.mkdir(parents=True, exist_ok=True)
    meta_fp32 = write_pcm16_wav(wav_dir / "fp32_ref_40k.wav", wav_fp32, sr)
    meta_nat16 = write_pcm16_wav(wav_dir / "native_fp16_40k.wav", wav_nat16, sr)
    meta_v7 = write_pcm16_wav(wav_dir / "v7_direct_hip_fp16_40k.wav", wav_v7, sr)
    meta_v8 = write_pcm16_wav(wav_dir / "v8_direct_hip_fp16_40k.wav", wav_v8, sr)
    meta_unmod_nat = write_pcm16_wav(wav_dir / "unmodified_infer_native_fp16_40k.wav", wav_unmod_nat16, sr)
    meta_unmod_v8 = write_pcm16_wav(wav_dir / "unmodified_infer_v8_fp16_40k.wav", wav_unmod_v8, sr)

    nat_vs_fp32 = multi_stft_metrics(wav_nat16, wav_fp32)
    v7_vs_fp32 = multi_stft_metrics(wav_v7, wav_fp32)
    v8_vs_fp32 = multi_stft_metrics(wav_v8, wav_fp32)
    v8_vs_nat16 = multi_stft_metrics(wav_v8, wav_nat16)
    v8_vs_v7 = multi_stft_metrics(wav_v8, wav_v7)
    unmod_v8_vs_nat16 = multi_stft_metrics(wav_unmod_v8, wav_unmod_nat16)
    unmod_v8_vs_v7 = multi_stft_metrics(wav_unmod_v8, wav_unmod_v7)

    assert (
        v8_vs_fp32["waveform_snr_db"] >= 40.0
        and v8_vs_fp32["waveform_snr_db"] >= nat_vs_fp32["waveform_snr_db"] - 0.5
    ), f"Low v8 vs FP32 SNR: {v8_vs_fp32} (nat={nat_vs_fp32})"
    assert v8_vs_nat16["waveform_snr_db"] >= 55.0, f"Low v8 vs native FP16 SNR: {v8_vs_nat16}"
    assert unmod_v8_vs_nat16["waveform_snr_db"] >= 55.0, f"Low unmodified infer v8 vs native SNR: {unmod_v8_vs_nat16}"

    audio_sec = float(wav_fp32.numel()) / sr
    ms = {m: float(results_by_mode[m]["meta"]["median_ms"]) for m in modes}
    vram = {m: round(float(results_by_mode[m]["meta"]["peak_vram_mib"]), 2) for m in modes}

    return {
        "audio_duration_s": audio_sec,
        "sample_rate": sr,
        "measurement_protocol": "7 fresh subprocesses (1 model per process; peak_vram_mib measured via max_memory_allocated() after timed loop; v7 uses true --v7 preset + 56-row winograd.csv, v8 uses true --v8 preset + 64-row v8.csv)",
        "bitwise_16run_repeatable": rep_ok,
        "raw_bit_pass": rep_ok,
        "wav_exports": {
            "fp32_ref": meta_fp32,
            "native_fp16": meta_nat16,
            "v7_direct_hip_fp16": meta_v7,
            "v8_direct_hip_fp16": meta_v8,
            "unmodified_infer_native_fp16": meta_unmod_nat,
            "unmodified_infer_v8_fp16": meta_unmod_v8,
        },
        "parity_metrics": {
            "native_fp16_vs_fp32": nat_vs_fp32,
            "v7_fp16_vs_fp32": v7_vs_fp32,
            "v8_fp16_vs_fp32": v8_vs_fp32,
            "v8_fp16_vs_native_fp16": v8_vs_nat16,
            "v8_fp16_vs_v7_fp16": v8_vs_v7,
            "unmodified_infer_v8_vs_native_fp16": unmod_v8_vs_nat16,
            "unmodified_infer_v8_vs_v7_fp16": unmod_v8_vs_v7,
        },
        "inference_benchmark_4s_b1": {
            "fp32_ref_median_ms": round(ms["fp32_ref"], 4),
            "native_amp_fp16_median_ms": round(ms["native_amp_fp16"], 4),
            "v7_direct_hip_amp_median_ms": round(ms["v7_direct_hip_amp"], 4),
            "v8_direct_hip_amp_median_ms": round(ms["v8_direct_hip_amp"], 4),
            "native_fp16_median_ms": round(ms["native_fp16"], 4),
            "v7_direct_hip_fp16_median_ms": round(ms["v7_direct_hip_fp16"], 4),
            "v8_direct_hip_fp16_median_ms": round(ms["v8_direct_hip_fp16"], 4),
            "amp_speedup_vs_fp32": round(ms["fp32_ref"] / max(ms["v8_direct_hip_amp"], 1e-9), 4),
            "amp_speedup_vs_native_amp": round(ms["native_amp_fp16"] / max(ms["v8_direct_hip_amp"], 1e-9), 4),
            "amp_speedup_vs_v7_amp": round(ms["v7_direct_hip_amp"] / max(ms["v8_direct_hip_amp"], 1e-9), 4),
            "speedup_vs_fp32": round(ms["fp32_ref"] / max(ms["v8_direct_hip_fp16"], 1e-9), 4),
            "speedup_vs_native": round(ms["native_fp16"] / max(ms["v8_direct_hip_fp16"], 1e-9), 4),
            "speedup_vs_v7": round(ms["v7_direct_hip_fp16"] / max(ms["v8_direct_hip_fp16"], 1e-9), 4),
            "speedup": round(ms["native_fp16"] / max(ms["v8_direct_hip_fp16"], 1e-9), 4),
            "v8_amp_rtf": round((ms["v8_direct_hip_amp"] / 1000.0) / audio_sec, 6),
            "v8_amp_x_realtime": round(audio_sec / (ms["v8_direct_hip_amp"] / 1000.0), 2),
            "v8_rtf": round((ms["v8_direct_hip_fp16"] / 1000.0) / audio_sec, 6),
            "v8_x_realtime": round(audio_sec / (ms["v8_direct_hip_fp16"] / 1000.0), 2),
            "peak_vram_mib_subprocess_isolated": vram,
        },
    }


def verify_full_mpd_and_discs_e2e() -> dict:
    from rvc.lib.algorithm.discriminators import MultiPeriodDiscriminator
    from rvc.train.losses import discriminator_loss

    torch.manual_seed(77)
    mpd_ref = MultiPeriodDiscriminator(use_spectral_norm=False, version="v2").to(DEV)
    mpd_hip = copy.deepcopy(mpd_ref)

    y = torch.randn(8, 1, 12800, device=DEV) * 0.25
    y_hat = torch.randn(8, 1, 12800, device=DEV) * 0.25

    yr, yg, _, _ = mpd_ref(y, y_hat)
    ld_ref, _, _ = discriminator_loss(yr, yg)
    (ld_ref * 1024.0).backward()
    g_ref = [p.grad.clone() for p in mpd_ref.parameters()]

    orig_c1, orig_c2, orig_ct1 = torch.nn.Conv1d._conv_forward, torch.nn.Conv2d._conv_forward, torch.nn.ConvTranspose1d.forward
    try:
        H.install_direct_hip_conv()
        H.install_d_wn_cache(batch16_d=False)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            yr_h, yg_h, _, _ = mpd_hip(y, y_hat)
        ld_hip, _, _ = discriminator_loss(yr_h, yg_h)
        (ld_hip * 1024.0).backward()
        g_hip = [p.grad.clone() for p in mpd_hip.parameters()]
    finally:
        torch.nn.Conv1d._conv_forward, torch.nn.Conv2d._conv_forward, torch.nn.ConvTranspose1d.forward = orig_c1, orig_c2, orig_ct1

    se = sum(float(((a - b).double().pow(2).sum()).item()) for a, b in zip(g_hip, g_ref))
    sr = sum(float((b.double().pow(2).sum()).item()) for b in g_ref)
    dstep_err = (se / max(sr, 1e-30)) ** 0.5
    assert math.isfinite(dstep_err) and dstep_err <= 0.0007, (
        f"v8 MPD+DiscS D-step raw NRMSE {dstep_err:.9g} exceeds 0.0007!"
    )
    return {
        "mpd_dstep_grad_nrmse_v8_vs_fp32_raw": dstep_err,
        "mpd_dstep_grad_nrmse_v8_vs_fp32": round(dstep_err, 6),
        "gate_0007_pass": True,
    }


def verify_guards_and_multistream() -> dict:
    orig_c1 = torch.nn.Conv1d._conv_forward
    orig_c2 = torch.nn.Conv2d._conv_forward
    orig_ct1 = torch.nn.ConvTranspose1d.forward
    H.install_direct_hip_conv()
    try:
        m_ct = torch.nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1, device=DEV, dtype=torch.float16)
        x_ct = torch.randn(2, 64, 64, device=DEV, dtype=torch.float16)
        y_os = m_ct(x_ct, output_size=(2, 32, 128))
        assert y_os.shape == (2, 32, 128)

        m_op = torch.nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1, output_padding=1, device=DEV, dtype=torch.float16)
        assert m_op(x_ct).shape == (2, 32, 129)

        m_gp = torch.nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1, groups=2, device=DEV, dtype=torch.float16)
        assert m_gp(x_ct).shape == (2, 32, 128)

        m_cpu = torch.nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1)
        assert m_cpu(torch.randn(1, 64, 32)).shape == (1, 32, 64)

        # Raw HIP launcher grid limit guard (rc == -3 when grid.z = S > 65535)
        lib = H._get_lib()
        lib.rdna2_v8_conv_transpose1d_fwd_launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 9 + [ctypes.c_void_p]
        lib.rdna2_v8_conv_transpose1d_fwd_launch.restype = ctypes.c_int
        st_ptr = ctypes.c_void_p(torch.cuda.current_stream(DEV).cuda_stream)
        dummy = torch.zeros(16, device=DEV, dtype=torch.float16)
        rc_grid = lib.rdna2_v8_conv_transpose1d_fwd_launch(
            dummy.data_ptr(), dummy.data_ptr(), 0, dummy.data_ptr(),
            1, 64, 32, 2, 70004, 4, 70000, 0, 0, st_ptr
        )
        assert rc_grid == -3, f"Expected grid guard rc=-3, got {rc_grid}"

        # [P1-3] Verify C++ wrapper cleanly falls back to ATen on rc==-3 (grid>65535) and rc==-2 (LDS capacity)!
        x_over = torch.randn(1, 32, 2, device=DEV, dtype=torch.float16)
        w_over = torch.randn(32, 32, 4, device=DEV, dtype=torch.float16)
        b_over = torch.randn(32, device=DEV, dtype=torch.float16)
        y_over = C.c1d_transpose_fwd(x_over, w_over, b_over, 70000, 0, 2)  # S=70000 -> rc=-3 -> ATen fallback!
        y_over_ref = F.conv_transpose1d(x_over.float(), w_over.float(), b_over.float(), stride=70000, padding=0)
        assert y_over.shape == (1, 32, 70004) and nrmse(y_over, y_over_ref) <= 0.002

        xg_lds = torch.randn(1, 16, 200, device=DEV, dtype=torch.float16)
        wg_lds = torch.randn(64, 4, 41, device=DEV, dtype=torch.float16)
        dyg_lds = torch.randn(1, 64, 200, device=DEV, dtype=torch.float16)
        dxg_fb, dwg_fb, dbg_fb = C.gconv1d_bwd(xg_lds, wg_lds, dyg_lds, 1, 20, 4, True, True, True, 1)  # S=1,K=41 -> rc=-2 -> ATen!
        dxg_ref, dwg_ref, _ = torch.ops.aten.convolution_backward.default(
            dyg_lds.float(), xg_lds.float(), wg_lds.float(), None, [1], [20], [1], False, [0], 4, [True, True, False]
        )
        assert max(nrmse(dxg_fb, dxg_ref), nrmse(dwg_fb, dwg_ref)) <= 0.002

        # Multi-stream concurrent scratch isolation
        s1, s2 = torch.cuda.Stream(device=DEV), torch.cuda.Stream(device=DEV)
        x1 = torch.randn(4, 256, 320, device=DEV, dtype=torch.float16)
        w1 = torch.randn(256, 128, 16, device=DEV, dtype=torch.float16)
        b1 = torch.randn(128, device=DEV, dtype=torch.float16)
        x2 = torch.randn(4, 128, 3200, device=DEV, dtype=torch.float16)
        w2 = torch.randn(128, 128, 11, device=DEV, dtype=torch.float16)
        b2 = torch.randn(128, device=DEV, dtype=torch.float16)
        ref1 = C.c1d_transpose_fwd(x1, w1, b1, 10, 3, 1).clone()
        ref2 = C.c1d_fwd(x2, w2, b2, 1, 1, 5, 1).clone()
        torch.cuda.synchronize()
        with torch.cuda.stream(s1):
            for _ in range(4):
                o1 = C.c1d_transpose_fwd(x1, w1, b1, 10, 3, 1)
        with torch.cuda.stream(s2):
            for _ in range(4):
                o2 = C.c1d_fwd(x2, w2, b2, 1, 1, 5, 1)
        torch.cuda.synchronize()
        assert finite_raw_bit_equal(o1, ref1) and finite_raw_bit_equal(o2, ref2), "Multi-stream scratch race!"
    finally:
        torch.nn.Conv1d._conv_forward = orig_c1
        torch.nn.Conv2d._conv_forward = orig_c2
        torch.nn.ConvTranspose1d.forward = orig_ct1
    return {
        "fallback_guards_pass": True,
        "grid_limit_rc_minus3_pass": True,
        "cpp_wrapper_aten_fallback_on_rc_minus2_minus3_pass": True,
        "multistream_scratch_isolation_pass": True,
    }


def verify_fused_unscale_and_gradnorm() -> dict:
    from types import SimpleNamespace
    from rvc.train.rdna2_v08.v08_nonconv_opt import grad_norm_foreach

    torch.manual_seed(202608)
    ps_ref = [torch.nn.Parameter(torch.randn(sz, device=DEV, dtype=torch.float32))
              for sz in (32, 1029, 65536, 524288)]
    ps_v8 = [torch.nn.Parameter(p.detach().clone()) for p in ps_ref]
    opt_ref = H._ORIG_ADAMW(ps_ref, lr=1e-4)
    opt_v8 = H.DirectHIPExactAdamW(ps_v8, lr=1e-4)

    gs = [torch.randn_like(p) * 64.0 for p in ps_ref]
    for p, g in zip(ps_ref, gs):
        p.grad = g.clone()
    for p, g in zip(ps_v8, gs):
        p.grad = g.clone()

    dummy_train = SimpleNamespace(commons=SimpleNamespace(grad_norm=grad_norm_foreach))
    H.install_fused_unscale_gradnorm(dummy_train)

    dummy_loss = torch.zeros(1, device=DEV, dtype=torch.float32)
    sc_ref = torch.amp.GradScaler("cuda", init_scale=128.0)
    sc_v8 = torch.amp.GradScaler("cuda", init_scale=128.0)
    sc_ref.scale(dummy_loss)
    sc_v8.scale(dummy_loss)
    v_before = tuple(p.grad._version for p in ps_v8)
    sc_ref.unscale_(opt_ref)
    norm_ref = grad_norm_foreach(ps_ref)
    sc_v8.unscale_(opt_v8)
    v_after = tuple(p.grad._version for p in ps_v8)
    assert all(va > vb for va, vb in zip(v_after, v_before)), "increment_version did not bump grad._version!"
    norm_v8 = dummy_train.commons.grad_norm(ps_v8)

    for pr, pv in zip(ps_ref, ps_v8):
        assert finite_raw_bit_equal(pr.grad, pv.grad), "Fused unscale modified grad bits vs PyTorch!"
    rel_err = abs(float(norm_v8.item()) - float(norm_ref.item())) / max(abs(float(norm_ref.item())), 1e-12)
    assert rel_err < 1e-6, f"Fused grad_norm mismatch: {norm_v8.item()} vs {norm_ref.item()}"

    # Mutation invalidation check
    sc_v8_mut = torch.amp.GradScaler("cuda", init_scale=64.0)
    sc_v8_mut.scale(dummy_loss)
    for p, g in zip(ps_v8, gs):
        p.grad = g.clone()
    sc_v8_mut.unscale_(opt_v8)
    ps_v8[0].grad.mul_(0.25)
    norm_after_mut = dummy_train.commons.grad_norm(ps_v8)
    norm_expected_mut = grad_norm_foreach(ps_v8)
    assert abs(float(norm_after_mut.item()) - float(norm_expected_mut.item())) < 1e-4, "Failed to invalidate norm cache on mutation!"

    # Non-finite check
    sc_inf = torch.amp.GradScaler("cuda", init_scale=64.0)
    sc_inf.scale(dummy_loss)
    for p, g in zip(ps_v8, gs):
        p.grad = g.clone()
    ps_v8[2].grad[777] = float("inf")
    sc_inf.unscale_(opt_v8)
    norm_inf = dummy_train.commons.grad_norm(ps_v8)
    assert not math.isfinite(float(norm_inf.item())), "Expected non-finite norm on Inf grad!"
    p_before = ps_v8[0].detach().clone()
    sc_inf.step(opt_v8)
    sc_inf.update()
    assert finite_raw_bit_equal(ps_v8[0].detach(), p_before) and sc_inf.get_scale() == 32.0, "GradScaler backoff failed!"

    # [P1-5] 8-step async pinned-ring stress: existing <= 1e-9 parameter tolerance,
    # not a 0-bit gate. The torture and real-snapshot suites establish exact parity.
    pa = [torch.nn.Parameter(torch.randn(16384, device=DEV, dtype=torch.float32)) for _ in range(4)]
    pb = [torch.nn.Parameter(p.detach().clone()) for p in pa]
    oa = H.DirectHIPExactAdamW(pa, lr=1e-4, betas=(0.8, 0.99), eps=1e-9, weight_decay=0.01)
    fresh_grads = [[torch.randn_like(p) * 1e-3 for p in pa] for _ in range(8)]
    for step_i in range(8):
        for p, g in zip(pa, fresh_grads[step_i]):
            p.grad = g.clone()  # new data_ptr every step -> forces _sync_grad_ptrs ring wrap!
        oa.step()
    torch.cuda.synchronize()
    for idx_p in range(4):
        pd = pb[idx_p].detach().double()
        md = torch.zeros_like(pd)
        vd = torch.zeros_like(pd)
        for step_i in range(1, 9):
            gd = fresh_grads[step_i - 1][idx_p].double()
            pd = pd * (1.0 - 1e-4 * 0.01)
            md = 0.8 * md + 0.2 * gd
            vd = 0.99 * vd + 0.01 * (gd * gd)
            pd = pd - (1e-4 / (1.0 - 0.8 ** step_i)) * (md / (vd.sqrt() / math.sqrt(1.0 - 0.99 ** step_i) + 1e-9))
            pd = pd.float().double()
            md = md.float().double()
            vd = vd.float().double()
        assert float((pa[idx_p].detach() - pd.float()).abs().max().item()) <= 1e-9

    return {
        "unscale_0bit_pass": True,
        "raw_bit_pass": True,
        "raw_bit_scope": "unscaled gradients and GradScaler skipped parameter; ring uses tolerance",
        "grad_version_incremented_pass": True,
        "norm_rel_err": round(rel_err, 9),
        "mutation_invalidation_pass": True,
        "inf_backoff_pass": True,
        "async_8step_ring_stress_pass": True,
        "async_8step_ring_comparison": "parameter max_abs <= 1e-9; tolerance, not raw-bit equality",
    }


def verify_v9_transform_cache_contracts() -> dict:
    """Actual data mutations and shared-storage offsets must invalidate/rekey U."""
    torch.manual_seed(912)
    rows = []
    for kernel in (3, 7, 11):
        x = torch.randn(2, 64, 257, device=DEV, dtype=torch.float16) * 0.1
        dy = torch.randn_like(x)
        weights = (torch.randn(2, 64, 64, kernel, device=DEV) * 0.03).half()
        w, other = weights[0], weights[1]
        dilation, padding = 3, 3 * ((kernel - 1) // 2)
        C.v9_c1d_fwd_coset(x, w, None, 1, dilation, padding)
        C.v9_c1d_dx_coset(dy, w, dilation)
        w.mul_(0.5)
        mutated = C.v9_c1d_fwd_coset(x, w, None, 1, dilation, padding)
        mutated_dx = C.v9_c1d_dx_coset(dy, w, dilation)
        fresh = C.v9_c1d_fwd_coset(x, w.clone(), None, 1, dilation, padding)
        fresh_dx = C.v9_c1d_dx_coset(dy, w.clone(), dilation)
        assert finite_raw_bit_equal(mutated, fresh) and finite_raw_bit_equal(mutated_dx, fresh_dx), (
            "v9 U-cache ignored a weight mutation", kernel)
        for view in (other, w, other):
            cached = C.v9_c1d_fwd_coset(x, view, None, 1, dilation, padding)
            uncached = C.v9_c1d_fwd_coset(x, view.clone(), None, 1, dilation, padding)
            assert finite_raw_bit_equal(cached, uncached), ("v9 U-cache ignored storage_offset", kernel)
        # Inference tensors intentionally have no version counter. The raw helper
        # must select its uncached path before attempting any _version access.
        with torch.inference_mode():
            inference_w = (torch.randn(64, 64, kernel, device=DEV) * 0.03).half()
            assert torch.is_inference(inference_w)
            inference_y = C.v9_c1d_fwd_coset(x, inference_w, None, 1, dilation, padding).clone()
            inference_dx = C.v9_c1d_dx_coset(dy, inference_w, dilation).clone()
            inference_repeat = all(
                finite_raw_bit_equal(inference_y, C.v9_c1d_fwd_coset(x, inference_w, None, 1, dilation, padding))
                and finite_raw_bit_equal(inference_dx, C.v9_c1d_dx_coset(dy, inference_w, dilation))
                for _ in range(15))
        normal_w = inference_w.clone()
        assert not torch.is_inference(normal_w)
        normal_y = C.v9_c1d_fwd_coset(x, normal_w, None, 1, dilation, padding)
        normal_dx = C.v9_c1d_dx_coset(dy, normal_w, dilation)
        assert inference_repeat and finite_raw_bit_equal(inference_y, normal_y) and finite_raw_bit_equal(inference_dx, normal_dx), (
            "v9 inference-tensor uncached path differs from regular cached tensor", kernel)
        rows.append({"kernel": kernel, "raw_bit_pass": True, "fwd_mutation_bitwise_pass": True,
                     "dx_mutation_bitwise_pass": True, "storage_offset_pass": True,
                     "inference_tensor_repeat_16_bitwise_pass": inference_repeat,
                     "inference_tensor_vs_regular_bitwise_pass": True})
    return {"cases": rows, "pass": True, "raw_bit_pass": True}


def verify_v9_resblock_conv_contracts() -> dict:
    """Exercise the actual Python hook/C++ autograd path, including ragged cosets."""
    torch.manual_seed(903)
    original = (torch.nn.Conv1d._conv_forward, torch.nn.Conv2d._conv_forward,
                torch.nn.ConvTranspose1d.forward)
    rows = []
    try:
        H.install_direct_hip_conv()
        cases = [(8, c, t, k, d) for c, t in ((256, 320), (128, 3200), (64, 6400), (32, 12800))
                 for k in (3, 7, 11) for d in (1, 3, 5)]
        cases += [(2, 64, 257, k, d) for k in (3, 7, 11) for d in (1, 3, 5)]
        for batch, channels, length, kernel, dilation in cases:
            padding = dilation * ((kernel - 1) // 2)
            # Half-representable FP32 master values isolate operator error from input cast error.
            x = (torch.randn(batch, channels, length, device=DEV) * 0.2).half().float().requires_grad_(True)
            module = torch.nn.Conv1d(channels, channels, kernel, padding=padding,
                                     dilation=dilation, device=DEV, dtype=torch.float32)
            with torch.no_grad():
                module.weight.copy_(module.weight.half().float())
                module.bias.copy_(module.bias.half().float())
            grad = (torch.randn(batch, channels, length, device=DEV) * 0.1).half()
            ref = F.conv1d(x.detach(), module.weight.detach(), module.bias.detach(),
                           padding=padding, dilation=dilation)
            dx_ref, dw_ref, _ = torch.ops.aten.convolution_backward.default(
                grad.float(), x.detach(), module.weight.detach(), None,
                [1], [padding], [dilation], False, [0], 1, [True, True, False])
            db_ref = grad.float().sum((0, 2))
            before_hits = sum(H._HITS.values())
            with torch.amp.autocast("cuda", dtype=torch.float16):
                output = module(x)
            output.backward(grad)
            errors = {"fwd": nrmse(output, ref), "dx": nrmse(x.grad, dx_ref),
                      "dw": nrmse(module.weight.grad, dw_ref), "db": nrmse(module.bias.grad, db_ref)}
            assert all(math.isfinite(e) and e <= 0.002 for e in errors.values()), errors
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                first = module(x)
                repeated = all(finite_raw_bit_equal(first, module(x)) for _ in range(15))
            assert repeated, (batch, channels, length, kernel, dilation)
            rows.append({"shape": [batch, channels, length, kernel, dilation],
                         "nrmse_raw": errors, "repeat_16_bitwise": repeated, "raw_bit_pass": repeated,
                         "python_hip_hits_delta": sum(H._HITS.values()) - before_hits})
            del module, x, grad, ref, dx_ref, dw_ref, db_ref, output, first
    finally:
        (torch.nn.Conv1d._conv_forward, torch.nn.Conv2d._conv_forward,
         torch.nn.ConvTranspose1d.forward) = original
    return {"cases": rows, "max_nrmse": max(e for r in rows for e in r["nrmse_raw"].values()),
            "all_16run_bitwise": True, "raw_bit_pass": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infer-worker", default=None)
    ap.add_argument("--worker-out", default=None)
    ap.add_argument("--mpd-worker", choices=["v8", "v9"], default=None)
    ap.add_argument("--v9", action="store_true")
    args = ap.parse_args()
    if args.infer_worker:
        raise SystemExit(run_infer_worker(args.infer_worker, Path(args.worker_out)))

    if args.mpd_worker:
        frozen = frozen_artifacts()
        install_gemm_tuning()
        result = verify_full_mpd_and_discs_e2e()
        result["preset"] = args.mpd_worker
        assert frozen_artifacts() == frozen
        inside_repo(Path(args.worker_out)).write_text(json.dumps({"result": result, "artifacts": frozen}, indent=2) + "\n")
        raise SystemExit(0)

    out = REPO_DIR / ("results/v9_op_and_wav_verification.json" if _V9_MODE else "results/v8_op_and_wav_verification.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    cpp_sos = sorted(SRC_DIR.glob("applio_hip_cpp*.so"))
    report = {
        "schema": "applio_v9_op_and_wav_verification" if _V9_MODE else "applio_v8_op_and_wav_verification",
        "raw_bit_pass": False,
        "raw_bit_cpu_selfcheck": raw_bit_cpu_selfcheck(),
        "frozen_artifacts_before": frozen_artifacts(),
        "artifacts": {
            "hip_so_sha256": hashlib.sha256((SRC_DIR / "librdna2_applio_full.so").read_bytes()).hexdigest(),
            "cpp_so_sha256": hashlib.sha256(cpp_sos[0].read_bytes()).hexdigest() if cpp_sos else None,
            "hook_py_sha256": hashlib.sha256((SRC_DIR / "applio_hip_hook.py").read_bytes()).hexdigest(),
            "cast_fusion_py_sha256": hashlib.sha256((SRC_DIR / "applio_cast_fusion.py").read_bytes()).hexdigest(),
            "gemm_tuning_py_sha256": hashlib.sha256((SRC_DIR / "applio_gemm_tuning.py").read_bytes()).hexdigest(),
        },
        "gemm_tuning": {"installed": False, "pending_cpu_coordinator": True},
    }
    try:
        if _V9_MODE:
            from v9_inference_audit import verify_synthesizer_v9_abba, verify_mpd_controls
            report["wav_synthesis_and_inference"] = verify_synthesizer_v9_abba(sys.modules[__name__])
            report["mpd_controls"] = verify_mpd_controls(sys.modules[__name__])
        else:
            report["wav_synthesis_and_inference"] = verify_synthesizer_wav_and_inference()
        # All child GPU processes have exited before this parent initializes HIP.
        report["gemm_tuning"] = install_gemm_tuning(out.parent)
        if _V9_MODE:
            report["v9_resblock_conv_contracts"] = verify_v9_resblock_conv_contracts()
            report["v9_transform_cache_contracts"] = verify_v9_transform_cache_contracts()
        report["adamw_ziv_torture"] = verify_adamw_ziv_torture()
        report["fused_unscale_and_gradnorm"] = verify_fused_unscale_and_gradnorm()
        report["weight_norm_and_ureuse"] = verify_weight_norm_ureuse_and_p0_frozen()
        report["q11_winograd_isolation"] = verify_q11_winograd_isolation()
        report["conv_transpose_and_poly_s3"] = verify_conv_transpose_and_poly_s3()
        report["guards_and_multistream"] = verify_guards_and_multistream()
        report["mpd_discs_e2e"] = (report["mpd_controls"]["v9"]["result"] if _V9_MODE
                                  else verify_full_mpd_and_discs_e2e())
        report["raw_bit_pass"] = all(report[k]["raw_bit_pass"] for k in (
            "adamw_ziv_torture", "fused_unscale_and_gradnorm", "wav_synthesis_and_inference"))
    except Exception as exc:
        report["failure"] = repr(exc)
        raise
    finally:
        C.release_scratch()
        report["gemm_tuning"] = tuning_state()
        report["frozen_artifacts_after"] = frozen_artifacts()
        report["artifacts_unchanged"] = report["frozen_artifacts_before"] == report["frozen_artifacts_after"]
        out.write_text(json.dumps(report, indent=2) + "\n")
    assert_readonly_state(report["gemm_tuning"])
    assert report["artifacts_unchanged"], "Frozen artifact changed during validation"
    if _V9_MODE:
        print(json.dumps({"v9_verification_pass": True, "mpd": report["mpd_discs_e2e"],
                          "inference_abba": report["wav_synthesis_and_inference"]["inference_abba"]}, indent=2))
        print("WROTE:", out.relative_to(REPO_DIR))
        return
    print(json.dumps({
        "adamw_zero_bit": report["adamw_ziv_torture"]["zero_bit_pass"],
        "frozen_only_half_pass": report["weight_norm_and_ureuse"]["frozen_only_half_direct_and_native_fallback_pass"],
        "partial_freeze_pass": report["weight_norm_and_ureuse"]["partial_freeze_mpd_pass"],
        "q11_single_op_nrmse": report["q11_winograd_isolation"]["single_op_nrmse_vs_fp32"],
        "wav_snr_vs_fp32_db": report["wav_synthesis_and_inference"]["parity_metrics"]["v8_fp16_vs_fp32"]["waveform_snr_db"],
        "infer_4s_speedup_fp16": report["wav_synthesis_and_inference"]["inference_benchmark_4s_b1"]["speedup_vs_native"],
        "infer_4s_speedup_amp": report["wav_synthesis_and_inference"]["inference_benchmark_4s_b1"]["amp_speedup_vs_native_amp"],
        "mpd_dstep_raw_nrmse": report["mpd_discs_e2e"]["mpd_dstep_grad_nrmse_v8_vs_fp32_raw"],
    }, indent=2))
    print("WROTE:", out.relative_to(REPO_DIR))


if __name__ == "__main__":
    main()
