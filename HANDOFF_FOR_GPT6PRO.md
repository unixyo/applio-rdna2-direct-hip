# Handoff for GPT-6 Pro — Breaking the 10-Minute / 100-Epoch Barrier on RDNA2 (`gfx1030`)

> **Target baseline:** `v6.2` (`tag: v6.2`) in this repo (`applio-rdna2-direct-hip`).
> **Hardware / Stack:** AMD Radeon RX 6900 XT (`gfx1030`, 80 CUs, Wave32, 16 GB GDDR6, ~512 GB/s peak, no MFMA — uses `v_dot2_f32_f16` packed FP16 dot2), Linux, PyTorch `2.11.0+rocm10.0.0`, HIP `7.15`, clang `22.1.8`, MIOpen `3.6.0`.
> **Workload:** Real operating `~/DevSpace/applio-lab/core.py train` (`voice_model_A`, 31 steps/ep, 40 kHz HiFi-GAN, `custom_40k_hfg_pretrain`, FP16 AMP, `batch_size=8`).
> **Current verified baseline (`v6.2`):** **`7.112 s/ep` steady (`11.85 min / 100 ep`, `~229 ms/step`)** — `1.617×` over operating `v1.0 (B+native)` (`11.501 s/ep`).
> **Goal:** Push below **`6.0 s/ep` (`< 10.0 min / 100 ep`, i.e., shave `>= 36 ms/step`)** without breaking numerical parity, AMP stability, or vocal audio quality.

---

## 1. Where Every Millisecond Currently Goes (Verified `v6` Profile)

Full summary JSON: [`results/v6_gpu_profile_summary.json`](results/v6_gpu_profile_summary.json) (measured over 5 steady steps; wall time per step `~229 ms` = **`189.10 ms` leaf GPU kernels** + **`~40 ms` host/CPU dispatch & gap overhead**).

### Category Breakdown (`189.10 ms/step` leaf GPU time)

| Category | `ms/step` | Share of GPU | Notes / Headroom |
| :--- | ---: | ---: | :--- |
| **rocBLAS/Tensile GEMM** (`Cijk_*`) | **`70.60 ms`** | `37.3%` | Backends for `Im2Col->GEMM->Col2Im` + `K=1` Conv1d |
| **PyTorch `elementwise` / `reduce`** | **`29.20 ms`** | `15.4%` | `add<Half>`, `add<float>` (830/st), `float16_copy` (899/st), `leaky_relu` (216/st) |
| **DirectHIP `Im2Col` / `Col2Im` / Transpose** | **`28.86 ms`** | `15.3%` | **Pure memory round-trip overhead of explicit Im2Col/Col2Im!** |
| **DirectHIP Conv `dW` / `dX` / `Fwd`** | **`23.32 ms`** | `12.3%` | `rdna2_conv1d_dw_128x128x32` alone is `11.80 ms/st` |
| **Other GPU kernels** | `18.74 ms` | `9.9%` | Includes `v1.0` Triton `_backward_data_phase` (`3.14 ms/st`), `Im2d2Col_v2` (`2.91 ms/st`) |
| **DirectHIP Exact AdamW (FP64)** | `7.48 ms` | `4.0%` | Already ~430 GB/s bandwidth-saturated (~physical limit) |
| **PyTorch `weight_norm` (`fwd` + `bwd`)** | **`6.54 ms`** | `3.5%` | `weight_norm_fwd` `4.10 ms` (247/st) + `weight_norm_bwd` `2.44 ms` (192/st) |
| **MIOpen Conv** | `4.33 ms` | `2.3%` | Residual shapes kept on MIOpen where faster |

### Top 15 Leaf GPU Kernels (`ms/step`, 5-step avg)
1. `13.12 ms/st` (28/st) — `Cijk_Ailk_Bljk_HHS_BH_MT128x128x16_..._EPS1` (rocBLAS GEMM)
2. **`11.80 ms/st` (58/st)** — `rdna2_conv1d_dw_128x128x32_partial<false>` (**our custom dW kernel!**)
3. `8.09 ms/st` (25/st) — `Cijk_Ailk_Bjlk_HHS_BH_MT128x128x16_..._EPS0` (rocBLAS GEMM)
4. `7.47 ms/st` (2/st) — `rdna2_exact_adamw_chunked_f4` (near BW limit)
5. `7.34 ms/st` (32/st) — `Cijk_Ailk_Bljk_HHS_BH_MT128x128x16_..._EPS0` (rocBLAS GEMM)
6. `5.92 ms/st` (16/st) — `Cijk_Alik_Bljk_HHS_BH_MT128x128x16_...` (rocBLAS GEMM)
7. **`4.10 ms/st` (247/st)** — `weight_norm_fwd_first_dim_kernel<float, float>`
8. **`4.00 ms/st` (431/st)** — `elementwise_kernel_manual_unroll<128, 8, ...>`
9. `3.99 ms/st` (21/st) — `Cijk_Ailk_Bjlk_HHS_BH_MT128x128x8_...`
10. `3.80 ms/st` (33/st) — `Cijk_Ailk_Bjlk_HHS_BH_MT128x128x8_...`
11. `3.49 ms/st` (24/st) — `rdna2_conv1d_fwd_dx_kernel<64, true, false>`
12. `3.33 ms/st` (433/st) — `CUDAFunctor_add<c10::Half>`
13. **`3.25 ms/st` (18/st)** — `rdna2_conv1d_dw_64x64x64_partial`
14. `3.14 ms/st` (32/st) — `_backward_data_phase` (v1.0 Triton)
15. `2.91 ms/st` (18/st) — `rdna2_conv1d_dw_32x32x32_partial`

---

## 2. High-Leverage Mathematical / Kernel Targets (Ranked)

### Target A: Eliminate `Im2Col` + `Col2Im` Traffic (`28.86 ms/st` + GEMM overhead → est. `-15 to -25 ms/st`)
- Right now, ResBlock `Conv1d` (`B=8`, `C∈{32,64,128,256}`, `T∈{12800,6400,3200,320}`, `K∈{3,7,11}`, `D∈{1,3,5}`) and MPD `Conv2d` (`Kx1`, `C∈{128,512,1024}`) materialize full `col_buf` in VRAM via `rdna2_batched_im2col_*`, call `rocBLAS`, then scatter back via `rdna2_batched_col2im_*`.
- **Opportunity:** Write true **Implicit-GEMM direct HIP kernels** (fwd & dX) for the dominant shapes (`128→128 T=3200 K={3,7,11}`, `64→64 T=6400 K={3,7,11}`, `32→32 T=12800 K={3,7,11}`, `192→384 K=5`, MPD `512→1024` & `1024→1024` `Kx1`) using RDNA2 **`__builtin_amdgcn_fdot2` (`v_dot2_f32_f16`)** with double-buffered LDS tiles, zero global `col_buf` traffic, and fused bias/transpose.
- **Note on `C=32/64`:** Look at why `rdna2_conv1d_fwd_dx_kernel<64>` already works on `C=32/64` and check whether `v_dot2_f32_f16` + higher ILP beats `im2col + Tensile` on `C=128/256/512/1024` too!

### Target B: Multi-`r` / Memory-Reuse Optimization on Direct `Conv1d dW` (`18.0 ms/st` across `128x128x32` + `64x64x64` + `32x32x32` → est. `-3 to -6 ms/st`)
- Note: `rdna2_conv1d_dw_128x128x32_partial` (`11.80 ms/st`, 58 calls/step) **already uses** `__builtin_amdgcn_fdot2` (`fdot2_f16`), `acc[8][8]`, `int4` (`ds_read_b128`), and double-buffered LDS (`As[2]`, `Bs[2]`).
- Remaining headroom here is **algorithmic / memory-reuse**, not basic dot2 conversion:
  1. For `K ∈ {3, 7, 11}` (`dW` over `(CO, CI, K)`), tiles across different kernel taps `r` currently reload `dY` independently (`grid` spans `CI*K`). Fusing multiple `r` taps (or sliding-window `X` over `r` while reusing loaded `dY` in registers/LDS) cuts `dY` global traffic up to `K×`.
  2. Audit `split_t` wave balance, global-to-LDS vectorization (`dwordx4` loads + software prefetch), and `rdna2_dw_reduce_fp16` launch count (`58` separate calls/step).

### Target C: Fuse Elementwise + `weight_norm` + Cut Host Dispatch Gap (`29.2 + 6.5 + ~40 ms/st` → est. `-10 to -18 ms/st`)
- Every single step launches **~900 `float16_copy`**, **~830 `add<float>`**, **~430 `add<Half>`**, **~216 `leaky_relu`**, and **~440 `weight_norm_{fwd,bwd}`** kernels!
- **Ideas:**
  1. Fused C++/HIP `weight_norm` + FP16 weight cast in one pass (avoiding separate FP32 `weight_norm_fwd` + `float16_copy` launches for every conv layer!). Remember the v6.2 audit rule: **D-step must keep FP32 `dW` accumulation and never alias real/fake weight cast nodes across `y` and `y_hat`!**
  2. Fuse `LeakyReLU(0.1)` into the epilogue/prologue of Conv1d/Conv2d kernels (or C++ fused ResBlock step) — **strictly preserving FP32/FP16 boundary accuracy (`NRMSE <= 0.002`)** so we don't repeat the old `v1.0 B prime` listening regression.
  3. Move multi-op Python dispatch sequences (`_HybridConv1d`, `_HybridConv2dKx1`, `_FastConv1dK1`) deeper into `applio_hip_cpp.cpp` to shrink the `~40 ms/step` CPU launch gap (Python autograd overhead + small-kernel gaps).

---

## 3. Hard Constraints & Mandatory Acceptance Gates

1. **ZERO modifications to `~/DevSpace/applio-lab/` tracked files.** All work stays inside this repo (`src/` + `bench/`), injected via `PYTHONPATH`.
2. **Build gate (`./build.sh`):** Must compile with **`VGPRSpills = 0`, `SGPRSpills = 0`, `ScratchSize = 0`, `warnings = 0`**.
3. **Numerical & Contract gate (`bench/verify_v62_ops.py`):**
   - Every hooked Conv direction (`fwd`, `dx`, `dw`, `db`) vs FP32 reference: **`NRMSE <= 0.002`**.
   - `DirectHIPExactAdamW` FP64 reference parity: **`0.0` (0-bit exact)**; `set_to_none=True`, `found_inf`, unsupported fallback, and `state_dict` round-trip must pass.
   - MPD D-step grad NRMSE vs FP32 reference must stay `<= 0.0007` (currently `0.000519`, better than native `0.000667`).
   - All `B=4, B=6` alignment and `gconv1d` LDS guard tests must pass.
4. **Speed & Stability gate (`bench/bench_applio_train_ab.py --only abba --epochs 6`):**
   - Measure formal ABBA (`base_1 -> hip_1 -> hip_2 -> base_2`), report **both** steady `s/ep` and 6-ep CLI wall time.
   - `nonfinite_losses_total == 0`, AMP grad backoff counts comparable to Base, `saved_model_ok == True`, `applio_lab_unchanged == True`.
5. **Final audio gate (before claiming adoption):** Any fusion touching activations/ResBlocks/MPD must pass a 100–200ep real run and human A/B vocal listening check.

---

## 4. Known Dead Ends (Do NOT Waste Time Retrying Unless Conditions Change)

| Attempted Approach | Observed Result | Why Rejected |
| :--- | :--- | :--- |
| **`APPLIO_HIP_D_BATCH16=1`** (concat `y` & `y_hat` in D-step) | Regressed `11.85 -> 12.44 min/100ep` | `v0.8`/`v1.0` Triton & MIOpen FindDB are `B=8` tuned; `B=16` drops back to slow fallback kernels |
| **FP32-compute AdamW** (`rdna2_fast_adamw_chunked_f4`) | Only ~5–8% faster (`2.59->2.40ms`, `5.29->5.02ms`) | Chunked `float4` AdamW is already memory-bandwidth bound (~430 GB/s); kept FP64 0-bit parity |
| **ROCm 10 `torch.cuda.CUDAGraph`** on `train.py` loop | Segfaulted in standalone capture test on ROCm 10 + `gfx1030` | Unstable on current ROCm 10 runtime; C++ shim + zero-sync AdamW already removed sync stalls |
| **MIOpen Winograd `solver84`** (`K=3` dX) | FP64 rel-L2 `0.000391` vs native `0.000238` (398 vs 129 violations) | Failed numerical gate (`docs/t11_miopen_solver84_20261023`) |
| **MIOpen bad solvers (`V4R1`, `WRW53`)** | Wrong FP16 forward / FP32 dW NaN on `gfx1030` | Must remain disabled (`MIOPEN_DEBUG_CONV_*=0`) |
| **Old `v1.0` ResBlock Triton fusion (`B prime`)** | Same `11.5 s/ep` as `B+native`, held back on blind vocal listening | Do not blindly enable `APPLIO_RDNA2_V10_FUSION=1`; any new fusion requires fresh NRMSE + listening proof |

---

## 5. Exact Commands for Local Verification

```bash
cd ~/DevSpace/forgem/github-export/applio-rdna2-direct-hip

# 1. Rebuild HIP + C++ shim (checks 0 spills / 0 scratch / 0 warnings)
./build.sh

# 2. Full operator + AdamW + MPD + edge-case regression suite
~/DevSpace/applio-lab/.venv-rocm10/bin/python bench/verify_v62_ops.py

# 3. Quick single-arm HIP check (6 epochs)
~/DevSpace/applio-lab/.venv-rocm10/bin/python bench/bench_applio_train_ab.py --only hip --epochs 6 --tag dev_check

# 4. Formal ABBA proof (6 epochs x 4 runs)
~/DevSpace/applio-lab/.venv-rocm10/bin/python bench/bench_applio_train_ab.py --only abba --epochs 6 --tag v7_abba

# 5. Fresh GPU profile (captures 5 steady steps -> profile_rows.json)
~/DevSpace/applio-lab/.venv-rocm10/bin/python bench/bench_applio_train_ab.py --only profile_hip --tag v7_prof
```

> **GPU execution policy:** Feel free to run builds, microbenchmarks, `verify_v62_ops.py`, profiling, and full ABBA runs directly on the local RX 6900 XT (`gfx1030`) via MCP — just run **one GPU job at a time** and keep `~/DevSpace/applio-lab/` tracked files untouched (`applio_lab_unchanged == True`).

---

## 6. Full Local RDNA2 Research Corpus (Read Freely for Cross-Project Insights)

This repo is part of a broader RDNA2 (`gfx1030`) kernel-engineering workspace. Feel free to inspect any of the sibling repos, kernels, reports, and audit transcripts below to reuse proven RDNA2 idioms (`v_dot2_f32_f16`, Wave32 layouts, LDS bank-conflict avoidance, MIOpen quirks) or push optimizations across the whole stack:

- **Primary working repo (this repo, `tag: v6.2`):**
  - `~/DevSpace/forgem/github-export/applio-rdna2-direct-hip/`
- **Sibling RDNA2 handbooks & recipes (`~/DevSpace/forgem/github-export/`):**
  - `rdna2-gfx1030-ai-handbook/` — `RDNA2_OP_CATALOG_KO.md`, `PRO_TASK_V08_APPLIO_KO.md`, `PRO_TASK_V10_KO.md`, `ATTENTION_PORTING_MAP.md`, `CAPABILITY_MATRIX.md`, `REVIEW_V06_CLAUDE_KO.md`, `REVIEW_V07_CLAUDE_KO.md`
  - `strata-rdna2-gfx1030-recipe/` — `README.md`, `hardware.md`, `rejected.md`
  - `strata-rdna2-phase2-research/` — `README.md`, `reports/`, `patches/`
- **Full Direct HIP lab kernels & benchmarks (`~/DevSpace/forgem/rdna2-hip-kernels/`):**
  - Kernels: `rdna2_applio_full.hip`, `rdna2_diffusion.hip`, `rdna2_sage_flash_d64_v2.hip`, `rdna2_flash_train.hip`, `rdna2_train_fused_ops.hip`, `rdna2_int8_v4.hip`
  - E2E benches & JSONs: `bench_qwen_e2e.py`, `bench_moss_e2e.py`, `bench_idol_50step_ab.py`, `bench_train_bwd.py`, `results/diffusion_ops.json`, `results/step4_train_bwd.json`, `results/applio_full_suite.json`, `results/voice_model_b_v62_200e/`
  - Raw v6 profile (5,130 rows): `results/applio_train_ab/run_v6/profile_v6_b8/profile_rows.json`
- **Master reports & prior external adversarial audits:**
  - `~/DevSpace/forgem/REPORT.md` & `REPORT_PHASE2.md`
  - `~/.gemini/antigravity/brain/ea2a635c-9c10-4acc-baf1-21cc45fc5b54/rdna2_direct_hip_optimization_report.md`
  - `~/.gemini/antigravity/brain/ea2a635c-9c10-4acc-baf1-21cc45fc5b54/visual_ab_check.md`
  - `~/.gemini/antigravity/brain/ea2a635c-9c10-4acc-baf1-21cc45fc5b54/scratch/sol_audit.txt` (GPT-6.2 Sol audit)
  - `~/.gemini/antigravity/brain/ea2a635c-9c10-4acc-baf1-21cc45fc5b54/scratch/opus_audit.txt` (Claude Opus 5.5 audit)
- **Target Applio runtime (read-only reference, DO NOT modify tracked files):**
  - `~/DevSpace/applio-lab/` (`rvc/train/train.py`, `rvc/train/lab_hooks.py`, `rvc/train/rdna2_v08/`, `rvc/train/rdna2_v10/`, `rvc/lib/algorithm/`)

힘내자 지피쟝!
