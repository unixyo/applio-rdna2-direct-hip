# Applio RDNA2 Direct HIP (`v6.2` + `v7` Math Suite)

[한국어 README](README.ko.md) · [**Vanilla Applio Install Guide (`INSTALL.md`)**](INSTALL.md) · [`v7` Math & Winograd Report (KO)](V7_MATH_REPORT.md) · [Optimization Handoff](HANDOFF_FOR_GPT6PRO.md)

Process-local custom **HIP kernel suite (`121` compiled kernels, `gfx1030` Wave32, `0` VGPR/SGPR spills / `0` scratch / `0` warnings)** + **PyTorch C++ extension shim** + **zero-sync FP64-accumulator AdamW** + **custom `F(4,5)` 1D Winograd & offline read-only rocBLAS TunableOp table** for **Applio RVC v2 (40 kHz HiFi-GAN, FP16 AMP)** training on **AMD Radeon RX 6900 XT (`gfx1030`, Linux ROCm 10)**.

Includes a self-contained vanilla [IAHispano/Applio](https://github.com/IAHispano/Applio) (`v3.6.5` / `1fd0250`, MIT) overlay (`patches/applio-3.6.5-hooks.patch` + `overlay/` + `scripts/apply-to-vanilla-applio.sh`) so any RDNA2 user can deploy the full `v0.8 + v1.0 (B+native) + Direct HIP v6.2/v7` stack onto stock Applio with **zero interference with inference**.

---

## Status Summary (`v6.2` Verified Default vs `v7` Experimental Opt-In)

| Tier | Steady Median (`naguKR`, 31 st/ep) | 100 ep Steady Extrap | Speedup vs `v1.0 (B+native)` | Build & Numeric Gates | 200 ep Real Run & Human Listening |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Stock Linux ROCm 10 (`bs=8`) | `22.1 s/ep` | `37.0 min` | `0.52×` | — | Baseline |
| RDNA2 `v0.8` → `v1.0 (B+native)` | `12.6 → 11.44 s/ep` | `19.1 min` | `1.00×` | — | Passed |
| **`v6.2` (Default in `run-applio-hip.sh`)** | **`7.06–7.11 s/ep`** | **`11.85 min`** | **`1.617×`** | **PASS** (31/31 Conv, 0-bit AdamW, external audit) | **PASS** (`harukaJPKLM` 200ep `22.8 min`, listening pass) |
| **`v7` (`APPLIO_HIP_V7=1` / `--v7` opt-in)** | **`6.285 s/ep`** | **`10.47 min`** | **`1.820×`** (`-11.0%` vs `v6.2`) | **PASS** (121 kernels 0-spill, 38 checks, MPD `0.000557`) | **Pending** (research candidate; not yet listening-approved) |

> **Honest reporting note:** The `v7` math suite (`perf/v7-math-20261127`, merged into `main` as opt-in flags) passed all build, numerical, AMP stability, export integrity, and formal ABBA gates (`6.285 s/ep`, `-11.02%` over same-session `v6.2` `7.063 s/ep`), fell `0.285 s/ep` short of a `< 6.0 s/ep` stretch goal, and has **not yet undergone a 100–200 epoch vocal listening test**. Therefore `run-applio-hip.sh` defaults to listening-verified `v6.2` and exposes `v7` via explicit opt-in (`--v7` or `APPLIO_HIP_V7=1`).

---

## Measured Results (RX 6900 XT `gfx1030`, PyTorch `2.11.0+rocm10.0.0`)

### 1. Formal ABBA Benchmarks (`naguKR_svm_v1n`, 8m30s, 31 steps/ep, 40k HiFi-GAN, batch 8, FP16 AMP)
Order: `base_1 → hip_1 → hip_2 → base_2`, 6 epochs each, steady = epochs 3..6 (8 pooled raw timings per arm).

| Benchmark | Arm | Steady Median (`s/ep`) | 100 ep Steady Extrap | 6 ep CLI Wall (avg) | AMP Grad Backoff (D / G) | Non-finite Losses |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`v6.2` ABBA** ([summary](results/final_v62_abba_summary.json)) | Base `v1.0 (B+native)` | `11.501 s` | `19.17 min` | `91.51 s` | `5 / 10–11` | `0` |
| | **`+ Direct HIP v6.2`** | **`7.112 s`** | **`11.85 min`** | **`62.60 s`** | **`5 / 10`** | **`0`** |
| **`v7` ABBA** ([summary](results/v7_formal_abba_summary.json)) | Base `v1.0 (B+native)` | `11.436 s` | `19.06 min` | `93.65 s` | `5 / 10–11` | `0` |
| | **`+ Direct HIP v7` (6 flags + 56-row CSV)** | **`6.285 s`** | **`10.47 min`** | **`63.16 s`** | **`5 / 10–11`** | **`0`** |

- **`v7` vs same-session `v6.2` (`7.063 s/ep`):** `-11.02%` (`-0.778 s/ep`); vs `v1.0 (B+native)`: **`1.820×`** steady / **`1.483×`** 6-ep CLI wall.

### 2. Full 200-Epoch Real Retraining & Listening Check (`v6.2` on `harukaJPKLM`, 8m16s, `KLMVOCAL`, `G/D_KLM_HFG_40k`)
Source: [`results/haruka_200ep_summary.json`](results/haruka_200ep_summary.json).

| Run | Batch / Steps per Ep | Epochs | Total Training Time | Steady `s/ep` | `loss_avg_50/g/mel` (end / min) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Historical Windows ZLUDA (same RX 6900 XT) | `bs=4` (`57 steps/ep`) | `200` | `210.21 min` (continuous TB, 0 gaps) | `63.32 s` | `18.711` / `18.462` |
| **Linux ROCm 10 + Direct HIP `v6.2`** | **`bs=8` (`29 steps/ep`)** | **`200`** | **`22.81 min`** (`23.37 min` CLI incl. ckpt + index) | **`6.806 s`** | **`18.518` / `18.305`** |

- **Audio & Weight Parity:** `0` non-finite weight tensors in final `.pth`; identical `KLMVOCAL` + `RMVPE` inference A/B yielded `logMel_cos = 0.9916` (`bakenohana`) and `0.9778` (`tsuki`), passing direct human listening with no audible degradation.
- **Inference Speed (native ROCm 10 + `MIOPEN_FIND_MODE=FAST`, unaffected by training hook):** `116.3 s` vocal track converts in `4.88 s` warm (`23.8×` realtime; `~7 s` cold).

---

## Architecture Highlights

### Core `v6.2` Stack (Always On when `APPLIO_DIRECT_HIP=1`)
- **`src/rdna2_applio_full.hip`:** Vectorized batched `Im2Col` (`c1d_vec8` with `(N_tot & 7) == 0` guard, `c2d_fast` with `fast_div_u32`), atomic-free `Col2Im`, `int4` `BCN <-> CBN` transpose, `BiasGrad`, direct `Conv1d dW` (`128x128x32` with `fdot2_f16` + double-buffered LDS, `32x32x32`, `smallc_stride`), `Period Conv2d`, `Grouped Conv1d` (with LDS guard `rc=-2`), and zero-sync per-tensor FP64-accumulator AdamW (`0-bit` FP64 reference parity).
- **`src/applio_hip_cpp.cpp`:** `c10::DeviceGuard`, full CUDA/FP16/contiguous/ndim `TORCH_CHECK`, mutex-protected per-`(device, stream)` scratch workspaces, single-GEMM `c1d_k1_bwd`.
- **`src/applio_hip_hook.py` & `src/hip_inject/sitecustomize.py`:** Attaches strictly to `rvc.train.lab_hooks`; `DirectHIPExactAdamW` safe fallback & `set_to_none=True`/`state_dict` parity; G-step-only `_FP16_W_CACHE` (preserving FP32 `dW` accumulation in D-step + `spectral_norm` guard); `SourceModuleHnNSF` `Linear(1,1)` AMP FP16 fix.

### Experimental `v7` Math Suite (Opt-In Flags, Details in [`V7_MATH_REPORT.md`](V7_MATH_REPORT.md))
- **Custom `F(4,5)` 1D Winograd (`src/v7_winograd.hip`, `src/v7_winograd_cpp.h`, `APPLIO_HIP_WINOGRAD=1`):** Reduces spatial products from `20 → 8` (`60%` reduction) on MPD final `1024→1024 K5 S1 P2`; uses tap-reverse-only contiguous weight transform + `U.transpose(1,2)` view bmm (`4.57×` faster dX weight transform). Alone saves **`~0.395 s/ep`**.
- **Implicit GEMM (`src/v7_implicit.hip`, `APPLIO_HIP_IMPLICIT=1`):** Validated `C32/C64 K∈{3,7,11}` & `C128 K3` branches without intermediate `im2col`.
- **Multi-`r` `dW` (`src/v7_dw_multir.hip`, `APPLIO_HIP_DW_MULTIR=1`):** Validated `C32 T12800 K∈{7,11}` two-tap fusion.
- **Weight-Norm / Cast Fusion (`src/rdna2_cast_fusion.hip`, `src/applio_cast_fusion.py`, `APPLIO_HIP_WN_FUSED=1`, `APPLIO_HIP_CAST_FUSED=1`):** Fuses normalized FP32 weight + Half shadow and input/weight/bias casts while preserving FP32 master gradient boundaries.
- **C++ Autograd Dispatch (`src/applio_autograd_cpp.h`, `APPLIO_HIP_CPP_AUTOGRAD=1`):** Moves hot Conv autograd wrappers into C++.
- **Read-Only Offline rocBLAS TunableOp Table (`src/tuning/gfx1030_torch211_rocblas56_winograd.csv`, `src/applio_gemm_tuning.py`):** 56 verified GEMM solutions (46 base + 10 Winograd), validated against runtime PyTorch/HIP/rocBLAS/gfx1030 metadata and SHA-256; tuning/recording disabled at runtime.

---

## Quick Start

> **Starting from stock `IAHispano/Applio`?** See [`INSTALL.md`](INSTALL.md) or run `./scripts/apply-to-vanilla-applio.sh /path/to/Applio` first (applies the `+16/-1` line 2-file hook patch and installs the MIT `lab_hooks` / `rdna2_v08` / `rdna2_v10` overlay).

### 1. Build (Checks `0` Spills / `0` Scratch / `0` Warnings Automatically)
```bash
APPLIO_DIR=/path/to/applio-lab ./build.sh
```

### 2. Run Operator & Contract Verification
```bash
# Default v6.2 suite
APPLIO_DIR=/path/to/applio-lab \
  /path/to/applio-lab/.venv-rocm10/bin/python bench/verify_v62_ops.py

# Full v7 build -> verify -> formal ABBA gate (run when GPU is idle)
APPLIO_DIR=/path/to/applio-lab bash bench/run_v7_gates.sh v7_repro
```

### 3. Launch Applio
```bash
# GUI with listening-verified v6.2 (default)
APPLIO_DIR=/path/to/applio-lab ./run-applio-hip.sh

# GUI with experimental v7 math suite (6.285 s/ep)
APPLIO_DIR=/path/to/applio-lab ./run-applio-hip.sh --v7

# CLI training
APPLIO_DIR=/path/to/applio-lab ./run-applio-hip.sh --cli train --model-name my_model ...

# Disable Direct HIP hook (fallback to base v1.0)
APPLIO_DIRECT_HIP=0 APPLIO_DIR=/path/to/applio-lab ./run-applio-hip.sh
```

---

## Scope & Limitations

- Tuned and verified for **AMD RDNA2 (`gfx1030`, RX 6900 XT)**, **PyTorch `2.11.0+rocm10.0.0`**, **HIP `7.15`**, **rocBLAS `5.6.0`**, **40 kHz HiFi-GAN**, **FP16 AMP**, **`batch_size=8`**.
- Unsupported sample rates (`32k`/`48k`), batch sizes, `RefineGAN`, or `spectral_norm` configurations fall back safely to native paths.
- Does not modify inference (`rvc.infer.*`), which already runs at `~23.8×` realtime under `MIOPEN_FIND_MODE=FAST`.
- `v7` experimental flags await a full 100–200 epoch vocal listening test before being promoted to default.

## Acknowledgments

- Direction, local training runs, and blind vocal listening evaluation: repository owner.
- Direct HIP kernel engineering (`v6.2` and `v7` `F(4,5)` Winograd math suite): **GPT Pro**.
- Earlier `v0.8`/`v1.0` baseline verification and handbook integration: **Claude**.
- Multi-stage benchmark orchestration, vanilla `Applio v3.6.5` hook/overlay packaging, verification, and documentation: **Gemini**.
