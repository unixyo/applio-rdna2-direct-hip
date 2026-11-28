# Applio RDNA2 Direct HIP (`v6.2` – `v10` Universal + Flagship Suite)

[한국어 README](README.ko.md) · [**Vanilla Applio Install Guide (`INSTALL.md`)**](INSTALL.md) · [`v10` Coset Reuse & Full-Song Report](REPORT_APPLIO_V10.md) · [`v9` Sub-6s Training Report](REPORT_APPLIO_V9.md) · [`v7` Winograd Report (KO)](V7_MATH_REPORT.md) · [Optimization Handoff](HANDOFF_FOR_GPT6PRO.md)

Process-local custom **HIP kernel suite (`213` compiled kernels per target across `gfx1030;gfx1031;gfx1032` Wave32 fat binary, `0` VGPR/SGPR spills / `0` scratch / `0` warnings)** + **PyTorch C++ extension shim** + **zero-sync FP64-accumulator AdamW** + **arbitrary-length `F(4,3)` Coset 1D Winograd with `0`-diff overlapping input window reuse, `F(4,5)` MPD Winograd, ResBlock C++ autograd fusion, and 2-Tier Universal (`gfx103x`) / Flagship (`RX 6900 XT` 80-CU) runtime** for **Applio RVC v2 (`32k`/`40k`/`48k` HiFi-GAN, FP16 AMP)** training and full-song voice conversion on **AMD RDNA2 (`gfx1030`, Linux ROCm 10)**.

Includes a self-contained vanilla [IAHispano/Applio](https://github.com/IAHispano/Applio) (`v3.6.5` / `1fd0250`, MIT) overlay (`patches/applio-3.6.5-hooks.patch` + `overlay/` + `scripts/apply-to-vanilla-applio.sh`) so any RDNA2 user can deploy the stack onto stock Applio with safe opt-in presets (`v6.2` default, `--v7` / `--v9` / `--v10` opt-in).

---

## Status Summary (`v6.2` Listening-Certified Default vs `v7`–`v10` Opt-In Suites)

| Tier | Steady Train (`voice_model_A`, 31 st/ep) | 100 ep Steady Extrap | Speedup vs Control | 273.9s Full Recording E2E (`RMVPE+HuBERT+Synth`) | Build, Numeric & Listening Gates |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Stock Linux ROCm 10 (`bs=8`) | `22.1 s/ep` | `37.0 min` | `0.52×` vs `v1.0` | — | Baseline |
| RDNA2 `v0.8` → `v1.0 (B+native)` | `12.6 → 11.44 s/ep` | `19.1 min` | `1.00×` | — | Passed |
| **`v6.2` (Default in `run-applio-hip.sh`)** | **`7.06–7.11 s/ep`** | **`11.85 min`** | **`1.617×`** vs `v1.0` | Stock FP32 path | **PASS** (`voice_model_B` 200ep `22.8 min`, human listening pass) |
| **`v7` (`--v7` opt-in)** | **`6.285 s/ep`** | **`10.47 min`** | **`1.820×`** vs `v1.0` | Stock FP32 path | **PASS** (38 numeric checks, MPD `0.000557`; `<6.0s` missed; listening pending) |
| **`v9` (`--v9` sub-6s training preset)** | **`5.861 / 5.910 s/ep`** | **`9.77–9.85 min`** | **`1.970×`** vs `v1` (`1.010×` vs `v8`) | `10.034 s` (FP32 pipeline) | **PASS** (`0-ULP` Wave32 `dW` LDS swizzle, Coset `F(4,3)`, MPD polyphase, 75-row CSV) |
| **`v10` (`--v10` full-recording + training suite)** | **`5.974 / 5.994 s/ep`** | **`9.96–9.99 min`** | **`1.945×`** vs `v1` (`+0.31%` vs `v9`) | **`5.619 s` (`-44.0%` vs `v9` FP32)** | **PASS** (213 kernels `0`-spill `gfx1030/31/32`, `52.37 dB` SNR; `<5.91s` & `<18ms` stretch missed) |

> **Honest reporting note:** `v9` breaks the `< 6.0 s/ep` barrier (`11.546 → 5.861 s/ep` vs `v1` [`1.970×`], `5.972 → 5.910 s/ep` vs `v8` [`1.010×`]). `v10` cuts real variable-length 273.9s 8-chunk conversion (`RMVPE + HuBERT + Synthesizer + WAV`) from `10.034 s` (`v9` FP32) to `5.619 s` (`v10` scoped AMP + 128-slot cache + per-chunk `empty_cache()` skip, `-44.00%`, `52.37 dB` SNR vs FP32) and accelerates all `9/9` `32k/40k/48k × 1.37s/4s/9.63s` `Synthesizer.infer` shapes (`-3.51%` to `-22.54%`, including `-2.02%` standalone on `40k·4s` from `0`-diff overlapping Coset input window reuse). However, `v10` missed the aggressive `< 5.91 s/ep` training (`5.994 s/ep` vs `v9` `6.012 s/ep`, within run-to-run noise) and `< 18 ms` `40k·4s` inference (`21.96 ms`) stretch targets, and 200-epoch blind human vocal listening has thus far been certified on `v6.2`. Therefore `run-applio-hip.sh` keeps `v6.2` as the conservative default and exposes `--v10`, `--v9`, and `--v7` as explicit opt-ins.

---

## Measured Results (RX 6900 XT `gfx1030`, PyTorch `2.11.0+rocm10.0.0`)

### 1. Formal Training ABBA Benchmarks (`voice_model_A`, 8m30s, 31 steps/ep, 40k HiFi-GAN, batch 8, FP16 AMP)
Order: `A → B → B → A`, 6 epochs per arm, steady = epochs 3..6 (`0` non-finite losses across all runs; 457/457 exported weight tensors finite).

| Benchmark | Arm Comparison | Steady Median (`s/ep`) | 100 ep Steady Extrap | Delta / Speedup | Source |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`v6.2` ABBA** | Base `v1.0 (B+native)` → **`Direct HIP v6.2`** | `11.501 → 7.112 s` | `19.17 → 11.85 min` | **`1.617×`** | [`final_v62_abba_summary.json`](results/final_v62_abba_summary.json) |
| **`v7` ABBA** | Base `v1.0 (B+native)` → **`Direct HIP v7`** | `11.436 → 6.285 s` | `19.06 → 10.47 min` | **`1.820×`** (`-11.02%` vs `v6.2`) | [`v7_formal_abba_summary.json`](results/v7_formal_abba_summary.json) |
| **`v9` ABBA (vs `v1`)** | `DirectHIP off (v1)` → **`Direct HIP v9`** | `11.546 → 5.861 s` | `19.24 → 9.77 min` | **`1.970×`** | [`REPORT_APPLIO_V9.md`](REPORT_APPLIO_V9.md) |
| **`v9` ABBA (vs `v8`)** | `Direct HIP v8` → **`Direct HIP v9`** | `5.972 → 5.910 s` | `9.95 → 9.85 min` | **`1.010×`** (`-1.02%`) | [`REPORT_APPLIO_V9.md`](REPORT_APPLIO_V9.md) |
| **`v10` ABBA (vs `v1`)** | `DirectHIP off (v1)` → **`Direct HIP v10`** | `11.623 → 5.974 s` | `19.37 → 9.96 min` | **`1.945×`** (`-48.60%`) | [`concise_summary.json`](results/v10/final08/concise_summary.json) |
| **`v10` ABBA (vs `v9`)** | `Direct HIP v9` → **`Direct HIP v10`** | `6.012 → 5.994 s` | `10.02 → 9.99 min` | `-0.31%` (within noise; `<5.91s` missed) | [`concise_summary.json`](results/v10/final08/concise_summary.json) |

### 1b. `v10` Arbitrary-Length Inference & Real 273.9s Recording Conversion ([`REPORT_APPLIO_V10.md`](REPORT_APPLIO_V10.md), [`concise_summary.json`](results/v10/final08/concise_summary.json))
- **End-to-End File Conversion (`RMVPE + HuBERT + Synthesizer + WAV I/O`, silence-split variable chunks; reported in [`REPORT_APPLIO_V10.md`](REPORT_APPLIO_V10.md)):**
  - **273.9 s full recording (8 variable chunks, `v9` FP32 vs `v10` scoped AMP):** `10.034 s` → **`5.619 s` (`-44.00%`, `48.7×` realtime)**, **`52.37 dB` SNR** vs FP32, normalized-weight cache `1,080` hits / `72` misses and 128-slot transformed-U cache **`0` evictions** *(note: 273.9 s was measured against `v9` FP32; separate matched-AMP `v9` vs `v10` ABBA on the 16 s / 60 s pipeline cases isolated an additional `0.69%–5.79%` reduction from `v10` kernels + per-chunk `empty_cache()` removal alone).*
  - **60 s short-chunk stress (15 variable chunks):** `2.918 s` (`v9` FP32) → **`1.559 s` (`-46.56%`; `-5.59%` vs matched-AMP `v9`)**.
- **`Synthesizer.infer` across `32k`/`40k`/`48k` × `1.37s`/`4s`/`9.63s` (`9/9` conditions faster than `v9`, raw aggregates in [`concise_summary.json`](results/v10/final08/concise_summary.json)):**
  - `32k·4s`: `22.40 → 19.71 ms` (`-12.04%`) · `40k·4s`: `22.76 → 21.96 ms` (`-3.51%`, `<18 ms` missed) · `48k·4s`: `31.02 → 27.90 ms` (`-10.04%`; overall `-3.51%` to `-22.54%`).
- **`0`-Diff Overlapping Coset Input Window Reuse (`K7: 18→12`, `K11: 24→15` logical reads/LeakyReLUs):** Same-binary `off/on/on/off` ablation on `40k·4s` `Synthesizer.infer` ([`shared_input/summary.json`](results/v10/final08/shared_input/summary.json)) cuts median latency by **`2.018%` (`22.389 → 21.938 ms`)** with **`0` waveform NRMSE / `0` max abs diff** across all 8 test waveforms.

### 2. Full 200-Epoch Real Retraining & Listening Check (`v6.2` on `voice_model_B`, 8m16s, `custom_embedder`, `custom_40k_hfg_pretrain`)
Source: [`results/voice_model_b_200ep_summary.json`](results/voice_model_b_200ep_summary.json).

| Run | Batch / Steps per Ep | Epochs | Total Training Time | Steady `s/ep` | `loss_avg_50/g/mel` (end / min) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Historical Windows ZLUDA (same RX 6900 XT) | `bs=4` (`57 steps/ep`) | `200` | `210.21 min` (continuous TB, 0 gaps) | `63.32 s` | `18.711` / `18.462` |
| **Linux ROCm 10 + Direct HIP `v6.2`** | **`bs=8` (`29 steps/ep`)** | **`200`** | **`22.81 min`** (`23.37 min` CLI incl. ckpt + index) | **`6.806 s`** | **`18.518` / `18.305`** |

- **Audio & Weight Parity:** `0` non-finite weight tensors in final `.pth`; identical `custom_embedder` + `RMVPE` inference A/B yielded `logMel_cos = 0.9916` and `0.9778` on two test tracks, passing direct human listening with no audible degradation.

---

## Architecture Highlights

### Core `v6.2` Stack (Always On when `APPLIO_DIRECT_HIP=1`)
- **`src/rdna2_applio_full.hip`:** Vectorized batched `Im2Col` (`c1d_vec8` with `(N_tot & 7) == 0` guard, `c2d_fast` with `fast_div_u32`), atomic-free `Col2Im`, `int4` `BCN <-> CBN` transpose, `BiasGrad`, direct `Conv1d dW` (`128x128x32` with `fdot2_f16` + double-buffered LDS, `32x32x32`, `smallc_stride`), `Period Conv2d`, `Grouped Conv1d` (with LDS guard `rc=-2`), and zero-sync per-tensor FP64-accumulator AdamW (`0-bit` FP64 reference parity).
- **`src/applio_hip_cpp.cpp`:** `c10::DeviceGuard`, full CUDA/FP16/contiguous/ndim `TORCH_CHECK`, mutex-protected per-`(device, stream)` scratch workspaces, single-GEMM `c1d_k1_bwd`.
- **`src/applio_hip_hook.py` & `src/hip_inject/sitecustomize.py`:** Attaches strictly to `rvc.train.lab_hooks`; `DirectHIPExactAdamW` safe fallback & `set_to_none=True`/`state_dict` parity; G-step-only `_FP16_W_CACHE` (preserving FP32 `dW` accumulation in D-step + `spectral_norm` guard); `SourceModuleHnNSF` `Linear(1,1)` AMP FP16 fix.

### `v7`–`v10` Math, Arbitrary-Length Inference & 2-Tier RDNA2 Suite (`--v7` / `--v9` / `--v10`)
- **`v7` Custom `F(4,5)` 1D Winograd & C++ Autograd ([`V7_MATH_REPORT.md`](V7_MATH_REPORT.md)):** Cuts spatial products `20 → 8` (`60%`) on MPD `1024→1024 K5 S1 P2`; validated `C32/C64/C128` implicit GEMM, multi-`r` `dW`, Weight-Norm/cast fusion, and C++ autograd wrappers.
- **`v9` Sub-6s Training Kernels ([`REPORT_APPLIO_V9.md`](REPORT_APPLIO_V9.md)):** `0-ULP` Wave32 `dW` LDS XOR bank-conflict-free swizzle (`src/v9_dw_lds.hip`), `F(4,3)` Coset dilated Conv1d decomposition (`K7`/`K11`, `dilation ∈ {1,3,5}`), MPD stride-3 polyphase GEMM (`src/v9_polyphase.hip`), `ConvTranspose1d` GEMM+col2im, and 75-row offline rocBLAS TunableOp CSV (`src/tuning/gfx1030_torch211_rocblas56_v9.csv`).
- **`v10` Arbitrary-Length Coset Input Reuse, ResBlock Autograd & 2-Tier Runtime ([`REPORT_APPLIO_V10.md`](REPORT_APPLIO_V10.md)):**
  - **Overlapping Coset Input Window Reuse (`src/v9_coset_winograd.hip`):** Gathers the union $\{0,\dots,3G+2\}$ once (`18→12` for `K7`, `24→15` for `K11`) with prologue `LeakyReLU(0.1)` and exact arbitrary-`T` tail handling (`0` waveform diff).
  - **Whole-ResBlock C++ Autograd Node & Epilogue Residual Add (`src/v10_resblock_cpp.h`, `src/v10_pipeline_hook.py`):** Fuses `LeakyReLU` prologue + `conv2` residual-add epilogue across up to 3 dilated pairs on unmasked `ResBlock` paths (`2,232` fused calls / `6,696` pairs per training arm, `0` fallbacks).
  - **2-Tier Universal (`gfx1030;gfx1031;gfx1032`) + Flagship (`RX 6900 XT` 80-CU) Auto-Gear:** Hardware CU/arch detection selects a 128-slot frozen transformed-weight cache + 75-row Flagship CSV on 80-CU `gfx1030`, or a clean 96-slot Universal gear (`0` CSV replay) on `RX 6800 / 6700 XT / 6600`, while skipping redundant per-chunk `empty_cache()` stalls during multi-chunk vocal conversion.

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
APPLIO_DIR=/path/to/Applio ./run-applio-hip.sh

# GUI or full-song inference + training with v10 arbitrary-length Coset & 2-Tier cache
APPLIO_DIR=/path/to/Applio ./run-applio-hip.sh --v10

# GUI with v9 sub-6s training preset (5.911 s/ep) or v7 math suite (6.285 s/ep)
APPLIO_DIR=/path/to/Applio ./run-applio-hip.sh --v9
APPLIO_DIR=/path/to/Applio ./run-applio-hip.sh --v7

# CLI training or inference
APPLIO_DIR=/path/to/Applio ./run-applio-hip.sh --v10 --cli train --model-name my_model ...

# Disable Direct HIP hook (fallback to base v1.0)
APPLIO_DIRECT_HIP=0 APPLIO_DIR=/path/to/Applio ./run-applio-hip.sh
```

---

## Scope & Limitations

- Fat-binary compiled (`GPU_ARCH='gfx1030;gfx1031;gfx1032'`) with `213` zero-spill kernels per target; runtime performance was measured on **AMD Radeon RX 6900 XT (`gfx1030`, 80 physical CUs, 16 GiB)** under **PyTorch `2.11.0+rocm10.0.0`**, **HIP `7.15`**, **rocBLAS `5.6.0`**. Non-flagship RDNA2 cards automatically select the 96-slot Universal gear without replaying 80-CU TunableOp CSVs.
- Unsupported `RefineGAN`, `spectral_norm`, masked `ResBlock` inputs, or custom parametrizations fall back safely to native paths.
- `v7`–`v10` presets remain explicit opt-ins (`--v7`..`--v10`) while `v6.2` serves as the 200-epoch listening-certified default.

## Acknowledgments

- Direction, local training runs, and blind vocal listening evaluation: repository owner.
- Direct HIP kernel engineering (`v6.2`, `v7` `F(4,5)` Winograd, `v9` Coset `F(4,3)` / `0-ULP` `dW` LDS swizzle / MPD polyphase, and `v10` overlapping-input reuse / ResBlock autograd / 2-Tier Universal+Flagship runtime): **GPT Pro**.
- Earlier `v0.8`/`v1.0` baseline verification, external cross-audits, and handbook integration: **Claude**.
- Multi-stage swarm & relay orchestration (`v8` sub-6s integration, real-song bottleneck diagnosis), vanilla `Applio v3.6.5` hook/overlay packaging, independent verification, and documentation: **Gemini**.
