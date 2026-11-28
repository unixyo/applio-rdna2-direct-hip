# Installing on Vanilla `IAHispano/Applio` (`v3.6.5` / `1fd0250`)

This guide installs the full RDNA2 (`gfx1030;gfx1031;gfx1032`, Linux ROCm 10) training & full-song inference acceleration stack — **v0.8 + v1.0 (`B+native`) + Direct HIP `v6.2` (default) / `v7` / `v9` / `v10` (opt-in)** — onto a clean checkout of upstream [IAHispano/Applio](https://github.com/IAHispano/Applio) (MIT License).

> **Attribution & Licensing:** Upstream Applio is © AI Hispano (MIT). This repository does **not** redistribute Applio source files; it ships only a minimal 2-file hook patch (`patches/applio-3.6.5-hooks.patch`, `+16/-1` lines) plus self-authored MIT overlay modules (`overlay/`) and HIP/C++ kernels (`src/`).

---

## 1. Prerequisites

- **GPU:** AMD Radeon RDNA2 (`gfx1030` / `gfx1031` / `gfx1032`; flagship 80-CU `RX 6900 XT` automatically activates the 128-slot cache + 75-row TunableOp gear, while `RX 6800 / 6700 XT / 6600` select the 96-slot Universal gear without 80-CU CSV replay).
- **OS & ROCm:** Linux with ROCm 10 (`hipcc` in `PATH` or `ROCM_PATH` set; tested on `PyTorch 2.11.0+rocm10.0.0`, `HIP 7.15`, `rocBLAS 5.6.0`, `MIOpen 3.6.0`, `Triton 3.8.0`).
- **Python venv:** Install Applio's dependencies inside a ROCm 10 virtualenv (default path: `<APPLIO_DIR>/.venv-rocm10`, or pass `APPLIO_VENV=/path/to/venv`).

---

## 2. Clone Vanilla Applio & Apply the RDNA2 Overlay

```bash
# 1. Clone upstream Applio at the validated base commit (v3.6.5 / 1fd0250)
git clone https://github.com/IAHispano/Applio.git ~/Applio
cd ~/Applio
git checkout 1fd0250

# 2. Clone this repository
git clone https://github.com/unixyo/applio-rdna2-direct-hip.git ~/applio-rdna2-direct-hip
cd ~/applio-rdna2-direct-hip

# 3. Apply the 2-file hook patch + copy self-authored overlay modules (lab_hooks, fold_conv, rdna2_v08, rdna2_v10)
./scripts/apply-to-vanilla-applio.sh ~/Applio
```

What `./scripts/apply-to-vanilla-applio.sh` modifies inside `~/Applio`:
1. Applies [`patches/applio-3.6.5-hooks.patch`](patches/applio-3.6.5-hooks.patch) (`rvc/train/train.py` +13 lines, `rvc/lib/algorithm/residuals.py` +3/-1 lines). All hooks are **no-ops when environment variables are unset**, so stock behavior is preserved by default.
2. Copies [`overlay/`](overlay/) into `~/Applio/`:
   - `rvc/train/lab_hooks.py` (opt-in hook entry + DataLoader worker `HIP_VISIBLE_DEVICES=-1` GPU-queue fix)
   - `rvc/lib/algorithm/fold_conv.py` (opt-in `APPLIO_DILATION_FOLD=1` helper)
   - `rvc/train/rdna2_v08/` (gfx1030 MIOpen FindDb seed + direct Conv1d dispatch + non-conv opts)
   - `rvc/train/rdna2_v10/` (68 additional direct Conv2d/ConvTranspose1d/Conv1d directions; fusion OFF by default)

---

## 3. Build the Direct HIP Kernel Library & C++ Shim

```bash
cd ~/applio-rdna2-direct-hip
APPLIO_DIR=~/Applio ./build.sh
```

`./build.sh` compiles the `gfx1030;gfx1031;gfx1032` fat binary (`213` kernels per target) and automatically checks for **`0` VGPR spills, `0` SGPR spills, `0` scratch bytes, and `0` compiler warnings**, then builds the PyTorch C++ extension shim against your venv's PyTorch ABI.

*(If your virtualenv is not at `~/Applio/.venv-rocm10`, export `PYTHON_BIN=/path/to/venv/bin/python` before `./build.sh`.)*

---

## 4. Verify & Launch

```bash
# Optional: run operator & contract verification (requires idle GPU)
APPLIO_DIR=~/Applio ~/Applio/.venv-rocm10/bin/python bench/verify_v62_ops.py

# Launch Applio WebUI with listening-verified Direct HIP v6.2 (default)
APPLIO_DIR=~/Applio ./run-applio-hip.sh

# Launch with v10 arbitrary-length Coset + 2-Tier full-song inference & training suite
APPLIO_DIR=~/Applio ./run-applio-hip.sh --v10

# Launch with v9 sub-6s training preset (5.911 s/ep) or v7 Winograd suite (6.285 s/ep)
APPLIO_DIR=~/Applio ./run-applio-hip.sh --v9
APPLIO_DIR=~/Applio ./run-applio-hip.sh --v7

# CLI training or inference
APPLIO_DIR=~/Applio ./run-applio-hip.sh --v10 --cli train --model-name my_voice ...

# Disable Direct HIP layer (runs base v0.8 + v1.0 B+native)
APPLIO_DIRECT_HIP=0 APPLIO_DIR=~/Applio ./run-applio-hip.sh

# Disable all RDNA2 hooks (vanilla Applio behavior)
APPLIO_DIRECT_HIP=0 APPLIO_RDNA2_V08=0 APPLIO_RDNA2_V10=0 APPLIO_DIR=~/Applio ./run-applio-hip.sh
```

---

## Rollback

Inside `~/Applio`, restore the two patched upstream files and remove the overlay modules:

```bash
cd ~/Applio
git checkout -- rvc/train/train.py rvc/lib/algorithm/residuals.py
rm -rf rvc/train/lab_hooks.py rvc/lib/algorithm/fold_conv.py rvc/train/rdna2_v08 rvc/train/rdna2_v10
```

---

## 한국어 요약 (순정 Applio 설치)

1. 순정 `IAHispano/Applio`를 기준 커밋 `1fd0250` (`v3.6.5`)으로 체크아웃합니다.
2. `./scripts/apply-to-vanilla-applio.sh /path/to/Applio`로 2개 파일 최소 훅 패치(`+16/-1`줄)와 자작 MIT 오버레이(`lab_hooks`, `rdna2_v08`, `rdna2_v10`)를 적용합니다.
3. `APPLIO_DIR=/path/to/Applio ./build.sh`로 `gfx1030;gfx1031;gfx1032` 타깃당 Direct HIP 커널 213종 + C++ shim을 빌드합니다.
4. `APPLIO_DIR=/path/to/Applio ./run-applio-hip.sh` (기본 청음 완료 `v6.2`) 또는 `--v10` / `--v9` / `--v7` (실험 opt-in)으로 실행합니다.
