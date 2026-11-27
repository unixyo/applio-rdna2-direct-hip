#!/bin/bash
# Reproduce the measured gfx1030 / RVC40k / batch-8 candidate gates.
# Run only when the GPU is idle. The harness runs A/B/B/A serially.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APPLIO_DIR="${APPLIO_DIR:-$HOME/DevSpace/applio-lab}"
PYTHON_BIN="${PYTHON_BIN:-$APPLIO_DIR/.venv-rocm10/bin/python}"
cd "$REPO_DIR"
export APPLIO_HIP_IMPLICIT=1
export APPLIO_HIP_DW_MULTIR=1
export APPLIO_HIP_WN_FUSED=1
export APPLIO_HIP_CAST_FUSED=1
export APPLIO_HIP_CPP_AUTOGRAD=1
export APPLIO_HIP_WINOGRAD=1
export APPLIO_HIP_TUNABLE_CSV="$REPO_DIR/src/tuning/gfx1030_torch211_rocblas56_winograd.csv"
export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1=0
export MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53=0
export MIOPEN_FIND_MODE=FAST
./build.sh
"$PYTHON_BIN" -B bench/verify_v62_ops.py
"$PYTHON_BIN" -B bench/bench_applio_train_ab.py --only abba --epochs 6 --tag "${1:-v7_math_abba}"
