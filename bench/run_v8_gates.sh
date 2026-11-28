#!/bin/bash
# End-to-end Applio RDNA2 Direct HIP v8 build, operator parity, .wav synthesis
# parity, and symmetric 6-epoch ABBA benchmark gate runner.
# IMPORTANT: Always invoke via rdna2_hw_gate.sh applio-opt!
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APPLIO_DIR="${APPLIO_DIR:-$HOME/DevSpace/applio-lab}"
PYTHON_BIN="${PYTHON_BIN:-$APPLIO_DIR/.venv-rocm10/bin/python}"
cd "$REPO_DIR"

export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1=0
export MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53=0
export MIOPEN_FIND_MODE=FAST
export HSA_DISABLE_COREDUMP_ON_EXCEPTION=1

# --v8 preset defaults (rejected candidates ADAMW_ZIV, DW_V8, WINOGRAD_S3 stay OFF unless exported)
export APPLIO_HIP_IMPLICIT="${APPLIO_HIP_IMPLICIT:-1}"
export APPLIO_HIP_DW_MULTIR="${APPLIO_HIP_DW_MULTIR:-1}"
export APPLIO_HIP_WN_FUSED="${APPLIO_HIP_WN_FUSED:-1}"
export APPLIO_HIP_WN_ALL="${APPLIO_HIP_WN_ALL:-1}"
export APPLIO_HIP_CAST_FUSED="${APPLIO_HIP_CAST_FUSED:-1}"
export APPLIO_HIP_CPP_AUTOGRAD="${APPLIO_HIP_CPP_AUTOGRAD:-1}"
export APPLIO_HIP_ADAMW_ZIV="${APPLIO_HIP_ADAMW_ZIV:-0}"
export APPLIO_HIP_GCONV_V8="${APPLIO_HIP_GCONV_V8:-1}"
export APPLIO_HIP_CONV_TRANSPOSE="${APPLIO_HIP_CONV_TRANSPOSE:-1}"
export APPLIO_HIP_C32_IMPLICIT="${APPLIO_HIP_C32_IMPLICIT:-1}"
export APPLIO_HIP_DW_V8="${APPLIO_HIP_DW_V8:-0}"
export APPLIO_HIP_WINOGRAD="${APPLIO_HIP_WINOGRAD:-1}"
export APPLIO_HIP_WINOGRAD_Q11="${APPLIO_HIP_WINOGRAD_Q11:-1}"
export APPLIO_HIP_WINOGRAD_UREUSE="${APPLIO_HIP_WINOGRAD_UREUSE:-1}"
export APPLIO_HIP_WINOGRAD_S3="${APPLIO_HIP_WINOGRAD_S3:-0}"
export APPLIO_HIP_WINOGRAD_S3_MASK="${APPLIO_HIP_WINOGRAD_S3_MASK:-0}"
export APPLIO_HIP_FUSED_UNSCALE_NORM="${APPLIO_HIP_FUSED_UNSCALE_NORM:-1}"

if [ -z "${APPLIO_HIP_TUNABLE_CSV:-}" ]; then
    if [ -f "$REPO_DIR/src/tuning/gfx1030_torch211_rocblas56_v8.csv" ]; then
        export APPLIO_HIP_TUNABLE_CSV="$REPO_DIR/src/tuning/gfx1030_torch211_rocblas56_v8.csv"
    else
        export APPLIO_HIP_TUNABLE_CSV="$REPO_DIR/src/tuning/gfx1030_torch211_rocblas56_winograd.csv"
    fi
fi

echo "=== [1/4] Building Direct HIP v8 (0-spill / 0-scratch / 0-warning gate) ==="
./build.sh

echo "=== [2/4] Running Official v6.2/v7 Regression Gates ==="
"$PYTHON_BIN" -B bench/verify_v62_ops.py

echo "=== [3/4] Running v8 Extended Operator + Real Synthesizer .wav Parity Gates ==="
"$PYTHON_BIN" -B bench/verify_v8_ops_and_wav.py

echo "=== [4/4] Running Formal 6-Epoch Symmetric ABBA Benchmark ==="
"$PYTHON_BIN" -B bench/bench_applio_train_ab.py --only abba --epochs 6 --tag "${1:-v8_formal_abba_20261128}"
