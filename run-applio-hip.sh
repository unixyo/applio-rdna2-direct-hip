#!/bin/bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$REPO_DIR/src"
APPLIO_DIR="${APPLIO_DIR:-$HOME/DevSpace/applio-lab}"

if [ ! -f "$SRC_DIR/librdna2_applio_full.so" ]; then
    echo "ERROR: $SRC_DIR/librdna2_applio_full.so not found. Run ./build.sh first." >&2
    exit 1
fi

# Optional --v7 flag enables experimental v7 math suite (6.285 s/ep ABBA; long-run listening pending)
if [ "${1:-}" = "--v7" ]; then
    export APPLIO_HIP_V7=1
    shift
fi

cd "$APPLIO_DIR"
# shellcheck disable=SC1091
if [ -n "${APPLIO_VENV:-}" ] && [ -f "$APPLIO_VENV/bin/activate" ]; then
    . "$APPLIO_VENV/bin/activate"
elif [ -f ".venv-rocm10/bin/activate" ]; then
    . .venv-rocm10/bin/activate
elif [ -f ".venv/bin/activate" ]; then
    . .venv/bin/activate
else
    echo "ERROR: No virtualenv found (.venv-rocm10 or .venv). Set APPLIO_VENV=/path/to/venv." >&2
    exit 1
fi

# RDNA2 (gfx1030) MIOpen safety: disable two bad solvers on gfx1030
export MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1="${MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1:-0}"
export MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53="${MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53:-0}"
export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-FAST}"

# Operating RDNA2 v0.8 + v1.0 (B+native, fusion off)
export APPLIO_RDNA2_V08="${APPLIO_RDNA2_V08:-1}"
export APPLIO_RDNA2_V10="${APPLIO_RDNA2_V10:-1}"
export APPLIO_RDNA2_V10_FUSION="${APPLIO_RDNA2_V10_FUSION:-0}"
export APPLIO_WORKER_NO_GPU="${APPLIO_WORKER_NO_GPU:-1}"
export HSA_DISABLE_COREDUMP_ON_EXCEPTION="${HSA_DISABLE_COREDUMP_ON_EXCEPTION:-1}"

# Direct HIP hook (training-only via sitecustomize -> rvc.train.lab_hooks)
# Default: v6.2 (200-epoch listening-verified). Opt-in v7: APPLIO_HIP_V7=1 or --v7.
# Disable completely: APPLIO_DIRECT_HIP=0 ./run-applio-hip.sh
export APPLIO_DIR="$APPLIO_DIR"
export APPLIO_DIRECT_HIP="${APPLIO_DIRECT_HIP:-1}"
export APPLIO_HIP_V7="${APPLIO_HIP_V7:-0}"

if [ "$APPLIO_DIRECT_HIP" = "1" ]; then
    export APPLIO_HIP_AB_OUTPUT="${APPLIO_HIP_AB_OUTPUT:-$HOME/.cache/applio-hip/last_run}"
    mkdir -p "$APPLIO_HIP_AB_OUTPUT"
    export PYTHONPATH="$SRC_DIR/hip_inject:$SRC_DIR${PYTHONPATH:+:$PYTHONPATH}"

    if [ "$APPLIO_HIP_V7" = "1" ]; then
        printf "\033]0;Applio (RDNA2 Direct HIP v7 Experimental)\007"
        export APPLIO_HIP_IMPLICIT="${APPLIO_HIP_IMPLICIT:-1}"
        export APPLIO_HIP_DW_MULTIR="${APPLIO_HIP_DW_MULTIR:-1}"
        export APPLIO_HIP_WN_FUSED="${APPLIO_HIP_WN_FUSED:-1}"
        export APPLIO_HIP_CAST_FUSED="${APPLIO_HIP_CAST_FUSED:-1}"
        export APPLIO_HIP_CPP_AUTOGRAD="${APPLIO_HIP_CPP_AUTOGRAD:-1}"
        export APPLIO_HIP_WINOGRAD="${APPLIO_HIP_WINOGRAD:-1}"
        export APPLIO_HIP_TUNABLE_CSV="${APPLIO_HIP_TUNABLE_CSV:-$SRC_DIR/tuning/gfx1030_torch211_rocblas56_winograd.csv}"
    else
        printf "\033]0;Applio (RDNA2 Direct HIP v6.2)\007"
    fi
fi

export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

if [ "${1:-}" = "--cli" ]; then
    shift
    exec python core.py "$@"
else
    clear
    exec python app.py --open "$@"
fi
