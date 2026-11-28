#!/bin/bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$REPO_DIR/src"
APPLIO_DIR="${APPLIO_DIR:-$HOME/DevSpace/applio-lab}"

if [ ! -f "$SRC_DIR/librdna2_applio_full.so" ]; then
    echo "ERROR: $SRC_DIR/librdna2_applio_full.so not found. Run ./build.sh first." >&2
    exit 1
fi

# Mode selection (accepts --v6 / --v7 / --v8 / --v9 / --v10 / --cli in any leading order):
#   Default (no flag, APPLIO_HIP_V7/V8 unset) or --v6: v6.2 (200-epoch listening-certified default)
#   --v7 / APPLIO_HIP_V7=1: v7.0 math suite (6.285 s/ep historical ABBA, 6.269 s/ep R2 control; 56-row Winograd CSV)
#   --v8 / APPLIO_HIP_V8=1: v8.0 sub-6.0s suite (5.962 s/ep R2 ABBA + 2.42x model.infer bench; 64-row CSV; 200-ep listening pending)
#   --v9 / APPLIO_HIP_V9=1: v9 opt-in coset / forward-only polyphase / exact dW LDS; 75-row CSV; WN batching OFF
RUN_CLI=0
FLAG_MODE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --v6)
            if [ -n "$FLAG_MODE" ] && [ "$FLAG_MODE" != "v6" ]; then
                echo "ERROR: Conflicting preset flags (--$FLAG_MODE and --v6)." >&2
                exit 1
            fi
            FLAG_MODE="v6"
            shift
            ;;
        --v7)
            if [ -n "$FLAG_MODE" ] && [ "$FLAG_MODE" != "v7" ]; then
                echo "ERROR: Conflicting preset flags (--$FLAG_MODE and --v7)." >&2
                exit 1
            fi
            FLAG_MODE="v7"
            shift
            ;;
        --v8)
            if [ -n "$FLAG_MODE" ] && [ "$FLAG_MODE" != "v8" ]; then
                echo "ERROR: Conflicting preset flags (--$FLAG_MODE and --v8)." >&2
                exit 1
            fi
            FLAG_MODE="v8"
            shift
            ;;
        --v9)
            if [ -n "$FLAG_MODE" ] && [ "$FLAG_MODE" != "v9" ]; then
                echo "ERROR: Conflicting preset flags (--$FLAG_MODE and --v9)." >&2
                exit 1
            fi
            FLAG_MODE="v9"
            shift
            ;;
        --v10)
            if [ -n "$FLAG_MODE" ] && [ "$FLAG_MODE" != "v10" ]; then
                echo "ERROR: Conflicting preset flags (--$FLAG_MODE and --v10)." >&2
                exit 1
            fi
            FLAG_MODE="v10"
            shift
            ;;
        --cli)
            RUN_CLI=1
            shift
            ;;
        *)
            break
            ;;
    esac
done

if [ -n "$FLAG_MODE" ]; then
    export APPLIO_HIP_V10=0
    export APPLIO_HIP_V9=0
fi
if [ "$FLAG_MODE" = "v6" ]; then
    export APPLIO_HIP_V7=0
    export APPLIO_HIP_V8=0
elif [ "$FLAG_MODE" = "v7" ]; then
    export APPLIO_HIP_V7=1
    export APPLIO_HIP_V8=0
elif [ "$FLAG_MODE" = "v8" ]; then
    export APPLIO_HIP_V7=0
    export APPLIO_HIP_V8=1
elif [ "$FLAG_MODE" = "v9" ]; then
    export APPLIO_HIP_V7=0
    export APPLIO_HIP_V8=0
    export APPLIO_HIP_V9=1
elif [ "$FLAG_MODE" = "v10" ]; then
    export APPLIO_HIP_V7=0
    export APPLIO_HIP_V8=0
    export APPLIO_HIP_V9=0
    export APPLIO_HIP_V10=1
fi

if [ "${APPLIO_HIP_V7:-0}" = "1" ] && [ "${APPLIO_HIP_V8:-0}" = "1" ]; then
    echo "ERROR: Cannot enable both APPLIO_HIP_V7=1 and APPLIO_HIP_V8=1 simultaneously." >&2
    exit 1
fi

if [ "${APPLIO_HIP_V9:-0}" = "1" ] && { [ "${APPLIO_HIP_V7:-0}" = "1" ] || [ "${APPLIO_HIP_V8:-0}" = "1" ]; }; then
    echo "ERROR: APPLIO_HIP_V9 cannot be combined with APPLIO_HIP_V7 or APPLIO_HIP_V8." >&2
    exit 1
fi

if [ "${APPLIO_HIP_V10:-0}" = "1" ]; then
    if [ "${APPLIO_HIP_V7:-0}" = "1" ] || [ "${APPLIO_HIP_V8:-0}" = "1" ] || [ "${APPLIO_HIP_V9:-0}" = "1" ]; then
        echo "ERROR: v10 cannot be combined with another preset." >&2
        exit 1
    fi
    # Reuse v9 subfeatures while keeping all new behavior behind the v10 gate.
    export APPLIO_HIP_V9=1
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
# Default (when APPLIO_HIP_V7/V8 unset, or via --v6): v6.2 (200-epoch listening-verified).
# Opt-in presets: --v7, --v8, or --v9. Disable completely: APPLIO_DIRECT_HIP=0 ./run-applio-hip.sh
export APPLIO_DIR="$APPLIO_DIR"
export APPLIO_DIRECT_HIP="${APPLIO_DIRECT_HIP:-1}"
export APPLIO_HIP_V7="${APPLIO_HIP_V7:-0}"
export APPLIO_HIP_V8="${APPLIO_HIP_V8:-0}"
export APPLIO_HIP_V9="${APPLIO_HIP_V9:-0}"
export APPLIO_HIP_V10="${APPLIO_HIP_V10:-0}"
export PYTHONDONTWRITEBYTECODE=1

if [ "$APPLIO_DIRECT_HIP" = "1" ]; then
    export APPLIO_HIP_AB_OUTPUT="${APPLIO_HIP_AB_OUTPUT:-$HOME/.cache/applio-hip/last_run}"
    mkdir -p "$APPLIO_HIP_AB_OUTPUT"
    export PYTHONPATH="$SRC_DIR/hip_inject:$SRC_DIR${PYTHONPATH:+:$PYTHONPATH}"

    if [ "$APPLIO_HIP_V8" = "1" ] || [ "$APPLIO_HIP_V9" = "1" ]; then
        if [ "$APPLIO_HIP_V10" = "1" ]; then
            printf "\\033]0;Applio (RDNA2 Direct HIP v10 Experimental)\\007"
        elif [ "$APPLIO_HIP_V9" = "1" ]; then
            printf "\033]0;Applio (RDNA2 Direct HIP v9 Experimental)\007"
        else
            printf "\033]0;Applio (RDNA2 Direct HIP v8 Experimental)\007"
        fi
        export APPLIO_HIP_IMPLICIT="${APPLIO_HIP_IMPLICIT:-1}"
        export APPLIO_HIP_DW_MULTIR="${APPLIO_HIP_DW_MULTIR:-1}"
        export APPLIO_HIP_WN_FUSED="${APPLIO_HIP_WN_FUSED:-1}"
        export APPLIO_HIP_WN_ALL="${APPLIO_HIP_WN_ALL:-1}"
        export APPLIO_HIP_CAST_FUSED="${APPLIO_HIP_CAST_FUSED:-1}"
        export APPLIO_HIP_CPP_AUTOGRAD="${APPLIO_HIP_CPP_AUTOGRAD:-1}"
        export APPLIO_HIP_GCONV_V8="${APPLIO_HIP_GCONV_V8:-1}"
        export APPLIO_HIP_CONV_TRANSPOSE="${APPLIO_HIP_CONV_TRANSPOSE:-1}"
        export APPLIO_HIP_C32_IMPLICIT="${APPLIO_HIP_C32_IMPLICIT:-1}"
        export APPLIO_HIP_WINOGRAD="${APPLIO_HIP_WINOGRAD:-1}"
        export APPLIO_HIP_WINOGRAD_Q11="${APPLIO_HIP_WINOGRAD_Q11:-1}"
        export APPLIO_HIP_WINOGRAD_UREUSE="${APPLIO_HIP_WINOGRAD_UREUSE:-1}"
        export APPLIO_HIP_FUSED_UNSCALE_NORM="${APPLIO_HIP_FUSED_UNSCALE_NORM:-1}"
        # Force rejected candidates OFF unless explicitly overridden by caller
        export APPLIO_HIP_ADAMW_ZIV="${APPLIO_HIP_ADAMW_ZIV:-0}"
        export APPLIO_HIP_DW_V8="${APPLIO_HIP_DW_V8:-0}"
        export APPLIO_HIP_WINOGRAD_S3="${APPLIO_HIP_WINOGRAD_S3:-0}"
        export APPLIO_HIP_WINOGRAD_S3_MASK="${APPLIO_HIP_WINOGRAD_S3_MASK:-0}"
        if [ "$APPLIO_HIP_V9" = "1" ]; then
            export APPLIO_HIP_TUNABLE_CSV="${APPLIO_HIP_TUNABLE_CSV:-$SRC_DIR/tuning/gfx1030_torch211_rocblas56_v9.csv}"
        else
            export APPLIO_HIP_TUNABLE_CSV="${APPLIO_HIP_TUNABLE_CSV:-$SRC_DIR/tuning/gfx1030_torch211_rocblas56_v8.csv}"
        fi
    elif [ "$APPLIO_HIP_V7" = "1" ]; then
        printf "\033]0;Applio (RDNA2 Direct HIP v7 Experimental)\007"
        export APPLIO_HIP_IMPLICIT="${APPLIO_HIP_IMPLICIT:-1}"
        export APPLIO_HIP_DW_MULTIR="${APPLIO_HIP_DW_MULTIR:-1}"
        export APPLIO_HIP_WN_FUSED="${APPLIO_HIP_WN_FUSED:-1}"
        export APPLIO_HIP_CAST_FUSED="${APPLIO_HIP_CAST_FUSED:-1}"
        export APPLIO_HIP_CPP_AUTOGRAD="${APPLIO_HIP_CPP_AUTOGRAD:-1}"
        export APPLIO_HIP_WINOGRAD="${APPLIO_HIP_WINOGRAD:-1}"
        # Keep v8-only switches OFF so --v7 reproduces v7.0-rc1 faithfully
        export APPLIO_HIP_WN_ALL="${APPLIO_HIP_WN_ALL:-0}"
        export APPLIO_HIP_GCONV_V8="${APPLIO_HIP_GCONV_V8:-0}"
        export APPLIO_HIP_CONV_TRANSPOSE="${APPLIO_HIP_CONV_TRANSPOSE:-0}"
        export APPLIO_HIP_C32_IMPLICIT="${APPLIO_HIP_C32_IMPLICIT:-0}"
        export APPLIO_HIP_WINOGRAD_Q11="${APPLIO_HIP_WINOGRAD_Q11:-0}"
        export APPLIO_HIP_WINOGRAD_UREUSE="${APPLIO_HIP_WINOGRAD_UREUSE:-0}"
        export APPLIO_HIP_FUSED_UNSCALE_NORM="${APPLIO_HIP_FUSED_UNSCALE_NORM:-0}"
        export APPLIO_HIP_ADAMW_ZIV="${APPLIO_HIP_ADAMW_ZIV:-0}"
        export APPLIO_HIP_DW_V8="${APPLIO_HIP_DW_V8:-0}"
        export APPLIO_HIP_WINOGRAD_S3="${APPLIO_HIP_WINOGRAD_S3:-0}"
        export APPLIO_HIP_WINOGRAD_S3_MASK="${APPLIO_HIP_WINOGRAD_S3_MASK:-0}"
        export APPLIO_HIP_TUNABLE_CSV="${APPLIO_HIP_TUNABLE_CSV:-$SRC_DIR/tuning/gfx1030_torch211_rocblas56_winograd.csv}"
    else
        printf "\033]0;Applio (RDNA2 Direct HIP v6.2)\007"
        # Scrub all inherited Direct HIP sub-switches so v6.2 runs with clean defaults
        unset APPLIO_HIP_CONV APPLIO_HIP_ADAMW APPLIO_HIP_D_BATCH16 APPLIO_HIP_ADAMW_FP64 \
              APPLIO_HIP_IMPLICIT APPLIO_HIP_DW_MULTIR APPLIO_HIP_WN_FUSED APPLIO_HIP_WN_ALL \
              APPLIO_HIP_CAST_FUSED APPLIO_HIP_CPP_AUTOGRAD APPLIO_HIP_GCONV_V8 \
              APPLIO_HIP_CONV_TRANSPOSE APPLIO_HIP_C32_IMPLICIT APPLIO_HIP_WINOGRAD \
              APPLIO_HIP_WINOGRAD_Q11 APPLIO_HIP_WINOGRAD_UREUSE APPLIO_HIP_FUSED_UNSCALE_NORM \
              APPLIO_HIP_ADAMW_ZIV APPLIO_HIP_DW_V8 APPLIO_HIP_WINOGRAD_S3 \
              APPLIO_HIP_WINOGRAD_S3_MASK APPLIO_HIP_TUNABLE_CSV
    fi
fi

export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

if [ "$RUN_CLI" = "1" ]; then
    exec python core.py "$@"
else
    clear
    exec python app.py --open "$@"
fi
