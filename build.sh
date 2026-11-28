#!/bin/bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$REPO_DIR/src"
APPLIO_DIR="${APPLIO_DIR:-$HOME/DevSpace/applio-lab}"
PYTHON_BIN="${PYTHON_BIN:-$APPLIO_DIR/.venv-rocm10/bin/python}"
GPU_ARCH="${GPU_ARCH:-gfx1030;gfx1031;gfx1032}"
BUILD_DIR="$REPO_DIR/build/v10"
mkdir -p "$BUILD_DIR"

if [ ! -x "$PYTHON_BIN" ]; then
    echo "ERROR: Python binary not found at $PYTHON_BIN (set PYTHON_BIN or APPLIO_DIR)" >&2
    exit 1
fi

IFS=';' read -r -a ARCHES <<< "${GPU_ARCH//,/;}"
ARCH_FLAGS=()
AUDIT_ARCH_FLAGS=()
for arch in "${ARCHES[@]}"; do
    case "$arch" in
        gfx1030|gfx1031|gfx1032) ;;
        *) echo "ERROR: unsupported RDNA2 architecture: $arch" >&2; exit 1 ;;
    esac
    ARCH_FLAGS+=("--offload-arch=$arch")
    AUDIT_ARCH_FLAGS+=("--arch" "$arch")
done

echo "Building Direct HIP fat kernel library ($GPU_ARCH)"
BUILD_LOG="$SRC_DIR/hip_build.log"
CPP_LOG="$SRC_DIR/cpp_build.log"
# Saving the actual per-target assembly lets the gate verify every code object
# in this single compilation, instead of inferring target coverage from totals.
pushd "$BUILD_DIR" >/dev/null
hipcc -O3 "${ARCH_FLAGS[@]}" -shared -fPIC -save-temps=obj \
    -Rpass-analysis=kernel-resource-usage \
    "$SRC_DIR/rdna2_applio_full.hip" \
    -o "$BUILD_DIR/librdna2_applio_full.so" \
    2>&1 | tee "$BUILD_LOG"
popd >/dev/null

echo "Building PyTorch C++ extension shim"
EXT_SUFFIX="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
PY_INC="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
TORCH_INCLUDES="$("$PYTHON_BIN" -c 'from torch.utils.cpp_extension import include_paths; print(" ".join("-I"+p for p in include_paths(device_type="cuda")))')"
TORCH_LIB="$("$PYTHON_BIN" -c 'from torch.utils.cpp_extension import library_paths; print(library_paths(device_type="cuda")[0])')"
TORCH_CXX11_ABI="$("$PYTHON_BIN" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
if [ -z "${ROCM_INC:-}" ]; then
    if [ -d "$ROCM_PATH/include/hip" ]; then
        ROCM_INC="$ROCM_PATH/include"
    else
        ROCM_INC="/usr/include"
    fi
fi
ROCM_LIB_FLAGS=()
if [ -d "$ROCM_PATH/lib" ]; then
    ROCM_LIB_FLAGS=("-L$ROCM_PATH/lib" "-Wl,-rpath,$ROCM_PATH/lib")
fi

# shellcheck disable=SC2086
g++ -O3 -shared -fPIC -std=c++17 \
    -D__HIP_PLATFORM_AMD__ -DUSE_ROCM \
    -D_GLIBCXX_USE_CXX11_ABI="$TORCH_CXX11_ABI" \
    -DTORCH_EXTENSION_NAME=applio_hip_cpp \
    -Wall -Wextra -Wno-unused-parameter \
    -I"$PY_INC" $TORCH_INCLUDES -I"$ROCM_INC" \
    "$SRC_DIR/applio_hip_cpp.cpp" \
    -L"$BUILD_DIR" -lrdna2_applio_full \
    -L"$TORCH_LIB" "${ROCM_LIB_FLAGS[@]}" -ltorch -ltorch_python -lc10 -lc10_hip -lhsa-runtime64 \
    -Wl,-rpath,'$ORIGIN' -Wl,-rpath,"$TORCH_LIB" \
    -o "$BUILD_DIR/applio_hip_cpp${EXT_SUFFIX}" \
    2>&1 | tee "$CPP_LOG"

"$PYTHON_BIN" -B "$REPO_DIR/bench/v10_verify_build.py" \
    --build-dir "$BUILD_DIR" "${AUDIT_ARCH_FLAGS[@]}" \
    --hip-log "$BUILD_LOG" --cpp-log "$CPP_LOG" \
    --output "$REPO_DIR/results/v10/build_manifest.json"

cp "$BUILD_DIR/librdna2_applio_full.so" "$SRC_DIR/librdna2_applio_full.so"
cp "$BUILD_DIR/applio_hip_cpp${EXT_SUFFIX}" "$SRC_DIR/applio_hip_cpp${EXT_SUFFIX}"
echo "Build complete"
ls -lh "$SRC_DIR/librdna2_applio_full.so" "$SRC_DIR/applio_hip_cpp${EXT_SUFFIX}"
