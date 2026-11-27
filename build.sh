#!/bin/bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$REPO_DIR/src"
APPLIO_DIR="${APPLIO_DIR:-$HOME/DevSpace/applio-lab}"
PYTHON_BIN="${PYTHON_BIN:-$APPLIO_DIR/.venv-rocm10/bin/python}"
GPU_ARCH="${GPU_ARCH:-gfx1030}"

if [ ! -x "$PYTHON_BIN" ]; then
    echo "ERROR: Python binary not found at $PYTHON_BIN (set PYTHON_BIN or APPLIO_DIR)" >&2
    exit 1
fi

echo "=== [1/2] Building Direct HIP kernel library ($GPU_ARCH) ==="
BUILD_LOG="$SRC_DIR/hip_build.log"
hipcc -O3 --offload-arch="$GPU_ARCH" -shared -fPIC \
    -Rpass-analysis=kernel-resource-usage \
    "$SRC_DIR/rdna2_applio_full.hip" \
    -o "$SRC_DIR/librdna2_applio_full.so" \
    2>&1 | tee "$BUILD_LOG"

N_KERNELS=$(grep -c "Function Name:" "$BUILD_LOG" || true)
N_VGPR_SPILL=$(grep -E "VGPRs Spill: [1-9]" "$BUILD_LOG" | wc -l || true)
N_SGPR_SPILL=$(grep -E "SGPRs Spill: [1-9]" "$BUILD_LOG" | wc -l || true)
N_SCRATCH=$(grep -E "ScratchSize \[bytes/lane\]: [1-9]" "$BUILD_LOG" | wc -l || true)
N_WARN=$(grep -i "warning:" "$BUILD_LOG" | wc -l || true)
echo "HIP summary: kernels=$N_KERNELS vgpr_spills=$N_VGPR_SPILL sgpr_spills=$N_SGPR_SPILL scratch_gt0=$N_SCRATCH warnings=$N_WARN"

if [ "$N_VGPR_SPILL" -ne 0 ] || [ "$N_SGPR_SPILL" -ne 0 ] || [ "$N_SCRATCH" -ne 0 ] || [ "$N_WARN" -ne 0 ]; then
    echo "ERROR: Build quality gate failed (spills, scratch, or warnings > 0)" >&2
    exit 1
fi

echo "=== [2/2] Building PyTorch C++ extension shim ==="
EXT_SUFFIX="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
PY_INC="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
TORCH_INCLUDES="$("$PYTHON_BIN" -c 'from torch.utils.cpp_extension import include_paths; print(" ".join("-I"+p for p in include_paths(device_type="cuda")))')"
TORCH_LIB="$("$PYTHON_BIN" -c 'from torch.utils.cpp_extension import library_paths; print(library_paths(device_type="cuda")[0])')"
TORCH_CXX11_ABI="$("$PYTHON_BIN" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"
ROCM_INC="${ROCM_INC:-/usr/include}"

# shellcheck disable=SC2086
g++ -O3 -shared -fPIC -std=c++17 \
    -D__HIP_PLATFORM_AMD__ -DUSE_ROCM \
    -D_GLIBCXX_USE_CXX11_ABI="$TORCH_CXX11_ABI" \
    -DTORCH_EXTENSION_NAME=applio_hip_cpp \
    -Wall -Wextra -Wno-unused-parameter \
    -I"$PY_INC" $TORCH_INCLUDES -I"$ROCM_INC" \
    "$SRC_DIR/applio_hip_cpp.cpp" \
    -L"$SRC_DIR" -lrdna2_applio_full \
    -L"$TORCH_LIB" -ltorch -ltorch_python -lc10 -lc10_hip \
    -Wl,-rpath,'$ORIGIN' -Wl,-rpath,"$TORCH_LIB" \
    -o "$SRC_DIR/applio_hip_cpp${EXT_SUFFIX}"

echo "=== Build complete ==="
ls -lh "$SRC_DIR/librdna2_applio_full.so" "$SRC_DIR/applio_hip_cpp${EXT_SUFFIX}"
