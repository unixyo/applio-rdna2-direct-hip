#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 /path/to/vanilla/Applio" >&2
    exit 2
fi

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TARGET_DIR="$(cd "$1" && pwd)"
PATCH_FILE="$REPO_DIR/patches/applio-3.6.5-hooks.patch"
OVERLAY_DIR="$REPO_DIR/overlay"

if [ ! -f "$TARGET_DIR/rvc/train/train.py" ] || [ ! -f "$TARGET_DIR/rvc/lib/algorithm/residuals.py" ]; then
    echo "ERROR: $TARGET_DIR does not look like an Applio checkout (missing rvc/train/train.py or residuals.py)." >&2
    exit 1
fi

echo "[1/3] Checking & applying minimal 2-file hook patch ($PATCH_FILE)..."
if git -C "$TARGET_DIR" apply --reverse --check "$PATCH_FILE" 2>/dev/null; then
    echo "      Patch already applied; skipping git apply."
else
    git -C "$TARGET_DIR" apply --check "$PATCH_FILE"
    git -C "$TARGET_DIR" apply "$PATCH_FILE"
    echo "      Patch applied cleanly."
fi

echo "[2/3] Installing self-authored MIT overlay modules (lab_hooks, fold_conv, rdna2_v08, rdna2_v10)..."
cp -a "$OVERLAY_DIR/." "$TARGET_DIR/"

echo "[3/3] Syntax-checking patched files and overlay modules..."
python3 -m py_compile \
    "$TARGET_DIR/rvc/train/train.py" \
    "$TARGET_DIR/rvc/lib/algorithm/residuals.py" \
    "$TARGET_DIR/rvc/train/lab_hooks.py" \
    "$TARGET_DIR/rvc/lib/algorithm/fold_conv.py" \
    "$TARGET_DIR/rvc/train/rdna2_v08/__init__.py" \
    "$TARGET_DIR/rvc/train/rdna2_v08/v08_direct_conv.py" \
    "$TARGET_DIR/rvc/train/rdna2_v08/v08_nonconv_opt.py" \
    "$TARGET_DIR/rvc/train/rdna2_v10/__init__.py" \
    "$TARGET_DIR/rvc/train/rdna2_v10/v08_direct_conv.py" \
    "$TARGET_DIR/rvc/train/rdna2_v10/v08_solver_select.py" \
    "$TARGET_DIR/rvc/train/rdna2_v10/v10_native_conv.py" \
    "$TARGET_DIR/rvc/train/rdna2_v10/v10_fused_resblock.py"

echo "[OK] Vanilla Applio overlay installed at $TARGET_DIR"
echo "Next:"
echo "  APPLIO_DIR=$TARGET_DIR $REPO_DIR/build.sh"
echo "  APPLIO_DIR=$TARGET_DIR $REPO_DIR/run-applio-hip.sh"
