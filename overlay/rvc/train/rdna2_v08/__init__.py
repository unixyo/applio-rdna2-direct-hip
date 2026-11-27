"""RDNA2 (RX 6900 XT, gfx1030) v0.8 training speedups. Opt-in: APPLIO_RDNA2_V08=1.

What it turns on (the same "B" configuration that was measured, 100 epochs x 3 runs):
  * MIOpen user FindDb with 30 re-selected solver entries (miopen_db_seed/, MIOpen 3.6.0
    8d1ae90e = .venv-rocm10). Copied once to miopen_db/ and used through
    MIOPEN_USER_DB_PATH, unless that variable is already set.
  * Direct Triton Conv1d kernels for 21 exact shapes / 56 directions (dispatch.json).
    Any other shape, dtype, layout or GPU falls through to the native Conv1d.
  * Non-conv: D AdamW single-tensor, gather slice_segments, foreach grad norm,
    no torch.cuda.empty_cache() between epochs.

Measured on voice_model_A (40k HiFi-GAN, KLM49 pretrain, fp16, batch 8, FIND_MODE=FAST):
100 epochs 25m40s -> 22m00s, blind listening A/B/C indistinguishable (2026-11-08).
The kernel shapes match batch 8 / 40 kHz / HiFi-GAN with APPLIO_DILATION_FOLD unset;
other settings run, but mostly on native paths.

Sources (byte-identical copies):
  <research-dir>/rdna2-ops/v08_direct_conv.py, v08_nonconv_opt.py,
  results/applio_v08/direct_selected_final/dispatch.json,
  results/applio_v08/solver_selected_final_db/. See SOURCE.md.
"""

import importlib.util
import os
import shutil
from pathlib import Path

_DIR = Path(__file__).resolve().parent
ENABLED = os.environ.get("APPLIO_RDNA2_V08", "0") == "1"

_NONCONV_ENV = {
    "APPLIO_RDNA2_ADAMW": "native",
    "APPLIO_RDNA2_ADAMW_G": "native",
    "APPLIO_RDNA2_ADAMW_D": "single",
    "APPLIO_RDNA2_SLICE_GATHER": "1",
    "APPLIO_RDNA2_GRAD_NORM": "foreach",
    "APPLIO_RDNA2_D_WN_CACHE": "0",
    "APPLIO_RDNA2_SKIP_EMPTY_CACHE": "1",
}

_state = {}

# Everything here was validated with torch 2.11.0+rocm10.0.0 (MIOpen 3.6.0 8d1ae90e,
# Triton 3.8.0) from .venv-rocm10. .venv (torch +rocm7.2, MIOpen 3.5.1) also ships a
# Triton, so check the torch build itself.
_VALIDATED_TORCH = "2.11.0+rocm10.0.0"


def _unsupported_reason():
    import torch

    if torch.__version__ != _VALIDATED_TORCH:
        return f"validated only with torch {_VALIDATED_TORCH} (.venv-rocm10), found {torch.__version__}"
    if importlib.util.find_spec("triton") is None:
        return "Triton is not installed"
    return ""


def prepare_env():
    """Run before MIOpen is first used (train.py import time)."""
    if not ENABLED:
        return
    reason = _unsupported_reason()
    if reason:
        _state["disabled"] = reason
        return
    for key, value in _NONCONV_ENV.items():
        os.environ.setdefault(key, value)
    os.environ.setdefault("APPLIO_RDNA2_DIRECT_CONV", "1")
    if "MIOPEN_USER_DB_PATH" not in os.environ:
        db = _DIR / "miopen_db"
        if not db.exists():
            shutil.copytree(_DIR / "miopen_db_seed", db)
        os.environ["MIOPEN_USER_DB_PATH"] = str(db)


def install(train_module):
    """Run inside the training process, before the models and optimizers are built."""
    if not ENABLED or "nonconv" in _state:
        return
    try:
        import torch

        reason = _state.get("disabled") or _unsupported_reason()
        if reason:
            raise RuntimeError(reason)
        if not torch.cuda.is_available() or torch.version.hip is None:
            raise RuntimeError("needs a ROCm GPU")
        arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
        if not arch.startswith("gfx1030"):
            raise RuntimeError(f"tuned for gfx1030, found {arch}")
        from . import v08_direct_conv, v08_nonconv_opt
    except Exception as exc:  # missing Triton (.venv rocm7.2), other GPU, ...
        _state["disabled"] = str(exc)
        print(f"[rdna2_v08] disabled, native training: {exc}")
        return
    _state["nonconv"] = v08_nonconv_opt.apply(train_module)
    _state["hits"] = {}
    ctx = v08_direct_conv.measured_dispatch(_DIR / "dispatch.json", hits=_state["hits"])
    ctx.__enter__()
    _state["dispatch"] = ctx
    print(
        f"[rdna2_v08] enabled: MIOPEN_USER_DB_PATH={os.environ.get('MIOPEN_USER_DB_PATH')} "
        f"direct_conv={os.environ.get('APPLIO_RDNA2_DIRECT_CONV')} "
        f"adamw_d={os.environ.get('APPLIO_RDNA2_ADAMW_D')}"
    )


def report_epoch(epoch):
    """One line per epoch so the log shows whether the direct kernels actually ran."""
    hits = _state.get("hits")
    if hits is None:
        return
    print(f"[rdna2_v08] epoch={epoch} direct_conv_shapes={len(hits)}/21 calls={sum(hits.values())}")
