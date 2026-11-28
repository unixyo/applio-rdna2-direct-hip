"""Opt-in, read-only replay of prevalidated rocBLAS Half GEMM solutions.

Importing this module only imports the standard library. GPU/TunableOp setup
occurs exclusively in install_gemm_tuning(), called by the training installer
or the explicit operator-verification entry point.
"""
from __future__ import annotations

import atexit
import csv
import hashlib
import io
import os
from pathlib import Path
import shutil
import tempfile
import time

CSV_ENV = "APPLIO_HIP_TUNABLE_CSV"
_REPO_ROOT = Path(__file__).resolve().parents[1]
_FIXED_ENV = {
    "PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED": "0",
    "PYTORCH_TUNABLEOP_ROCBLAS_ENABLED": "1",
    "PYTORCH_TUNABLEOP_ROTATING_BUFFER_SIZE": "0",
    "PYTORCH_TUNABLEOP_VERBOSE": "0",
}
_STATE = None
_SOURCE_CSV_ABS: Path | None = None


def display_path(path) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(_REPO_ROOT))
    except ValueError:
        pass
    tmp_root = Path(tempfile.gettempdir()).resolve()
    try:
        return f"<tmpdir>/{p.relative_to(tmp_root)}"
    except ValueError:
        return p.name


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_manifest(path):
    """Inspect source bytes without importing torch or initializing the GPU."""
    p = Path(path)
    if not p.is_absolute():
        raise ValueError(f"{CSV_ENV} must be an absolute path: {p}")
    p = p.resolve(strict=True)
    raw = p.read_bytes()
    rows = [r for r in csv.reader(io.StringIO(raw.decode("utf-8"))) if r]
    validators, solutions = [], []
    for row in rows:
        if row[0] == "Validator":
            if len(row) != 3:
                raise ValueError(f"Malformed TunableOp validator: {row}")
            validators.append(row[1:])
        else:
            if (len(row) != 4 or
                    not row[0].startswith(("GemmTunableOp_Half_", "GemmStridedBatchedTunableOp_Half_")) or
                    not (row[2] == "Default" or row[2].startswith(
                        ("Gemm_Rocblas_", "GemmStridedBatched_Rocblas_")))):
                raise ValueError(f"Expected a rocBLAS Half GEMM solution row: {row}")
            solutions.append(row)
    if not validators or not solutions:
        raise ValueError("TunableOp CSV must contain validators and selected solutions")
    keys = [(r[0], r[1]) for r in solutions]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate TunableOp operation/signature keys in source CSV")
    if len(validators) != len({v[0] for v in validators}):
        raise ValueError("Duplicate TunableOp validator keys in source CSV")
    return {
        "source_csv": display_path(p), "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_bytes": len(raw), "source_validators": validators,
        "source_row_count": len(solutions), "source_solutions": solutions,
    }


def prepare_environment(env=None, *, enabled=None):
    """Remove inherited tuner's overrides before torch/TunableOp is first used.

    With no explicit enabled argument and no CSV, this is a no-op. The A/B
    harness supplies enabled=False for A and CSV-free B to enforce isolation.
    """
    target = os.environ if env is None else env
    requested = target.get(CSV_ENV, "")
    if enabled is None and not requested:
        return
    enabled = bool(requested) if enabled is None else bool(enabled)
    for key in list(target):
        if key.startswith("PYTORCH_TUNABLEOP_"):
            target.pop(key)
    target.update(_FIXED_ENV)
    if enabled:
        if not requested:
            raise ValueError("TunableOp replay was enabled without a CSV")
        p = Path(requested)
        if not p.is_absolute():
            raise ValueError(f"{CSV_ENV} must be an absolute path: {p}")
        target[CSV_ENV] = str(p.resolve(strict=True))
        # No ENABLED/TUNING environment overrides: explicit API state below
        # must remain authoritative, with no inherited auto-tuning at startup.
    else:
        target.pop(CSV_ENV, None)
        target.update({
            "PYTORCH_TUNABLEOP_ENABLED": "0",
            "PYTORCH_TUNABLEOP_TUNING": "0",
            "PYTORCH_TUNABLEOP_RECORD_UNTUNED": "0",
        })


def tuning_state():
    """Return actual replay flags and source hash for the current process."""
    if _STATE is None or _STATE["pid"] != os.getpid():
        return {"installed": False, "requested": bool(os.environ.get(CSV_ENV, ""))}
    import torch.cuda.tunable as tunable

    result = dict(_STATE)
    result["effective_flags"] = {
        "enabled": tunable.is_enabled(),
        "tuning_enabled": tunable.tuning_is_enabled(),
        "record_untuned_enabled": tunable.record_untuned_is_enabled(),
    }
    try:
        src_p = _SOURCE_CSV_ABS if _SOURCE_CSV_ABS is not None else (_REPO_ROOT / result["source_csv"])
        result["source_sha256_after"] = sha256_file(src_p)
    except OSError as exc:
        result["source_sha256_after"] = None
        result["source_read_error"] = str(exc)
    result["source_unchanged"] = result["source_sha256_after"] == result["source_sha256"]
    return result


def assert_readonly_state(state):
    if not state.get("installed"):
        if state.get("skipped") and state.get("v10_safe_fallback"):
            if state.get("effective_flags") != {
                "enabled": False, "tuning_enabled": False, "record_untuned_enabled": False
            }:
                raise RuntimeError("Skipped v10 tuning must leave replay and tuning disabled")
            return
        if state.get("requested"):
            raise RuntimeError("A TunableOp CSV was requested but replay was not installed")
        return
    if not state["source_unchanged"]:
        raise RuntimeError("Read-only TunableOp source CSV changed during execution")
    if state["effective_flags"] != {
        "enabled": True, "tuning_enabled": False, "record_untuned_enabled": False
    }:
        raise RuntimeError(f"TunableOp replay flags changed: {state['effective_flags']}")


def install_gemm_tuning(output_dir=None):
    """Load strictly validated solutions once, with tuning and recording off."""
    global _STATE, _SOURCE_CSV_ABS
    requested = os.environ.get(CSV_ENV, "")
    if not requested:
        return {"installed": False, "requested": False}
    if _STATE is not None and _STATE["pid"] == os.getpid():
        state = tuning_state()
        if display_path(requested) != state["source_csv"]:
            raise RuntimeError("Cannot replace a loaded TunableOp CSV in the same process")
        assert_readonly_state(state)
        return state
    prepare_environment()
    abs_csv = Path(os.environ[CSV_ENV]).resolve(strict=True)
    _SOURCE_CSV_ABS = abs_csv
    manifest = csv_manifest(abs_csv)

    import torch
    # An accidental explicit call in a DataLoader worker must not create a GPU
    # context. Training may itself be a spawned process, so process-name checks
    # would incorrectly exclude the real trainer.
    if torch.utils.data.get_worker_info() is not None:
        raise RuntimeError("TunableOp replay installation is forbidden in a DataLoader worker")
    import torch.cuda.tunable as tunable

    # Place TunableOp's mandatory automatic.csv writer in a process-private $TMPDIR
    # directory with automatic exit cleanup so results/ stays 100% unpolluted.
    private = Path(tempfile.mkdtemp(prefix=f"applio_tunable_{os.getpid()}_"))
    atexit.register(shutil.rmtree, private, True)
    automatic = private / "automatic.csv"
    # Never point the context's automatic writer at the immutable input CSV.
    tunable.set_filename(str(automatic), insert_device_ordinal=False)
    tunable.enable(False)
    tunable.tuning_enable(False)
    tunable.record_untuned_enable(False)
    tunable.set_rotating_buffer_size(0)
    v10 = os.environ.get("APPLIO_HIP_V10", "0") == "1"
    profile = None

    def skip_v10(reason):
        global _STATE
        _STATE = {
            **manifest, "installed": False, "requested": True, "pid": os.getpid(),
            "skipped": True, "v10_safe_fallback": True, "skip_reason": reason,
            "profile": profile, "loaded_row_count": 0,
            "automatic_output_csv": display_path(automatic),
            "torch_version": torch.__version__, "hip_version": torch.version.hip,
        }
        state = tuning_state()
        assert_readonly_state(state)
        print(f"[Applio v10] rocBLAS default selected: {reason}", flush=True)
        return state

    if v10:
        import applio_hip_cpp
        profile = dict(applio_hip_cpp.v10_profile())
        bundled_gfx1030 = (abs_csv.parent == (_REPO_ROOT / "src/tuning").resolve()
                            and abs_csv.name.startswith("gfx1030_"))
        if bundled_gfx1030 and not profile["flagship"]:
            return skip_v10("bundled solutions require gfx1030 / 80 CUs / 16 GiB flagship gear")
    runtime_validators = [list(v) for v in tunable.get_validators()]
    if (len(runtime_validators) != len(manifest["source_validators"]) or
            dict(runtime_validators) != dict(manifest["source_validators"])):
        if v10:
            return skip_v10("source/runtime TunableOp validators differ")
        raise RuntimeError("TunableOp source/runtime validator keys or values differ")
    if not tunable.read_file(str(abs_csv)):
        if v10:
            return skip_v10("TunableOp rejected the source CSV")
        raise RuntimeError("TunableOp source CSV failed strict runtime validator/load checks")
    loaded = [list(r) for r in tunable.get_results()]
    expected = {(r[0], r[1]): r[2] for r in manifest["source_solutions"]}
    observed = {(r[0], r[1]): r[2] for r in loaded}
    if observed != expected or len(loaded) != len(expected):
        raise RuntimeError("TunableOp loaded solutions differ from the requested source CSV")
    if sha256_file(abs_csv) != manifest["source_sha256"]:
        raise RuntimeError("TunableOp source CSV changed while being loaded")
    tunable.enable(True)
    _STATE = {
        **manifest, "installed": True, "requested": True, "pid": os.getpid(),
        "runtime_validators": runtime_validators,
        "loaded_row_count": len(loaded), "loaded_solutions": loaded,
        "automatic_output_csv": display_path(automatic),
        "effective_environment": {k: v for k, v in os.environ.items()
                                  if k.startswith("PYTORCH_TUNABLEOP_")},
        "torch_version": torch.__version__, "hip_version": torch.version.hip,
        "profile": profile,
        "compute_contract": "rocBLAS Half inputs/output with FP32 GEMM accumulation",
    }
    state = tuning_state()
    assert_readonly_state(state)
    return state
