"""Shared v9 audit helpers; torch comparisons import lazily and never initialize HIP."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time

REPO_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_DIR / "src"
V8_ON = (
    "APPLIO_HIP_IMPLICIT", "APPLIO_HIP_DW_MULTIR", "APPLIO_HIP_WN_FUSED",
    "APPLIO_HIP_WN_ALL", "APPLIO_HIP_CAST_FUSED", "APPLIO_HIP_CPP_AUTOGRAD",
    "APPLIO_HIP_GCONV_V8", "APPLIO_HIP_CONV_TRANSPOSE", "APPLIO_HIP_C32_IMPLICIT",
    "APPLIO_HIP_WINOGRAD", "APPLIO_HIP_WINOGRAD_Q11", "APPLIO_HIP_WINOGRAD_UREUSE",
    "APPLIO_HIP_FUSED_UNSCALE_NORM",
)
V8_OFF = (
    "APPLIO_HIP_ADAMW_ZIV", "APPLIO_HIP_DW_V8",
    "APPLIO_HIP_WINOGRAD_S3", "APPLIO_HIP_WINOGRAD_S3_MASK",
)
SAFETY_ENV = {
    "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1": "0",
    "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53": "0",
    "MIOPEN_FIND_MODE": "FAST",
    "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}


def inside_repo(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(REPO_DIR):
        raise RuntimeError(f"v9 writable path escapes isolated repository: {path} -> {resolved}")
    return resolved


def isolated_environment(env, directory: Path) -> dict:
    """Put framework caches/tempfiles in the approved workspace, without changing HOME."""
    directory = inside_repo(directory)
    values = dict(SAFETY_ENV)
    paths = {
        "TMPDIR": directory / "tmp",
        "XDG_CACHE_HOME": directory / "cache",
        "XDG_CONFIG_HOME": directory / "config",
        "TORCHINDUCTOR_CACHE_DIR": directory / "cache/torchinductor",
        "MIOPEN_USER_DB_PATH": Path(env.get("MIOPEN_USER_DB_PATH", str(directory / "miopen_db"))),
        "TORCH_HOME": directory / "cache/torch",
        "TRITON_CACHE_DIR": directory / "cache/triton",
        "NUMBA_CACHE_DIR": directory / "cache/numba",
        "MIOPEN_CUSTOM_CACHE_DIR": directory / "cache/miopen",
    }
    for key, path in paths.items():
        inside_repo(path).mkdir(parents=True, exist_ok=True)
        values[key] = str(path)
    env.update(values)
    return values


def preset_environment(preset: str, inherited=None) -> dict:
    """Frozen v8 switches; v9-specific choices are supplied by the kernel dispatcher."""
    inherited = os.environ if inherited is None else inherited
    if preset not in ("v1", "v8", "v9"):
        raise ValueError(preset)
    result = {k: "0" for k in V8_ON + V8_OFF}
    result.update({
        "APPLIO_HIP_V7": "0",
        "APPLIO_HIP_V8": "1" if preset == "v8" else "0",
        "APPLIO_HIP_V9": "1" if preset == "v9" else "0",
        "APPLIO_DIRECT_HIP": "0" if preset == "v1" else "1",
    })
    if preset != "v1":
        result.update({k: "1" for k in V8_ON})
        csv_name = "gfx1030_torch211_rocblas56_v9.csv" if preset == "v9" else "gfx1030_torch211_rocblas56_v8.csv"
        result["APPLIO_HIP_TUNABLE_CSV"] = str(SRC_DIR / "tuning" / csv_name)
    else:
        result["APPLIO_HIP_TUNABLE_CSV"] = ""
    for key, value in inherited.items():
        if key.startswith("APPLIO_HIP_V9_"):
            result[key] = value if preset == "v9" else "0"
    return result


def gpu_idle_gate(label: str, limit_mib: int, wait_seconds: float = 0.0) -> dict:
    """Read sysfs, without touching HIP; a busy GPU fails closed."""
    path = Path("/sys/class/drm/card1/device/mem_info_vram_used")
    deadline = time.monotonic() + wait_seconds
    while True:
        used = int(path.read_text().strip())
        if used < limit_mib * 1024 * 1024:
            return {"label": label, "vram_bytes": used, "limit_mib": limit_mib, "pass": True}
        if time.monotonic() >= deadline:
            raise RuntimeError(f"{label}: GPU VRAM {used / 2**20:.2f} MiB is not below {limit_mib} MiB")
        time.sleep(0.25)


def frozen_artifacts() -> dict:
    """Exact source/binary/preset identity across sequential worker processes."""
    paths = sorted(p for p in SRC_DIR.rglob("*") if p.is_file() and
                   p.suffix in (".so", ".hip", ".h", ".hpp", ".cpp", ".py", ".csv"))
    paths += [REPO_DIR / "build.sh", REPO_DIR / "run-applio-hip.sh"]
    paths += sorted((REPO_DIR / "bench").glob("*.py"))
    return {str(p.relative_to(REPO_DIR)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def raw_bit_equal(a, b) -> bool:
    """Compare tensor value bytes, including signed zero; support scalar/None outputs."""
    import torch
    if a is None or b is None:
        return a is None and b is None
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    # Flatten before reinterpreting: dtype views cannot reinterpret a 0-D scalar.
    aa = a.detach().contiguous().reshape(-1).view(torch.uint8)
    bb = b.detach().contiguous().reshape(-1).view(torch.uint8)
    return bool(torch.equal(aa, bb))


def finite_raw_bit_equal(a, b) -> bool:
    """Raw-byte equality plus a finite gate, so identical NaN bits never pass."""
    import torch
    return (raw_bit_equal(a, b) and
            (a is None or bool(torch.isfinite(a).all() and torch.isfinite(b).all())))


def raw_bit_mismatch(a, b) -> dict:
    """Small failure-only diagnostic; preserve the actual differing bit patterns."""
    import torch
    result = {"actual_dtype": str(a.dtype), "reference_dtype": str(b.dtype),
              "actual_shape": list(a.shape), "reference_shape": list(b.shape),
              "raw_bit_pass": raw_bit_equal(a, b),
              "finite_pass": bool(torch.isfinite(a).all() and torch.isfinite(b).all())}
    if a.shape == b.shape and a.dtype == b.dtype and a.device == b.device:
        aa, bb = a.detach().contiguous().reshape(-1), b.detach().contiguous().reshape(-1)
        ab, rb = aa.view(torch.uint8).reshape(-1, a.element_size()), bb.view(torch.uint8).reshape(-1, b.element_size())
        different = (ab != rb).any(dim=1)
        result["differing_elements"] = int(different.sum().item())
        result["max_abs"] = float((aa.double() - bb.double()).abs().max().item()) if aa.numel() else 0.0
        if result["differing_elements"]:
            index = int(different.nonzero()[0].item())
            result.update({"first_flat_index": index,
                           "actual_value": repr(aa[index].item()), "reference_value": repr(bb[index].item()),
                           "actual_bytes_hex": bytes(ab[index].cpu().tolist()).hex(),
                           "reference_bytes_hex": bytes(rb[index].cpu().tolist()).hex()})
    return result


def raw_bit_cpu_selfcheck() -> dict:
    """CPU-only proof that +0/-0 differ for FP16/32/64, including 0-D scalars."""
    import torch
    rows = []
    for dtype in (torch.float16, torch.float32, torch.float64):
        positive, negative = torch.tensor(0.0, dtype=dtype), torch.tensor(-0.0, dtype=dtype)
        noncontiguous = torch.arange(12, dtype=dtype).reshape(3, 4).t()
        nan = torch.tensor(float("nan"), dtype=dtype)
        row = {"dtype": str(dtype), "signed_zero_distinguished": not raw_bit_equal(positive, negative),
               "same_scalar_bits_equal": finite_raw_bit_equal(negative, negative.clone()),
               "noncontiguous_equal": finite_raw_bit_equal(noncontiguous, noncontiguous.contiguous()),
               "nan_rejected_by_finite_gate": not finite_raw_bit_equal(nan, nan.clone())}
        assert all(v for k, v in row.items() if k != "dtype"), row
        rows.append(row)
    assert raw_bit_equal(None, None) and not raw_bit_equal(None, positive)
    return {"raw_bit_pass": True, "device": "cpu", "cases": rows}
