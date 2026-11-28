"""Shared isolated v10 harness policy; imported without initializing HIP."""
from __future__ import annotations
import os
from pathlib import Path
from v9_harness_common import (
    REPO_DIR, SRC_DIR, V8_ON, V8_OFF, SAFETY_ENV, inside_repo,
    isolated_environment as _isolated_environment, gpu_idle_gate,
    frozen_artifacts, raw_bit_equal, finite_raw_bit_equal, raw_bit_mismatch,
    raw_bit_cpu_selfcheck, preset_environment as _v9_preset,
)

def isolated_environment(env, directory: Path):
    values = _isolated_environment(env, directory)
    extra = {
        "HIP_CACHE_DIR": directory / "cache/hip",
        "HF_HOME": directory / "cache/huggingface",
        "NUMBA_CACHE_DIR": directory / "cache/numba",
    }
    for name, path in extra.items():
        inside_repo(path).mkdir(parents=True, exist_ok=True)
        values[name] = str(path)
    values.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    env.update(values)
    return values

def preset_environment(preset: str, inherited=None) -> dict:
    inherited = os.environ if inherited is None else inherited
    if preset not in ("v1", "v8", "v9", "v10"):
        raise ValueError(preset)
    result = _v9_preset("v9" if preset == "v10" else preset, inherited)
    result["APPLIO_HIP_V10"] = "1" if preset == "v10" else "0"
    for key, value in inherited.items():
        if key.startswith("APPLIO_HIP_V10_"):
            result[key] = value if preset == "v10" else "0"
    return result
