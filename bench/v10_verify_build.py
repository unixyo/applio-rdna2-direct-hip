#!/usr/bin/env python3
"""Audit the actual saved device assembly from one RDNA2 fat-library build."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", type=Path, required=True)
    p.add_argument("--arch", action="append", required=True)
    p.add_argument("--hip-log", type=Path, required=True)
    p.add_argument("--cpp-log", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    paths = [a.build_dir, a.hip_log, a.cpp_log, a.output]
    if any(not x.resolve().is_relative_to(ROOT) for x in paths):
        p.error("all build artifacts must stay inside the repository")
    sha = lambda x: hashlib.sha256(x.read_bytes()).hexdigest()
    targets = {}
    for assembly in sorted(a.build_dir.rglob("*.s")):
        text = assembly.read_text()
        match = re.search(r'\.amdgcn_target\s+"[^"]*--(gfx[0-9a-z]+)', text)
        if not match or match[1] not in a.arch:
            continue
        arch = match[1]
        if arch in targets:
            raise RuntimeError(f"multiple assembly files for {arch}: {assembly}")
        kernels = re.findall(r"^\s*\.amdhsa_kernel\s+(\S+)", text, re.MULTILINE)
        values = {}
        for label in ("vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size"):
            values[label] = [int(v) for v in re.findall(r"\." + label + r":\s*(\d+)", text)]
        complete = bool(kernels) and all(len(v) == len(kernels) for v in values.values())
        targets[arch] = {
            "assembly": str(assembly.relative_to(ROOT)), "sha256": sha(assembly),
            "kernels": len(kernels), "complete_metadata": complete,
            "vgpr_spills": sum(v != 0 for v in values["vgpr_spill_count"]),
            "sgpr_spills": sum(v != 0 for v in values["sgpr_spill_count"]),
            "scratch_nonzero": sum(v != 0 for v in values["private_segment_fixed_size"]),
            "max_scratch_bytes": max(values["private_segment_fixed_size"], default=0),
            "pass": complete and all(not any(v) for v in values.values()),
        }
    warnings = {}
    for label, log in (("hip", a.hip_log), ("cpp", a.cpp_log)):
        warnings[label] = len(re.findall(r"\bwarning:", log.read_text(), re.IGNORECASE))
    report = {
        "schema": "applio_v10_fat_build",
        "requested_architectures": a.arch, "targets": targets,
        "warnings": warnings,
        "pass": set(targets) == set(a.arch) and all(v["pass"] for v in targets.values())
                and not any(warnings.values()),
        "binaries": {
            str(f.relative_to(ROOT)): sha(f)
            for f in [ROOT / "src/librdna2_applio_full.so", *sorted((ROOT / "src").glob("applio_hip_cpp*.so"))]
        },
        "source_sha256": {
            str(f.relative_to(ROOT)): sha(f)
            for f in sorted((ROOT / "src").iterdir())
            if f.suffix in {".cpp", ".h", ".hip"}
        },
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
