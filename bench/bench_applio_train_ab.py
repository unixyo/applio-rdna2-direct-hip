"""Formal reproducible real operating applio-lab/core.py train A/B & ABBA harness (v6.2).

  Arm A: Operating v1.0 (B+native, APPLIO_RDNA2_V08=1, APPLIO_RDNA2_V10=1, FUSION=0)
  Arm B: Operating v1.0 + Direct HIP v6.2 + C++ Shim

Audit-hardened guarantees:
  - Zero modifications to ~/DevSpace/applio-lab/ (full SHA-256 manifest before & after).
  - Clears stale training_state.json before each run; verifies fresh file, exported model log,
    and child completion.
  - Reports nonfinite_losses separately from AMP grad backoff counts (d_nonfinite_grads, g_nonfinite_grads).
  - Records exact SHA-256 manifest of hip .so, cpp shim .so, and hook .py.
  - Supports --only {abba, both, base, hip, profile_hip}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

from v10_harness_common import (
    frozen_artifacts, gpu_idle_gate, inside_repo, isolated_environment, preset_environment,
)

REPO_DIR = Path(__file__).resolve().parent.parent
HIP_DIR = REPO_DIR / "src"
sys.path.insert(0, str(HIP_DIR))
from applio_gemm_tuning import CSV_ENV, csv_manifest, display_path, prepare_environment

APP = Path(os.environ.get("APPLIO_DIR", str(Path.home() / "DevSpace/applio-lab")))
SOURCE_APP = Path(os.environ.get("APPLIO_SOURCE_DIR", os.environ.get("APPLIO_SOURCE_AUDIT_DIR", str(APP))))
PY = Path(os.environ.get("PYTHON_BIN", str(APP / ".venv-rocm10/bin/python")))
REQUIRE_ISOLATION = os.environ.get("APPLIO_HIP_REQUIRE_ISOLATION") == "1"
CANDIDATE_ENV_KEYS = (
    "APPLIO_HIP_V9", "APPLIO_HIP_V10",
    "APPLIO_HIP_IMPLICIT", "APPLIO_HIP_DW_MULTIR",
    "APPLIO_HIP_WN_FUSED", "APPLIO_HIP_WN_ALL",
    "APPLIO_HIP_CAST_FUSED", "APPLIO_HIP_CPP_AUTOGRAD",
    "APPLIO_HIP_WINOGRAD", "APPLIO_HIP_WINOGRAD_Q11", "APPLIO_HIP_WINOGRAD_UREUSE",
    "APPLIO_HIP_ADAMW_ZIV", "APPLIO_HIP_GCONV_V8",
    "APPLIO_HIP_CONV_TRANSPOSE", "APPLIO_HIP_C32_IMPLICIT",
    "APPLIO_HIP_DW_V8", "APPLIO_HIP_WINOGRAD_S3",
    "APPLIO_HIP_WINOGRAD_S3_MASK", "APPLIO_HIP_FUSED_UNSCALE_NORM",
)


def sha(p: Path) -> str:
    digest = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_csv_hash(path):
    if not path:
        return None
    try:
        return sha(Path(path))
    except OSError:
        return None


def tracked_hashes() -> dict[str, str | None]:
    """Fingerprint every Git-tracked runtime file using sanitized relative keys."""
    raw = subprocess.check_output(["git", "-C", str(SOURCE_APP), "ls-files", "-z"])
    rel_names = [os.fsdecode(name) for name in raw.split(b"\0") if name]
    if not rel_names:
        raise RuntimeError("No tracked runtime files found in APPLIO_DIR")
    hashes = {}
    for rel in rel_names:
        p = SOURCE_APP / rel
        key = f"<applio_dir>/{rel}"
        if p.is_symlink():
            hashes[key] = hashlib.sha256(os.fsencode(os.readlink(p))).hexdigest()
        else:
            hashes[key] = sha(p) if p.is_file() else None
    return hashes


def artifact_manifest() -> dict[str, object]:
    cpp_sos = sorted(HIP_DIR.glob("applio_hip_cpp*.so"))
    return {
        "hip_src_sha256": sha(HIP_DIR / "rdna2_applio_full.hip"),
        "hip_so_sha256": sha(HIP_DIR / "librdna2_applio_full.so"),
        "cpp_src_sha256": sha(HIP_DIR / "applio_hip_cpp.cpp"),
        "cpp_so_sha256": sha(cpp_sos[0]) if cpp_sos else None,
        "hook_py_sha256": sha(HIP_DIR / "applio_hip_hook.py"),
        "cast_fusion_py_sha256": sha(HIP_DIR / "applio_cast_fusion.py"),
        "gemm_tuning_py_sha256": sha(HIP_DIR / "applio_gemm_tuning.py"),
        "sitecustomize_sha256": sha(HIP_DIR / "hip_inject/sitecustomize.py"),
        "harness_sha256": sha(Path(__file__)),
        "source_files": {
            str(p.relative_to(REPO_DIR)): sha(p)
            for p in sorted(HIP_DIR.rglob("*"))
            if p.is_file() and p.suffix in {".hip", ".cpp", ".h", ".hpp", ".inc", ".py"}
        },
        "build_script_sha256": sha(REPO_DIR / "build.sh"),
        "frozen_all_sources_and_presets": frozen_artifacts(),
    }


def verify_saved_models(log_txt: str, model_dir: Path, epochs: int) -> list[dict]:
    """Load the actual exports on CPU before temporary model cleanup."""
    import torch

    torch.set_num_threads(1)
    root = model_dir.resolve()
    records = []
    for saved_path, saved_epoch, saved_step in re.findall(
        r"Saved model '([^']+)' \(epoch (\d+) and step (\d+)\)", log_txt
    ):
        if int(saved_epoch) != epochs:
            continue
        p = Path(saved_path)
        if not p.is_absolute():
            p = APP / p
        p = p.resolve()
        if not p.is_relative_to(root) or not p.is_file():
            raise RuntimeError(f"Saved-model log does not name an existing run export: {p}")
        payload = torch.load(p, map_location="cpu", weights_only=True)
        weights = payload.get("weight") if isinstance(payload, dict) else None
        if not isinstance(weights, dict) or not weights:
            raise RuntimeError(f"Export has no weight dictionary: {p}")
        if int(payload.get("epoch", -1)) != epochs or int(payload.get("step", -1)) != int(saved_step):
            raise RuntimeError(f"Export epoch/step metadata mismatches its log: {p}")
        if any(not isinstance(t, torch.Tensor) or not torch.isfinite(t).all().item()
               for t in weights.values()):
            raise RuntimeError(f"Export contains missing or nonfinite weights: {p}")
        records.append({
            "filename": str(p.relative_to(root)), "sha256": sha(p),
            "bytes": p.stat().st_size, "weight_tensors": len(weights),
            "epoch": int(saved_epoch), "step": int(saved_step),
            "loaded_on_cpu": True, "all_weights_finite": True,
        })
    return records


def run_arm(name: str, enable_hip: bool, epochs: int, out_dir: Path,
            profile_at: int = 0, extra_env: dict[str, str] | None = None,
            preset: str | None = None) -> dict:
    if REQUIRE_ISOLATION or preset is not None:
        inside_repo(APP)
        inside_repo(APP / "logs")
        inside_repo(out_dir)
    model_name = f"hipab_{name}_{int(time.time())}"
    model_dir = APP / "logs" / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale state file so we can never accidentally read an old run
    st_path = out_dir / "training_state.json"
    if st_path.exists():
        st_path.unlink()
    model_dir.mkdir(parents=False, exist_ok=False)
    for fn in ("config.json", "filelist.txt"):
        shutil.copyfile(APP / "logs/voice_model_A" / fn, model_dir / fn)
    miopen_db = out_dir / "miopen_db"
    if miopen_db.exists():
        shutil.rmtree(miopen_db)
    shutil.copytree(APP / "rvc/train/rdna2_v08/miopen_db_seed", miopen_db)

    env = os.environ.copy()
    for k in ("APPLIO_V10_OUTPUT", "APPLIO_V10_FUSION_SELECTION", "APPLIO_V10_NATIVE_SELECTION",
              "APPLIO_DILATION_FOLD", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    env.update({
        "APPLIO_RDNA2_V08": "1",
        "APPLIO_RDNA2_V10": "1",
        "APPLIO_RDNA2_V10_FUSION": "0",
        "APPLIO_WORKER_NO_GPU": "1",
        "APPLIO_PROFILE_AT": str(profile_at),
        "APPLIO_PROFILE_STEPS": "5",
        "APPLIO_AMP_LOG": "0",
        "APPLIO_COMPILE": "",
        "APPLIO_HIP_AB_OUTPUT": str(out_dir),
        "APPLIO_HIP_MODEL_INFO_FALLBACK": str(APP / "logs/voice_model_A/model_info.json"),
        "APPLIO_DIRECT_HIP": "1" if enable_hip else "0",
        "MIOPEN_USER_DB_PATH": str(miopen_db),
        "MIOPEN_FIND_MODE": "FAST",
        "MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1": "0",
        "MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53": "0",
        "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": str(HIP_DIR / "hip_inject") + os.pathsep + str(HIP_DIR),
    })
    if preset is not None:
        env.update(preset_environment(preset, env))
    if extra_env:
        env.update(extra_env)
    cache_environment = isolated_environment(env, REPO_DIR / "runtime/harness")
    requested_candidate_env = {k: env.get(k, "0") for k in CANDIDATE_ENV_KEYS}
    # Candidate switches are process-local and must never alter arm A.
    for k in CANDIDATE_ENV_KEYS:
        env[k] = requested_candidate_env[k] if enable_hip else "0"
    env["APPLIO_DIRECT_HIP"] = "1" if enable_hip else "0"
    candidate_env = {k: env[k] for k in CANDIDATE_ENV_KEYS}
    candidate_env.update({k: v for k, v in env.items() if k.startswith(("APPLIO_HIP_V9_", "APPLIO_HIP_V10_"))})
    requested_tunable_csv = env.get(CSV_ENV, "")
    # Clean every inherited TunableOp override before torch is imported in the
    # child. A always has no CSV and explicit enable/tuning/recording off.
    prepare_environment(env, enabled=enable_hip and bool(requested_tunable_csv))
    effective_tunable_csv = env.get(CSV_ENV, "")
    expected_tunable = csv_manifest(effective_tunable_csv) if effective_tunable_csv else None
    tunable_env = {k: v for k, v in env.items() if k.startswith("PYTORCH_TUNABLEOP_")}

    cmd = [
        str(PY), "core.py", "train",
        "--model-name", model_name,
        "--vocoder", "HiFi-GAN",
        "--save-every-epoch", "100",
        "--total-epoch", str(epochs),
        "--sample-rate", "40000",
        "--batch-size", "8",
        "--gpu", "0",
        "--pretrained",
        "--custom-pretrained",
        "--g-pretrained-path", str(APP / "rvc/models/pretraineds/custom/G_KLM_HFG_40k.pth"),
        "--d-pretrained-path", str(APP / "rvc/models/pretraineds/custom/D_KLM_HFG_40k.pth"),
        "--index-algorithm", "Auto",
    ]
    print(f"\n>>> RUNNING ARM [{name}] hip={enable_hip} epochs={epochs} profile_at={profile_at}", flush=True)
    expected_artifacts = artifact_manifest()
    launch_manifest = {
        "arm": name, "enable_hip": enable_hip, "profile_at": profile_at, "preset": preset,
        "cache_environment": cache_environment,
        "candidate_env_requested": requested_candidate_env,
        "candidate_env_effective": candidate_env,
        "artifact_manifest": expected_artifacts,
        "tunable_csv_requested": display_path(requested_tunable_csv) if requested_tunable_csv else "",
        "tunable_csv_effective": display_path(effective_tunable_csv) if effective_tunable_csv else "",
        "tunable_environment": tunable_env,
        "tunable_source_manifest": expected_tunable,
    }
    (out_dir / "launch_manifest.json").write_text(json.dumps(launch_manifest, indent=2) + "\n")
    gpu_before = gpu_idle_gate(f"{name}: before", 100)
    t0 = time.perf_counter()
    try:
        with (out_dir / "run.log").open("w") as logf:
            rc = subprocess.call(cmd, cwd=APP, env=env, stdout=logf, stderr=subprocess.STDOUT)
        wall = time.perf_counter() - t0
        gpu_after = gpu_idle_gate(f"{name}: after", 50, wait_seconds=10.0)
        log_txt = (out_dir / "run.log").read_text(errors="ignore")
        saved_models = verify_saved_models(log_txt, model_dir, epochs)
    finally:
        if model_dir.exists():
            shutil.rmtree(model_dir, ignore_errors=True)

    saved_model_ok = bool(saved_models)
    st = json.loads(st_path.read_text()) if st_path.exists() else {}
    eps = st.get("epochs", [])
    if preset is not None:
        # Do not allow missing fields or duplicated epoch records to count as a pass.
        if [e.get("epoch") for e in eps] != list(range(1, epochs + 1)):
            raise RuntimeError(f"Arm {name}: missing/duplicated/out-of-order epoch records")
        for e in eps:
            if not math.isfinite(e.get("seconds", float("nan"))) or e["seconds"] <= 0:
                raise RuntimeError(f"Arm {name}: invalid epoch time: {e}")
            if e.get("steps") != 31:
                raise RuntimeError(f"Arm {name}: expected 31 steps/epoch: {e}")
            if "nonfinite_losses" not in e or e["nonfinite_losses"] != 0:
                raise RuntimeError(f"Arm {name}: missing/nonzero nonfinite-loss count: {e}")
            if any(not isinstance(e.get(k), (int, float)) or not math.isfinite(e[k])
                   for k in ("last_loss_d", "last_loss_g", "last_mel")):
                raise RuntimeError(f"Arm {name}: final epoch losses are missing or nonfinite")
        steps = st.get("steps", [])
        if len(steps) != 31 * epochs:
            raise RuntimeError(f"Arm {name}: not all training step records were exported")
        for e in eps:
            epoch_steps = [s for s in steps if s.get("epoch") == e["epoch"]]
            if len(epoch_steps) != 31:
                raise RuntimeError(f"Arm {name}: epoch {e['epoch']} does not have 31 raw steps")
        for step in steps:
            if any(not isinstance(step.get(k), (int, float)) or not math.isfinite(step[k])
                   for k in ("loss_d", "loss_g", "mel", "fm", "kl", "adv")):
                raise RuntimeError(f"Arm {name}: nonfinite/missing raw loss at step {step.get('step')}")
    steady_raw = [e["seconds"] for e in eps if e["epoch"] >= 3]
    med = statistics.median(steady_raw) if steady_raw else None
    res = {
        "arm": name,
        "enable_hip": enable_hip,
        "preset": preset,
        "gpu_exclusivity": {"before": gpu_before, "after": gpu_after},
        "candidate_env_requested": requested_candidate_env,
        "candidate_env_effective": candidate_env,
        "hook_flags_observed": {
            k: st.get(k) for k in (
                "enable_hip", "enable_conv", "enable_implicit", "enable_dw_multir",
                "enable_wn_fused", "enable_wn_all", "enable_cast_fused", "enable_cpp_autograd",
                "enable_adamw_ziv", "enable_gconv_v8", "enable_conv_transpose",
                "enable_c32_implicit", "enable_dw_v8", "enable_winograd", "enable_winograd_q11",
                "enable_winograd_ureuse", "enable_winograd_s3", "enable_fused_unscale_norm",
            )
        },
        "rc": rc,
        "saved_model_ok": saved_model_ok,
        "saved_models": saved_models,
        "gemm_tuning": st.get("gemm_tuning"),
        "tunable_csv_requested": display_path(requested_tunable_csv) if requested_tunable_csv else "",
        "tunable_csv_effective": display_path(effective_tunable_csv) if effective_tunable_csv else "",
        "tunable_environment": tunable_env,
        "tunable_source_manifest": expected_tunable,
        "tunable_source_sha256_after": source_csv_hash(effective_tunable_csv),
        "cpp_shim_loaded": st.get("cpp_shim_loaded"),
        "hip_so_sha256": st.get("hip_so_sha256"),
        "cpp_so_sha256": st.get("cpp_so_sha256"),
        "hook_py_sha256": st.get("hook_py_sha256"),
        "cast_fusion_py_sha256": st.get("cast_fusion_py_sha256"),
        "gemm_tuning_py_sha256": st.get("gemm_tuning_py_sha256"),
        "wall_s": round(wall, 2),
        "wall_s_raw": wall,
        "epochs_completed": len(eps),
        "epoch_seconds_raw": [e["seconds"] for e in eps],
        "epochs_raw": eps,
        "all_steps_loss_finite_gate_pass": True if preset is not None else None,
        "step_count": len(st.get("steps", [])),
        "epoch_seconds": [round(e["seconds"], 3) for e in eps],
        "steady_median_s": round(med, 3) if med else None,
        "projected_100ep_min_steady_only": round(med * 100.0 / 60.0, 2) if med else None,
        "nonfinite_losses_total": sum(e.get("nonfinite_losses", 0) for e in eps),
        "d_nonfinite_grads_total": sum(e.get("d_nonfinite_grads", 0) for e in eps),
        "g_nonfinite_grads_total": sum(e.get("g_nonfinite_grads", 0) for e in eps),
        "final_scale": eps[-1]["scale_after"] if eps else None,
        "last_loss_d": round(eps[-1]["last_loss_d"], 4) if eps else None,
        "last_loss_g": round(eps[-1]["last_loss_g"], 4) if eps else None,
        "last_mel": round(eps[-1]["last_mel"], 4) if eps else None,
        "peak_vram_gb": max((e.get("peak_vram_gb", 0.0) for e in eps), default=0.0),
        "hip_hits": st.get("hip_hits", {}),
        "v10_resblock": st.get("v10_resblock"),
        "v10_profile": st.get("v10_profile"),
        "v10_cache": st.get("v10_cache"),
    }
    res["tunable_source_unchanged"] = (
        expected_tunable is None or
        res["tunable_source_sha256_after"] == expected_tunable["source_sha256"]
    )
    # Preserve observed flags/artifacts even when an arm fails a later gate.
    (out_dir / "arm_result.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    if rc != 0 or len(eps) != epochs or not saved_model_ok:
        print("=== TAIL OF RUN LOG ===")
        print(log_txt[-2000:])
        raise RuntimeError(f"Arm {name} failed rc={rc} epochs={len(eps)}/{epochs} saved_model_ok={saved_model_ok}")
    if preset is not None and any(m["weight_tensors"] != 457 for m in saved_models):
        raise RuntimeError(f"Arm {name} must export exactly 457 finite tensors")
    if artifact_manifest() != expected_artifacts:
        raise RuntimeError(f"Arm {name}: frozen sources/binary changed during execution")
    if res["nonfinite_losses_total"] != 0:
        raise RuntimeError(f"Arm {name} has nonfinite losses: {res['nonfinite_losses_total']}")
    observed_tuning = res["gemm_tuning"] or {}
    if expected_tunable is not None:
        if not (res["tunable_source_unchanged"] and
                observed_tuning.get("installed") is True and
                observed_tuning.get("source_unchanged") is True and
                observed_tuning.get("source_csv") == expected_tunable["source_csv"] and
                observed_tuning.get("source_sha256") == expected_tunable["source_sha256"] and
                observed_tuning.get("loaded_row_count") == expected_tunable["source_row_count"] and
                observed_tuning.get("effective_flags") == {
                    "enabled": True, "tuning_enabled": False, "record_untuned_enabled": False
                }):
            raise RuntimeError(f"Arm {name} did not preserve the requested read-only TunableOp replay")
    elif observed_tuning.get("installed"):
        raise RuntimeError(f"Arm {name} unexpectedly enabled TunableOp replay")
    if preset == "v10":
        if (res["v10_resblock"] or {}).get("calls", 0) <= 0:
            raise RuntimeError(f"Arm {name}: v10 ResBlock did not execute")
    if enable_hip:
        if res["cpp_shim_loaded"] is not True or not any(res["hip_hits"].values()):
            raise RuntimeError(f"Arm {name} did not execute the requested HIP shim/hooks")
        for key in ("hip_so_sha256", "cpp_so_sha256", "hook_py_sha256", "cast_fusion_py_sha256", "gemm_tuning_py_sha256"):
            if res[key] != expected_artifacts[key]:
                raise RuntimeError(f"Arm {name} loaded an unexpected artifact: {key}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--only", choices=["abba", "both", "base", "hip", "profile_hip"], default="abba")
    ap.add_argument("--tag", default="run_v62")
    ap.add_argument("--comparison", choices=["v1-candidate", "v1-v9", "v8-v9", "v1-v10", "v9-v10"], default="v1-candidate")
    args = ap.parse_args()

    if args.comparison != "v1-candidate" or REQUIRE_ISOLATION:
        inside_repo(APP)
        inside_repo(APP / "logs")
    if args.comparison != "v1-candidate" and (args.only != "abba" or args.epochs != 6):
        raise ValueError("Formal preset comparisons require --only abba --epochs 6")
    isolated_environment(os.environ, REPO_DIR / "runtime/harness")
    before = tracked_hashes()
    manifest_before = artifact_manifest()
    requested_tunable_csv = os.environ.get(CSV_ENV, "")
    tunable_before = csv_manifest(requested_tunable_csv) if requested_tunable_csv else None
    result_parent = "results/v10/train" if args.comparison.endswith("-v10") else "results/applio_train_ab"
    out_root = inside_repo(REPO_DIR / result_parent / args.tag)
    out_root.mkdir(parents=True, exist_ok=True)
    summary: dict = {
        "schema": ("applio_direct_hip_abba_v10" if args.comparison.endswith("-v10") else
                   "applio_direct_hip_abba_v9" if args.comparison != "v1-candidate" else
                   "applio_direct_hip_abba_v62"),
        "tag": args.tag,
        "mode": args.only,
        "comparison": args.comparison,
        "epochs": args.epochs,
        "source_audit_dir": str(SOURCE_APP),
        "runtime_dir": str(APP),
        "python_bin": str(PY),
        "artifact_manifest_before": manifest_before,
        "candidate_env_requested": {k: os.environ.get(k, "0") for k in CANDIDATE_ENV_KEYS},
        "applio_tracked_manifest_before": before,
        "tunable_source_manifest_before": tunable_before,
        "runs": {},
    }

    if args.only == "abba":
        control, candidate = (args.comparison.split("-", 1)
                              if args.comparison != "v1-candidate" else (None, None))
        control_hip = control in ("v8", "v9", "v10")
        order = [("base_1", control_hip, control), ("hip_1", True, candidate),
                 ("hip_2", True, candidate), ("base_2", control_hip, control)]
        summary["order"] = [x[0] for x in order]
        summary["preset_order"] = [x[2] for x in order]
        for name, is_hip, preset in order:
            try:
                summary["runs"][name] = run_arm(name, is_hip, args.epochs, out_root / name, preset=preset)
            finally:
                (out_root / "summary.partial.json").write_text(json.dumps(summary, indent=2) + "\n")
        # Pool exact unrounded steady seconds (epochs >= 3)
        base_steady = [s for k in ("base_1", "base_2") for s in summary["runs"][k]["epoch_seconds_raw"][2:]]
        hip_steady = [s for k in ("hip_1", "hip_2") for s in summary["runs"][k]["epoch_seconds_raw"][2:]]
        b_med = statistics.median(base_steady)
        h_med = statistics.median(hip_steady)
        b_mean = statistics.mean(base_steady)
        h_mean = statistics.mean(hip_steady)
        b_wall = statistics.mean([summary["runs"][k]["wall_s_raw"] for k in ("base_1", "base_2")])
        h_wall = statistics.mean([summary["runs"][k]["wall_s_raw"] for k in ("hip_1", "hip_2")])
        summary.update({
            "base_steady_raw": base_steady,
            "hip_steady_raw": hip_steady,
            "base_median_s_raw": b_med,
            "hip_median_s_raw": h_med,
            "base_mean_s_raw": b_mean,
            "hip_mean_s_raw": h_mean,
            "steady_speedup_raw": b_med / h_med,
            "steady_time_reduction_pct_raw": 100.0 * (1.0 - h_med / b_med),
            "hip_target_5_91s_pass": h_med < 5.91,
            "base_median_s": round(b_med, 3),
            "hip_median_s": round(h_med, 3),
            "base_mean_s": round(b_mean, 3),
            "hip_mean_s": round(h_mean, 3),
            "base_100ep_min_steady_only": round(b_med * 100.0 / 60.0, 2),
            "hip_100ep_min_steady_only": round(h_med * 100.0 / 60.0, 2),
            "steady_speedup": round(b_med / h_med, 3),
            "cli_wall_speedup": round(b_wall / h_wall, 3),
            "saved_min_per_100ep_steady_only": round((b_med - h_med) * 100.0 / 60.0, 2),
        })
    elif args.only in ("both", "base", "hip"):
        if args.only in ("both", "base"):
            summary["runs"]["base_v10"] = run_arm("base_v10", False, args.epochs, out_root / "base_v10")
        if args.only in ("both", "hip"):
            summary["runs"]["hip_full"] = run_arm("hip_full", True, args.epochs, out_root / "hip_full")
    elif args.only == "profile_hip":
        summary["runs"]["profile_hip"] = run_arm("profile_hip", True, 4, out_root / "profile_hip", profile_at=95)

    after = tracked_hashes()
    manifest_after = artifact_manifest()
    summary["applio_tracked_manifest_after"] = after
    summary["artifact_manifest_after"] = manifest_after
    summary["tunable_source_sha256_after"] = source_csv_hash(requested_tunable_csv)
    summary["tunable_source_unchanged"] = (
        tunable_before is None or
        summary["tunable_source_sha256_after"] == tunable_before["source_sha256"]
    )
    summary["applio_lab_unchanged"] = (before == after)
    summary["artifacts_unchanged_during_run"] = (manifest_before == manifest_after)
    summary["applio_tracked_changed_paths"] = sorted(
        k for k in before.keys() | after.keys()
        if k not in before or k not in after or before[k] != after[k]
    )
    summary["artifact_changed_keys"] = sorted(
        k for k in manifest_before.keys() | manifest_after.keys()
        if k not in manifest_before or k not in manifest_after
        or manifest_before[k] != manifest_after[k]
    )
    # Keep before/after evidence even when either invariant rejects the run.
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    assert summary["tunable_source_unchanged"], "CRITICAL: TunableOp source CSV changed during run!"
    assert summary["applio_lab_unchanged"], "CRITICAL: applio-lab tracked file changed!"
    assert summary["artifacts_unchanged_during_run"], "CRITICAL: HIP/hook artifacts changed mid-run!"
    if args.only == "abba":
        print(f"\n================ FORMAL ABBA SUMMARY ({args.tag}) ================")
        print(f"  Control ({args.comparison}): steady median={summary['base_median_s']:.3f}s/ep -> {summary['base_100ep_min_steady_only']:.2f} min/100ep (steady extrap)")
        print(f"  +DirectHIP candidate: steady median={summary['hip_median_s']:.3f}s/ep -> {summary['hip_100ep_min_steady_only']:.2f} min/100ep (steady extrap)")
        print(f"  Speedup             : steady={summary['steady_speedup']:.3f}x, 6ep_CLI_wall={summary['cli_wall_speedup']:.3f}x")
        print(f"  applio-lab unchanged: {summary['applio_lab_unchanged']} | artifacts unchanged: {summary['artifacts_unchanged_during_run']}")


if __name__ == "__main__":
    main()
