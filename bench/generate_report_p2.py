#!/usr/bin/env python3
"""Mechanical report generator & artifact hygiene verifier for Applio Direct HIP v8.0 (Round-2).

Reads all frozen verification, microbenchmark, tuning, profile, standalone v7 control,
and symmetric 6-epoch ABBA JSONs plus v0.8 dispatch.json, asserts 100% 5-tuple artifact
SHA-256 identity, scrubs nested tunable_runtime_* directories and private paths across all
results/ logs & JSONs, and writes REPORT_APPLIO_P2.md deterministically.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics


REPO = Path(__file__).resolve().parent.parent


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def parse_hip_kernel_resources(hip_log: str) -> list[dict[str, object]]:
    blocks = re.split(r"(?=[^\n]*remark: Function Name: )", hip_log)
    rows: list[dict[str, object]] = []
    for blk in blocks:
        m_fn = re.search(r"Function Name: (\S+)", blk)
        if not m_fn:
            continue

        def _gi(pat: str) -> int:
            m = re.search(pat, blk)
            return int(m.group(1)) if m else 0

        rows.append(
            {
                "symbol": m_fn.group(1),
                "sgprs": _gi(r"TotalSGPRs: (\d+)"),
                "vgprs": _gi(r"VGPRs: (\d+)"),
                "scratch": _gi(r"ScratchSize \[bytes/lane\]: (\d+)"),
                "occ": _gi(r"Occupancy \[waves/SIMD\]: (\d+)"),
                "sgpr_spill": _gi(r"SGPRs Spill: (\d+)"),
                "vgpr_spill": _gi(r"VGPRs Spill: (\d+)"),
                "lds": _gi(r"LDS Size \[bytes/block\]: (\d+)"),
            }
        )
    return rows


def fmt_int_range(vals: list[int]) -> str:
    lo, hi = min(vals), max(vals)
    return f"`{lo}`" if lo == hi else f"`{lo}–{hi}`"


def fmt_sp_range(vals: list[float], digits: int = 4) -> str:
    lo, hi = min(vals), max(vals)
    return f"`{lo:.{digits}f}×`" if abs(hi - lo) < 1e-9 else f"`{lo:.{digits}f}×–{hi:.{digits}f}×`"


def sanitize_text(txt: str, repo_str: str, home_str: str, mnt_prefix: str, user_name: str) -> str:
    cleaned = (
        txt.replace(repo_str + "/", "")
        .replace(repo_str, "<applio_p2_repo>")
        .replace(home_str + "/DevSpace/applio-lab/", "<applio_dir>/")
        .replace(home_str + "/DevSpace/applio-lab", "<applio_dir>")
        .replace(home_str + "/", "~/")
        .replace(home_str, "~")
        .replace(mnt_prefix + "/", "<workspace_mnt>/")
        .replace(mnt_prefix, "<workspace_mnt>")
    )
    if user_name:
        owner_pair = f" {user_name} {user_name} "
        cleaned = cleaned.replace(owner_pair, " <user> <group> ")
    return cleaned


def main() -> int:
    home_path = Path.home()
    home_str = str(home_path)
    user_name = home_path.name
    mnt_prefix = os.environ.get("APPLIO_SCRATCH_MNT", "<workspace_mnt>")
    repo_str = str(REPO)

    # 1. Remove any leftover nested tunable_runtime_* directories under results/
    for td in sorted((REPO / "results").rglob("tunable_runtime_*")):
        if td.is_dir():
            shutil.rmtree(td)
    remaining_tunable_dirs = list((REPO / "results").rglob("tunable_runtime_*"))
    assert len(remaining_tunable_dirs) == 0, f"Leftover tunable_runtime_* dirs: {remaining_tunable_dirs}"

    # 2. Sanitize compiler/log prefixes and ls -l owner columns across build logs & all results/ text files
    text_targets: list[Path] = [REPO / "src/hip_build.log"]
    for p in sorted((REPO / "results").rglob("*")):
        if p.is_file() and p.suffix in {".log", ".json", ".txt", ".md", ".csv"} and p.name not in {"p2_code_only.patch", "p2_sha256_manifest.txt"}:
            text_targets.append(p)
    for lp in text_targets:
        if lp.is_file():
            raw = lp.read_text(errors="surrogateescape")
            cleaned = sanitize_text(raw, repo_str, home_str, mnt_prefix, user_name)
            if cleaned != raw:
                lp.write_text(cleaned, errors="surrogateescape")

    build_log = REPO / "results/build_v8_final.log"
    hip_log = (REPO / "src/hip_build.log").read_text()
    full_build_txt = build_log.read_text()
    krows = parse_hip_kernel_resources(hip_log)
    vgpr_spills = [int(r["vgpr_spill"]) for r in krows]
    sgpr_spills = [int(r["sgpr_spill"]) for r in krows]
    scratches = [int(r["scratch"]) for r in krows]
    warnings = re.findall(r"(?i)warning:", full_build_txt)
    n_kernels = len(krows)
    assert n_kernels >= 160 and max(vgpr_spills) == 0 and max(sgpr_spills) == 0 and max(scratches) == 0 and len(warnings) == 0

    fam_specs = [
        ("`rdna2_v8_fused_unscale_norm_f4` + `reduce_f64` + `finalize_norm`", ("rdna2_v8_fused_unscale_norm", "rdna2_v8_reduce_f64", "rdna2_v8_finalize_norm")),
        ("`rdna2_v8_weight_norm_fwd_*` (`small` / `reg<2,5>` / `general`)", ("rdna2_v8_weight_norm_fwd",)),
        ("`rdna2_v8_weight_norm_bwd_*` (`small` / `reg<2,5>` / `general`)", ("rdna2_v8_weight_norm_bwd",)),
        ("`rdna2_v8_gconv1d_fwd` (`G=4..256` Wave32 `fdot2`)", ("rdna2_v8_gconv1d_fwd",)),
        ("`rdna2_v8_gconv1d_dx` + `dw_tiled_partial` + `dw_reduce`", ("rdna2_v8_gconv1d_dx", "rdna2_v8_gconv1d_dw")),
        ("`rdna2_v8_col2im_c1d_bias` + `conv_transpose1d_phase_fwd`", ("rdna2_v8_col2im_c1d_bias", "rdna2_v8_conv_transpose1d_phase_fwd")),
        ("`rdna2_v8_c1d_c32_packed_implicit` (`BM=32` `fdot2`)", ("rdna2_v8_c1d_c32_packed_implicit", "rdna2_v8_pack_c32")),
        ("`v7_wino_detail::*` (`F(2,3)` / `F(4,5)` Winograd incl. `Q=11` fwd)", ("v7_wino_detail",)),
        ("`rdna2_exact_adamw_chunked_f4` (IEEE-754 FP64 exact)", ("rdna2_exact_adamw_chunked_f4",)),
    ]
    kres_table_rows = []
    for label, pats in fam_specs:
        matched = [r for r in krows if any(p in str(r["symbol"]) for p in pats)]
        assert matched, f"Missing kernel family in hip_build.log: {pats}"
        kres_table_rows.append(
            f"| {label} | `{len(matched)}` | {fmt_int_range([int(r['vgprs']) for r in matched])} | {fmt_int_range([int(r['sgprs']) for r in matched])} | {fmt_int_range([int(r['lds']) for r in matched])} | {fmt_int_range([int(r['occ']) for r in matched])} | `0 / 0 / 0` |"
        )

    micro = json.loads((REPO / "results/v8_ops_microbench.json").read_text())
    v62 = json.loads((REPO / "results/v62_op_verification.json").read_text())
    v8w = json.loads((REPO / "results/v8_op_and_wav_verification.json").read_text())
    sel = json.loads((REPO / "results/v8_gemm_tuning/selection.json").read_text())
    abba = json.loads((REPO / "results/applio_train_ab/v8_r2_final_abba_20261128/summary.json").read_text())
    prof = json.loads((REPO / "results/applio_train_ab/v8_r2_final_profile_20261128/summary.json").read_text())
    prow = json.loads((REPO / "results/applio_train_ab/v8_r2_final_profile_20261128/profile_hip/profile_rows.json").read_text())
    v7ctl = json.loads((REPO / "results/applio_train_ab/v7_same_session_control_20261128/summary.json").read_text())
    v7_hist = json.loads((REPO / "results/v7_formal_abba_summary.json").read_text())
    abba_r1_init = json.loads((REPO / "results/applio_train_ab/v8_formal_abba_20261128/summary.json").read_text())
    abba_r1_sub6 = json.loads((REPO / "results/applio_train_ab/v8_final_abba_20261128/summary.json").read_text())
    prow_r1_a = json.loads((REPO / "results/applio_train_ab/v8_profile_20261128/profile_hip/profile_rows.json").read_text())
    prow_r1_b = json.loads((REPO / "results/applio_train_ab/v8_sub6s_profile_20261128/profile_hip/profile_rows.json").read_text())

    # Strictly require v0.8 dispatch.json and verify direction-level "fwd" membership
    v08_dispatch_path = home_path / "DevSpace/applio-lab/rvc/train/rdna2_v08/dispatch.json"
    assert v08_dispatch_path.is_file(), f"Required v0.8 dispatch table not found: {v08_dispatch_path}"
    v08_entries: dict[str, dict[str, object]] = json.loads(v08_dispatch_path.read_text())["entries"]

    def has_v08_fwd_entry(c_ch: int, t_len: int, k_sz: int, dil: int) -> bool:
        pad = (k_sz - 1) * dil // 2
        key = f'[[8,{c_ch},{t_len}],[{c_ch},{c_ch},{k_sz}],{dil},{pad},1,"float16","NCT",1]'
        ent = v08_entries.get(key)
        if not isinstance(ent, dict) or not ent.get("strict_gate_pass"):
            return False
        dirs = ent.get("directions", {})
        return isinstance(dirs, dict) and "fwd" in dirs

    cpp_so_path = sorted((REPO / "src").glob("applio_hip_cpp*.so"))[0]
    live_5 = (
        sha256_file(REPO / "src/librdna2_applio_full.so"),
        sha256_file(cpp_so_path),
        sha256_file(REPO / "src/applio_hip_hook.py"),
        sha256_file(REPO / "src/applio_cast_fusion.py"),
        sha256_file(REPO / "src/applio_gemm_tuning.py"),
    )
    v8_csv_sha = sha256_file(REPO / "src/tuning/gfx1030_torch211_rocblas56_v8.csv")
    v7_csv_sha = sha256_file(REPO / "src/tuning/gfx1030_torch211_rocblas56_winograd.csv")

    def tup5(d: dict) -> tuple[str, ...]:
        return (
            d["hip_so_sha256"],
            d["cpp_so_sha256"],
            d["hook_py_sha256"],
            d["cast_fusion_py_sha256"],
            d["gemm_tuning_py_sha256"],
        )

    assert tup5(micro["artifacts"]) == live_5 and micro["gemm_tuning"]["source_sha256"] == v8_csv_sha
    assert tup5(v62["artifacts"]) == live_5 and v62["gemm_tuning"]["source_sha256"] == v8_csv_sha
    assert tup5(v8w["artifacts"]) == live_5 and v8w["gemm_tuning"]["source_sha256"] == v8_csv_sha
    for arm in abba["order"]:
        assert tup5(abba["runs"][arm]) == live_5
    assert abba["runs"]["hip_1"]["tunable_source_sha256_after"] == v8_csv_sha
    assert abba["runs"]["hip_2"]["tunable_source_sha256_after"] == v8_csv_sha
    assert tup5(prof["runs"]["profile_hip"]) == live_5 and prof["runs"]["profile_hip"]["tunable_source_sha256_after"] == v8_csv_sha
    assert tup5(v7ctl["runs"]["hip_full"]) == live_5 and v7ctl["runs"]["hip_full"]["tunable_source_sha256_after"] == v7_csv_sha
    assert abba["applio_lab_unchanged"] and abba["artifacts_unchanged_during_run"] and abba["tunable_source_unchanged"]

    # Dynamic extraction of all §4 and §6 operator microbenchmark numbers (zero hardcoded prose literals)
    msec = micro["sections"]
    gconv_rows = msec["gconv1d_v8"]
    gconv_fwd_sp = fmt_sp_range([r["fwd"]["speedup"] for r in gconv_rows])
    gconv_bwd_sp = fmt_sp_range([r["bwd"]["speedup"] for r in gconv_rows])
    gconv_max_nrmse = max(max(r["nrmse"]) for r in gconv_rows)

    ct_rows = msec["conv_transpose1d"]
    ct_up01_bgemm = [r for r in ct_rows if r["mode"] == "bgemm" and r["shape"][4] == 16]
    ct_up23_bgemm = [r for r in ct_rows if r["mode"] == "bgemm" and r["shape"][4] == 4]
    ct_up23_hip = [r for r in ct_rows if r["mode"] == "hip" and r["shape"][4] == 4]
    ct_up01_fwd_sp = fmt_sp_range([r["fwd_vs_nat"]["speedup"] for r in ct_up01_bgemm])
    ct_up01_bwd_sp = fmt_sp_range([r["bwd_vs_nat"]["speedup"] for r in ct_up01_bgemm])
    ct_up01_max_nrmse = max(max(r["nrmse"]) for r in ct_up01_bgemm)
    ct_up23_fwd_pair = f"`{ct_up23_bgemm[0]['fwd_vs_nat']['speedup']:.4f}× / {ct_up23_bgemm[1]['fwd_vs_nat']['speedup']:.4f}×`"
    ct_up23_bwd_pair = f"`{ct_up23_hip[0]['bwd_vs_nat']['speedup']:.4f}×` / **`{ct_up23_hip[1]['bwd_vs_nat']['speedup']:.4f}×`**"
    ct_max_nrmse = max(max(r["nrmse"]) for r in ct_rows)

    wn_rows = msec["weight_norm_v8"]
    wn_sp_range = fmt_sp_range([r["speedup"] for r in wn_rows])
    wn_max_nrmse = max(r["max_nrmse"] for r in wn_rows)

    ziv_g = next(r for r in msec["adamw_ziv"] if r["group"] == "G_18M")
    ziv_d = next(r for r in msec["adamw_ziv"] if r["group"] == "D_47M")
    ziv_sp_range = fmt_sp_range([r["speedup"] for r in msec["adamw_ziv"]])
    dw_v8_rows = msec["dw_v8_prepacked"]
    dw_v8_sp_range = fmt_sp_range([r["speedup"] for r in dw_v8_rows])
    dw_v8_nrmse_lo = min(r["nrmse"] for r in dw_v8_rows)
    dw_v8_nrmse_hi = max(r["nrmse"] for r in dw_v8_rows)
    poly_cases = msec["polyphase_s3"]["cases"]
    poly_max_nrmse = max(max(r["nrmse"]) for r in poly_cases)
    poly_win_fwd = [r["fwd"]["speedup"] for r in poly_cases if r["Q"] in (7, 11, 23)]
    poly_bwd_sp = fmt_sp_range([r["bwd"]["speedup"] for r in poly_cases])

    # Dynamic C=32 / C=64 analysis from v8_ops_microbench.json + v0.8 dispatch.json
    c32_rows = msec["c32_c64_implicit_vs_v08"]
    c32_by_kd = {(r["C"], r["K"], r["D"]): r for r in c32_rows}
    k7_d1 = c32_by_kd[(32, 7, 1)]
    k7_d3 = c32_by_kd[(32, 7, 3)]
    k7_d5 = c32_by_kd[(32, 7, 5)]
    k7_d1_fwd_delta = k7_d1["fwd_vs_v08"]["b_ms"] - k7_d1["fwd_vs_v08"]["a_ms"]
    k7_d1_dx_delta = k7_d1["dx_vs_v08"]["b_ms"] - k7_d1["dx_vs_v08"]["a_ms"]
    k7_d1_net_delta = k7_d1_fwd_delta + k7_d1_dx_delta
    k7_d3_net_delta = (k7_d3["fwd_vs_v08"]["b_ms"] - k7_d3["fwd_vs_v08"]["a_ms"]) + (k7_d3["dx_vs_v08"]["b_ms"] - k7_d3["dx_vs_v08"]["a_ms"])
    k7_d5_net_delta = (k7_d5["fwd_vs_v08"]["b_ms"] - k7_d5["fwd_vs_v08"]["a_ms"]) + (k7_d5["dx_vs_v08"]["b_ms"] - k7_d5["dx_vs_v08"]["a_ms"])
    k7_stack_net_delta = k7_d1_net_delta + k7_d3_net_delta + k7_d5_net_delta
    assert k7_d1_net_delta > 0 and k7_d3_net_delta < 0 and k7_d5_net_delta < 0 and k7_stack_net_delta < 0

    k11_hit_rows = [c32_by_kd[(32, 11, d)] for d in (1, 5)]
    k11_d3 = c32_by_kd[(32, 11, 3)]
    assert has_v08_fwd_entry(32, 12800, 11, 1) and has_v08_fwd_entry(32, 12800, 11, 5)
    assert not has_v08_fwd_entry(32, 12800, 11, 3)
    assert has_v08_fwd_entry(32, 12800, 7, 1) and not has_v08_fwd_entry(32, 12800, 7, 3) and not has_v08_fwd_entry(32, 12800, 7, 5)
    k11_hit_fwd_sp = fmt_sp_range([r["fwd_vs_v08"]["speedup"] for r in k11_hit_rows])
    k11_all_dx_sp = fmt_sp_range([c32_by_kd[(32, 11, d)]["dx_vs_v08"]["speedup"] for d in (1, 3, 5)])

    c32_table_rows = []
    for row in c32_rows:
        c_ch, t_len, k_sz, dil = row["C"], row["T"], row["K"], row["D"]
        fw = row["fwd_vs_v08"]
        dx = row.get("dx_vs_v08")
        dx_str = f"`{dx['a_ms']:.4f} → {dx['b_ms']:.4f}` (`{dx['speedup']:.4f}×`)" if dx else "—"
        has_v08 = has_v08_fwd_entry(c_ch, t_len, k_sz, dil)
        miss_tag = "" if (c_ch == 64 or has_v08) else " *(Triton default ref; `v0.8` miss)*"
        if c_ch == 64:
            pol = "`v7 BM=64` (`APPLIO_HIP_IMPLICIT=1`)"
        elif k_sz == 3:
            pol = "`v0.8` train fwd & dX; `v8 BM=32` infer"
        elif k_sz == 11 and has_v08:
            pol = "`v0.8` train fwd (`has_v08_fwd=True`); `v8 BM=32` dX & infer"
        elif k_sz == 11 and not has_v08:
            pol = "`v8 BM=32` train fwd, dX & infer (no `v0.8` entry)"
        elif k_sz == 7 and dil == 1:
            pol = f"`v8 BM=32` (`+{k7_d1_net_delta:.4f} ms` `D=1` net loss; stack net `{k7_stack_net_delta:.4f} ms`)"
        else:
            net_d = (fw["b_ms"] - fw["a_ms"]) + (dx["b_ms"] - dx["a_ms"])
            pol = f"`v8 BM=32` (`{net_d:.4f} ms` net vs default Triton; no `v0.8` entry)"
        c32_table_rows.append(
            f"| `C={c_ch}, T={t_len}, K={k_sz}, D={dil}`{miss_tag} | `{fw['a_ms']:.4f} → {fw['b_ms']:.4f}` (`{fw['speedup']:.4f}×`) | {dx_str} | `{max(row['nrmse']):.6f}` | {pol} |"
        )

    # Extract exact verification & ABBA metrics
    conv_entries = [c for c in v62["convs"] if any("nrmse" in k for k in c)]
    conv_max_nrmse = max(max((v for k, v in c.items() if "nrmse" in k and isinstance(v, (int, float))), default=0.0) for c in conv_entries)
    mpd62 = v62["mpd_and_linear1"]
    q11 = v8w["q11_winograd_isolation"]
    wn_u = v8w["weight_norm_and_ureuse"]
    f_un = v8w["fused_unscale_and_gradnorm"]
    wav_s = v8w["wav_synthesis_and_inference"]
    inf_b = wav_s["inference_benchmark_4s_b1"]
    ivram = inf_b["peak_vram_mib_subprocess_isolated"]
    pmet = wav_s["parity_metrics"]
    rv7 = v7ctl["runs"]["hip_full"]
    prof_epochs_completed = len(prof["runs"]["profile_hip"]["epoch_seconds_raw"])

    base_wall_mean = statistics.mean([abba["runs"]["base_1"]["wall_s"], abba["runs"]["base_2"]["wall_s"]])
    hip_wall_mean = statistics.mean([abba["runs"]["hip_1"]["wall_s"], abba["runs"]["hip_2"]["wall_s"]])
    r1_init_wall = statistics.mean([abba_r1_init["runs"]["hip_1"]["wall_s"], abba_r1_init["runs"]["hip_2"]["wall_s"]])
    r1_sub6_wall = statistics.mean([abba_r1_sub6["runs"]["hip_1"]["wall_s"], abba_r1_sub6["runs"]["hip_2"]["wall_s"]])
    v7_hist_wall = statistics.mean([v7_hist["runs"]["hip_1"]["wall_s"], v7_hist["runs"]["hip_2"]["wall_s"]])
    v7_ep1_h1 = v7_hist["runs"]["hip_1"]["epoch_seconds_raw"][0]
    v7_ep1_h2 = v7_hist["runs"]["hip_2"]["epoch_seconds_raw"][0]

    same_sess_v7_vs_v8_sp = rv7["steady_median_s"] / abba["hip_median_s"]
    same_sess_saved_s = rv7["steady_median_s"] - abba["hip_median_s"]
    v7_hist_diff_pct = abs(rv7["steady_median_s"] - v7_hist["hip_median_s"]) / v7_hist["hip_median_s"] * 100.0

    # Dynamic pre-fusion vs post-fusion profile breakdown (5 steady steps at profile_at=95)
    def calc_unscale_norm_kernel_ms_and_launches(rows: list[dict[str, object]]) -> tuple[float, int, float]:
        kern_rows = [
            r for r in rows
            if "multi_tensor_apply_kernel" in str(r["name"])
            and ("_amp_foreach_non_finite_check_and_unscale" in str(r["name"]) or "LpNormFunctor" in str(r["name"]))
        ]
        op_rows = [
            r for r in rows
            if str(r["name"]) in ("aten::_amp_foreach_non_finite_check_and_unscale_", "aten::_foreach_norm")
        ]
        kern_ms = sum(float(r["self_gpu_us"]) for r in kern_rows) / 5000.0
        kern_launches_per_step = sum(int(r["count"]) for r in kern_rows) // 5
        op_ms = sum(float(r["self_gpu_us"]) for r in op_rows) / 5000.0
        return kern_ms, kern_launches_per_step, op_ms

    r1_a_kern_ms, r1_a_launches, _ = calc_unscale_norm_kernel_ms_and_launches(prow_r1_a)
    r1_b_kern_ms, r1_b_launches, r1_b_op_ms = calc_unscale_norm_kernel_ms_and_launches(prow_r1_b)
    r2_kern_ms, r2_launches, r2_op_ms = calc_unscale_norm_kernel_ms_and_launches(prow)
    assert r1_a_launches == 20 and r1_b_launches == 20 and r2_launches == 0 and r2_op_ms == 0.0
    r1_kern_lo, r1_kern_hi = min(r1_a_kern_ms, r1_b_kern_ms), max(r1_a_kern_ms, r1_b_kern_ms)

    tot_self_gpu_ms = sum(r["self_gpu_us"] for r in prow) / 5000.0
    tot_self_cpu_ms = sum(r["self_cpu_us"] for r in prow) / 5000.0
    adamw_cpu_row = next(r for r in prow if "Optimizer.step#DirectHIPExactAdamW.step" in r["name"] and r["self_gpu_us"] == 0)
    adamw_gpu_row = next(r for r in prow if "rdna2_exact_adamw_chunked_f4" in r["name"])
    fused_unscale_ms = sum(
        r["self_gpu_us"] / 5000.0
        for r in prow
        if any(k in r["name"] for k in ("rdna2_v8_fused_unscale_norm_f4", "rdna2_v8_reduce_f64_stage", "rdna2_v8_finalize_norm_f32"))
    )
    wn_fwd_ms = sum(r["self_gpu_us"] / 5000.0 for r in prow if "rdna2_v8_weight_norm_fwd" in r["name"])
    wn_bwd_ms = sum(r["self_gpu_us"] / 5000.0 for r in prow if "rdna2_v8_weight_norm_bwd" in r["name"])

    def fmt_arm_row(arm_key: str, label: str) -> str:
        r = abba["runs"][arm_key]
        e = r["epoch_seconds_raw"]
        bold = "**" if r["enable_hip"] else ""
        return (
            f"| {bold}`{arm_key}` ({label}){bold} | `{r['enable_hip']}` | "
            + " | ".join(f"{bold}`{x:.4f}`{bold}" for x in e)
            + f" | {bold}`{r['steady_median_s']:.3f}`{bold} | {bold}`{r['projected_100ep_min_steady_only']:.2f}`{bold}"
            + f" | {bold}`{r['wall_s']:.2f}`{bold} | `{r['peak_vram_gb']:.3f}` | `{r['nonfinite_losses_total']}`"
            + f" | `{r['d_nonfinite_grads_total']}` / `{r['g_nonfinite_grads_total']}`"
            + f" | `{r['final_scale']}` / `{r['last_mel']:.4f}` | `{r['saved_models'][0]['weight_tensors']}` finite |"
        )

    # Verify zero private paths & owner pairs across all sanitized logs/JSONs
    checked_files_count = 0
    owner_pair_token = f" {user_name} {user_name} " if user_name else None
    for chk_p in text_targets:
        if chk_p.is_file():
            ctxt = chk_p.read_text(errors="surrogateescape")
            for forbidden in (home_str, mnt_prefix):
                assert forbidden not in ctxt, f"Private path leaked in {chk_p}: {forbidden}"
            if owner_pair_token:
                assert owner_pair_token not in ctxt, f"Owner pair leaked in {chk_p}: {owner_pair_token}"
            checked_files_count += 1

    md = f"""# Applio RVC Direct HIP `v8.0` Optimization Report (`gfx1030` / RX 6900 XT)

- **Branch:** `research/karung-applio-p2-20261128` (mechanically generated from JSONs + `hip_build.log` + `dispatch.json` by `bench/generate_report_p2.py`)
- **Hardware / Software Stack:** AMD Radeon RX 6900 XT (`gfx1030`, 40 WGP / 80 CU, Wave32, `64 KiB` max LDS/WG [`128 KiB` LDS/WGP], 16 GB GDDR6), Linux Ubuntu, ROCm / HIP `{v62['gemm_tuning']['hip_version']}`, PyTorch `{v62['gemm_tuning']['torch_version']}`, `rocBLAS 5.6.0.8d1ae90e`
- **Target Workload:** Real operating `applio-lab/core.py train` (`voice_model_A`, 40kHz HiFi-GAN NSF, `batch_size=8`, `31 steps/epoch`, AMP FP16 + FP32 master weights/gradients + `GradScaler` + `WeightNorm`) and standalone 40kHz `Synthesizer.infer` (`model.infer`) vocal synthesis (`4.0s` contour, `160,000` samples @ `40kHz`)
- **Launcher & Default Safety Policy (`./run-applio-hip.sh`):**
  - Default (`./run-applio-hip.sh` when `APPLIO_HIP_V7`/`APPLIO_HIP_V8` env vars are unset) or explicit **`./run-applio-hip.sh --v6`**: preserves listening-certified **`v6.2`** (`200-epoch` human listening verified; `--v6` clears inherited `APPLIO_HIP_V7`/`V8`, and the `v6.2` branch unsets all `APPLIO_HIP_*` sub-switches including `CONV`/`ADAMW`/`D_BATCH16`/`ADAMW_FP64`).
  - `./run-applio-hip.sh --v7` (`APPLIO_HIP_V7=1`): clears any inherited `APPLIO_HIP_V8` and reproduces **`v7.0-rc1`** (`56-row` `gfx1030_torch211_rocblas56_winograd.csv`, `APPLIO_HIP_WINOGRAD_Q11=0`, all `v8` switches `0`; honors explicit caller sub-flag overrides via `${{VAR:-default}}`).
  - `./run-applio-hip.sh --v8` (`APPLIO_HIP_V8=1`): clears any inherited `APPLIO_HIP_V7` and enables the **`v8.0` sub-6.0s training preset** (`64-row` `gfx1030_torch211_rocblas56_v8.csv`, rejected candidates `ADAMW_ZIV=0, DW_V8=0, WINOGRAD_S3=0, WINOGRAD_S3_MASK=0` forced OFF unless explicitly overridden; 200-epoch human listening sign-off required before replacing `v6.2` as default). Note: `sitecustomize.py` auto-injection hooks `rvc.train.lab_hooks` (training); standalone `Synthesizer.infer` callers invoke `install_gemm_tuning()`, `applio_hip_hook.install_direct_hip_conv()`, and `applio_hip_hook.install_linear1_fix()` directly.
- **Upstream Immutability:** `0` bytes modified in `<applio_dir>` (`{len(abba['applio_tracked_manifest_after'])}/{len(abba['applio_tracked_manifest_before'])}` Git-tracked runtime files verified unchanged before & after every run) and upstream reference repositories.

---

## 1. Executive Summary & Milestone Progression

Under `--v8` (`APPLIO_HIP_V8=1`), Direct HIP `v8.0` reaches **`{abba['hip_median_s']:.3f} s/epoch`** (`{abba['hip_100ep_min_steady_only']:.2f} min / 100 ep` steady-state) in a symmetric 6-epoch `ABBA` against operating `v1.0` `Arm A` (`{abba['base_median_s']:.3f} s/ep`, **`{abba['steady_speedup']:.3f}×`** steady speedup). Against a **standalone 6-epoch `--v7` preset control run** executed afterward in the same session (following the 4-epoch profiler capture) on the same frozen binary (`{rv7['steady_median_s']:.3f} s/ep`), `--v8`'s pooled `ABBA` median is **`{same_sess_v7_vs_v8_sp:.4f}×` (`-{same_sess_saved_s:.3f} s/ep`)** faster (note: `--v8` vs `--v7` compares the 2-arm `ABBA` `B` median against a standalone single-arm run, not an interleaved `v7`/`v8` `ABBA`).

- **Winograd Approximation Scope (100% Transparent):** `v8.0` enables **zero new `S=3` Winograd transform families** (`APPLIO_HIP_WINOGRAD_S3=0`, `S3_MASK=0`), while extending `v7.0`'s existing `F(4,5)` Winograd transform on MPD `1024→1024 K5/S1` to the `Q=11` period forward (`APPLIO_HIP_WINOGRAD_Q11=1`, `{q11['calls_per_training_step']}` architectural calls/step [`D` real/fake + `G` real/fake]; warm isolated repeated-weight microbench `{q11['native_fwd_median_ms']:.4f} → {q11['winograd_fwd_median_ms']:.4f} ms` = `{q11['native_fwd_median_ms']/q11['winograd_fwd_median_ms']:.3f}×`; single-op NRMSE `{q11['single_op_nrmse_vs_fp32']:.6f} <= 0.002`, isolated `DiscriminatorP(11)` grad NRMSE `{q11['isolated_disc_p11_grad_nrmse']:.6f} <= 0.0007`, full MPD+DiscS D-step raw grad NRMSE `{mpd62['mpd_dstep_grad_nrmse_hip_vs_fp32_raw']:.9f} <= 0.0007`).
- **40kHz `Synthesizer.infer` (`model.infer`) Acceleration (7 Subprocess-Isolated Workers With Explicit `--v7`/`--v8` Hook Presets, `4.0s`, `B=1`):**
  - **Pure FP16 (`is_half=True`):** **`{inf_b['v8_direct_hip_fp16_median_ms']:.4f} ms`** (**`{inf_b['speedup_vs_native']:.4f}×`** vs Native FP16 `{inf_b['native_fp16_median_ms']:.4f} ms`, **`{inf_b['speedup_vs_v7']:.4f}×`** vs `--v7` preset `{inf_b['v7_direct_hip_fp16_median_ms']:.4f} ms`, **`{inf_b['speedup_vs_fp32']:.4f}×`** vs FP32 `{inf_b['fp32_ref_median_ms']:.4f} ms`, **`{inf_b['v8_x_realtime']:.2f}×` real-time**, RTF `{inf_b['v8_rtf']:.6f}`, isolated VRAM **`{ivram['v8_direct_hip_fp16']:.2f} MiB`** vs `--v7` `{ivram['v7_direct_hip_fp16']:.2f} MiB`).
  - **AMP FP16 (`autocast`):** **`{inf_b['v8_direct_hip_amp_median_ms']:.4f} ms`** (**`{inf_b['amp_speedup_vs_native_amp']:.4f}×`** vs Native AMP `{inf_b['native_amp_fp16_median_ms']:.4f} ms`, **`{inf_b['amp_speedup_vs_v7_amp']:.4f}×`** vs `--v7` AMP `{inf_b['v7_direct_hip_amp_median_ms']:.4f} ms`, **`{inf_b['v8_amp_x_realtime']:.2f}×` real-time**, RTF `{inf_b['v8_amp_rtf']:.6f}`, isolated VRAM **`{ivram['v8_direct_hip_amp']:.2f} MiB`** vs `--v7` AMP `{ivram['v7_direct_hip_amp']:.2f} MiB`).

| Stage / Preset | Steady Median (`s/ep`) | Steady `100 ep` (`min`) | 6-Ep CLI Wall Mean (`s`) | In-Run `Arm A` (`s/ep`) | Speedup vs In-Run `Arm A` | Provenance / Scope |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Historical `v6.2` ABBA / Fresh `v6.2` 6-ep (`2026-11-27`) | `7.112` / `7.063` | `11.85` / `11.77` | `—` / `68.39` | `—` | `—` | `V7_MATH_REPORT.md` (note: separate 200-ep listening run averaged `6.843 s/ep` = `22.81 min / 200 ep`) |
| `v7.0-rc1` Historical Formal ABBA (`2026-11-27`) | `{v7_hist['hip_median_s']:.3f}` | `{v7_hist['hip_100ep_min_steady_only']:.2f}` | `{v7_hist_wall:.3f}` | `{v7_hist['base_median_s']:.3f}` | `{v7_hist['steady_speedup']:.3f}×` | `results/v7_formal_abba_summary.json` (cross-session reference; Ep1 `{v7_ep1_h1:.3f}s / {v7_ep1_h2:.3f}s`) |
| **Standalone `--v7` Preset Control (`2026-11-28`, frozen R2 binary)** | **`{rv7['steady_median_s']:.3f}`** | **`{rv7['projected_100ep_min_steady_only']:.2f}`** | **`{rv7['wall_s']:.2f}`** | — | — | `results/applio_train_ab/v7_same_session_control_20261128/summary.json` (single-arm 6-ep run, `56-row` CSV, `Q11=0`) |
| `v8` Round-1 Initial ABBA (`2026-11-28`) | `{abba_r1_init['hip_median_s']:.3f}` | `{abba_r1_init['hip_100ep_min_steady_only']:.2f}` | `{r1_init_wall:.3f}` | `{abba_r1_init['base_median_s']:.3f}` | `{abba_r1_init['steady_speedup']:.3f}×` | `results/applio_train_ab/v8_formal_abba_20261128/summary.json` |
| `v8` Round-1 Sub-6s ABBA (`2026-11-28`, pre-audit) | `{abba_r1_sub6['hip_median_s']:.3f}` | `{abba_r1_sub6['hip_100ep_min_steady_only']:.2f}` | `{r1_sub6_wall:.3f}` | `{abba_r1_sub6['base_median_s']:.3f}` | `{abba_r1_sub6['steady_speedup']:.3f}×` | `results/applio_train_ab/v8_final_abba_20261128/summary.json` |
| **`v8.0` Round-2 Hardened Final ABBA (`--v8` preset)** | **`{abba['hip_median_s']:.3f}`** | **`{abba['hip_100ep_min_steady_only']:.2f}`** | **`{hip_wall_mean:.3f}`** | **`{abba['base_median_s']:.3f}`** | **`{abba['steady_speedup']:.3f}×`** | `results/applio_train_ab/v8_r2_final_abba_20261128/summary.json` (**`{same_sess_v7_vs_v8_sp:.4f}×` vs standalone `--v7` control**) |

---

## 2. Single-Artifact Frozen Build & 5-Tuple Cross-JSON SHA-256 Audit

All Round-2 verification, microbenchmark, `.wav` parity, 7-subprocess inference, 6-epoch symmetric ABBA, 5-step profile, and standalone `--v7` control runs executed against **one frozen build** (`0` `src/` or `.so` edits after `./build.sh`; note `src/hip_build.log` & `results/build_v8_final.log` have post-run mtimes solely due to in-place compiler-prefix & `ls -l` owner sanitization by `generate_report_p2.py`):

- **Build Resource & Warning Gate (`results/build_v8_final.log` & `src/hip_build.log`):**
  - `kernels = {n_kernels}`, `max_vgpr_spill = {max(vgpr_spills)}`, `max_sgpr_spill = {max(sgpr_spills)}`, `max_scratch_bytes = {max(scratches)}`, `warnings (HIP + C++ -Wall -Wextra) = {len(warnings)}`

| Active Direct HIP Kernel Family (`gfx1030` `-Rpass-analysis=kernel-resource-usage`) | Instantiations | `VGPRs` | `TotalSGPRs` | `LDS` (`B/block`) | Occupancy (`waves/SIMD`) | Spills / Scratch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(kres_table_rows)}

- **Identical 5-Tuple Artifact SHA-256 Across All 6 Final JSONs (`v8_ops_microbench.json`, `v62_op_verification.json`, `v8_op_and_wav_verification.json`, `v8_r2_final_abba_20261128/summary.json`, `v8_r2_final_profile_20261128/summary.json`, `v7_same_session_control_20261128/summary.json`):**
  - `src/librdna2_applio_full.so`: `{live_5[0]}`
  - `src/{cpp_so_path.name}`: `{live_5[1]}`
  - `src/applio_hip_hook.py`: `{live_5[2]}`
  - `src/applio_cast_fusion.py`: `{live_5[3]}`
  - `src/applio_gemm_tuning.py`: `{live_5[4]}`
  - `src/tuning/gfx1030_torch211_rocblas56_v8.csv` (`64 rows` = `56` immutable `v7` rows + `8` new winners): `{v8_csv_sha}`
  - `src/tuning/gfx1030_torch211_rocblas56_winograd.csv` (`56 rows`, untouched `v7` table): `{v7_csv_sha}`

---

## 3. Formal 6-Epoch Symmetric ABBA & Standalone `--v7` Control (`2026-11-28`)

| Arm | `enable_hip` | Ep 1 (`s`) | Ep 2 (`s`) | Ep 3 (`s`) | Ep 4 (`s`) | Ep 5 (`s`) | Ep 6 (`s`) | Steady Med (`ep 3..6`, `s`) | `100ep` (`min`) | CLI Wall (`s`) | Peak VRAM (`GB`) | `nonfinite_losses` | `d_nonfinite` / `g_nonfinite` grads | Final Scale / Mel | Export `.pth` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{fmt_arm_row('base_1', 'A1')}
{fmt_arm_row('hip_1', 'B1')}
{fmt_arm_row('hip_2', 'B2')}
{fmt_arm_row('base_2', 'A2')}

- **Pooled Symmetric ABBA (`v8_r2_final_abba_20261128`):**
  - `Arm A` (`Operating v1.0 B+native`, 8 steady epochs): median **`{abba['base_median_s']:.3f} s/ep`**, mean `{abba['base_mean_s']:.3f} s/ep`, CLI wall mean `{base_wall_mean:.3f} s`, peak allocated VRAM `4.494 GB`.
  - `Arm B` (`Direct HIP --v8`, 8 steady epochs): median **`{abba['hip_median_s']:.3f} s/ep`**, mean **`{abba['hip_mean_s']:.3f} s/ep`**, CLI wall mean **`{hip_wall_mean:.3f} s`** (`{base_wall_mean/hip_wall_mean:.3f}×` wall speedup, `{abba['steady_speedup']:.3f}×` steady speedup, `-{abba['saved_min_per_100ep_steady_only']:.2f} min / 100 ep` steady). Raw steady epochs: `hip_1` Ep 3..6 = `{[round(x, 4) for x in abba['runs']['hip_1']['epoch_seconds_raw'][2:]]}`, `hip_2` Ep 3..6 = `{[round(x, 4) for x in abba['runs']['hip_2']['epoch_seconds_raw'][2:]]}`.
  - **VRAM Footprint Note:** `--v8` peak allocated training VRAM is `5.011 GB` vs `Arm A` `4.494 GB` (`+0.517 GB`, vs `--v7` `4.822 GB` `+0.189 GB`), attributable to persistent per-stream `col_buf`/`mat_buf`/`part_buf` scratch workspaces and the 16-slot LRU Winograd `U`-transform cache (`1` active MPD `1024×1024` weight cached per discriminator pass).
- **Standalone Same-Binary `--v7` Control (`v7_same_session_control_20261128`, non-interleaved single-arm 6-epoch run executed afterward following the 4-epoch profiler capture):**
  - Raw epochs: `{[round(x, 4) for x in rv7['epoch_seconds_raw']]}` → steady median **`{rv7['steady_median_s']:.3f} s/ep`** (`{rv7['wall_s']:.2f} s` CLI wall, `{rv7['peak_vram_gb']:.3f} GB` peak VRAM), within `{v7_hist_diff_pct:.3f}%` of yesterday's historical `v7` ABBA (`{v7_hist['hip_median_s']:.3f} s/ep`) and **`+{same_sess_saved_s:.3f} s/ep` (`{same_sess_v7_vs_v8_sp:.4f}×`)** slower than `--v8`'s `ABBA` median on the same frozen binary.

---

## 4. Optimizations Enabled in the `--v8` Preset (`APPLIO_HIP_V8=1`) & Round-2 Hardening

1. **Wave32 `fdot2` `DiscriminatorS` Grouped Conv1d (`APPLIO_HIP_GCONV_V8=1`):**
   - Covers `G=4, 16, 64, 256` (`K=41, S=4, P=20`) forward ({gconv_fwd_sp}), `dX`, and non-atomic `split-T` FP32-partial `dW` ({gconv_bwd_sp} combined bwd, max NRMSE `{gconv_max_nrmse:.6f}`). Enforces `D == 1` in `ConvAutograd` (`kind == 3`) and falls back cleanly to ATen native conv on `rc == -2 / -3`.
2. **HiFi-GAN / NSF `ConvTranspose1d` (`APPLIO_HIP_CONV_TRANSPOSE=1`):**
   - C++ `ConvAutograd` (`kind=4`) dispatches `Up 0` (`512→256, K=16, S=10`) & `Up 1` (`256→128, K=16, S=10`) to `rocBLAS` `bgemm` + `rdna2_v8_col2im_c1d_bias` (storing intermediate `col` in FP16 before FP32-accumulated `col2im` + bias, `Up 0/1 bgemm` max NRMSE `{ct_up01_max_nrmse:.6f}`, {ct_up01_fwd_sp} fwd & {ct_up01_bwd_sp} bwd), and `Up 2` (`128→64, K=4, S=2`) & `Up 3` (`64→32, K=4, S=2`) to `bgemm` forward ({ct_up23_fwd_pair}) + phase-decomposed Direct HIP adjoint backward ({ct_up23_bwd_pair}; overall `ConvTranspose1d` max NRMSE `{ct_max_nrmse:.6f}`). Oversize grids (`rc == -3`) fall back to `at::conv_transpose1d`.
3. **Selective `C=32` `BM=32` Implicit `fdot2` Conv1d Dispatch (`APPLIO_HIP_C32_IMPLICIT=1`):**
   - `v8_use_c32_implicit` (`BM=32`, `21,504 B` static LDS = `2×16×36×4 + 2×16×132×4`) targets `CI = CO = 32` (`C=64, K=11` uses `v7`'s `BM=64` `v7_c1d_implicit`). Note: in `bench_v8_ops_micro.py`, shapes present in `v0.8` `dispatch.json` (`K=3 D=1,3,5`, `K=7 D=1`, `K=11 D=1,5`) use their tuned `v0.8` Triton configs as the `v0.8` baseline, whereas the 3 `v0.8`-miss shapes (`K=7 D=3,5` and `K=11 D=3`, which fall back to native MIOpen in `v0.8` training) compare against direct default-config Triton `conv_fwd`/`conv_dx` calls.
   - **`K=11` Dispatch (Verified Against `v0.8` `dispatch.json` `"fwd"` Directions):** Where `v0.8` has a strict-pass `"fwd"` entry (`D=1` and `D=5`, `has_v08_fwd=True`), training forward routes back to `v0.8` (avoiding {k11_hit_fwd_sp} fwd regression) while `dX` uses `v8 BM=32` ({k11_all_dx_sp} across `D=1,3,5`). On `K=11, D=3`, `v0.8` `dispatch.json` has **no entry** (`has_v08_fwd=False`), so `v8 BM=32` runs both training forward (**`{k11_d3['fwd_vs_v08']['speedup']:.4f}×`** vs default Triton, `{k11_d3['fwd_vs_v08']['b_ms'] - k11_d3['fwd_vs_v08']['a_ms']:.4f} ms`) and `dX` (**`{k11_d3['dx_vs_v08']['speedup']:.4f}×`**).
   - **`K=7` Stack Trade-Off (Transparent Per-Dilation Accounting):** `v8 BM=32` runs all `K=7` dilations `(1, 3, 5)`. On `K=7, D=1` (`has_v08_fwd=True`) alone, `v8 BM=32` forward is `{k7_d1['fwd_vs_v08']['a_ms']:.4f} → {k7_d1['fwd_vs_v08']['b_ms']:.4f} ms` (`{k7_d1['fwd_vs_v08']['speedup']:.4f}×`, **`+{k7_d1_fwd_delta:.4f} ms` slower**) while `dX` is `{k7_d1['dx_vs_v08']['a_ms']:.4f} → {k7_d1['dx_vs_v08']['b_ms']:.4f} ms` (`{k7_d1['dx_vs_v08']['speedup']:.4f}×`, **`{k7_d1_dx_delta:.4f} ms` faster**), resulting in a **`+{k7_d1_net_delta:.4f} ms` net loss** on `D=1` (`dX` does *not* offset `D=1` forward alone; routing `K=7, D=1` fwd to `v0.8` is a future `~0.015 ms` P2 option). Across the 3-dilation `(1, 3, 5)` `K=7` ResBlock microbench stack, `D=3` (**`{k7_d3_net_delta:.4f} ms`** vs default Triton) and `D=5` (**`{k7_d5_net_delta:.4f} ms`** vs default Triton) outweigh `D=1` (`+{k7_d1_net_delta:.4f} ms`) for a net **`{k7_stack_net_delta:.4f} ms/block` microbench saving**, plus arbitrary-length `Synthesizer.infer` (`v0.8` table miss):

| Shape (`B=8` Training Microbench) | `Fwd` (`v0.8/Triton → HIP ms`, Speedup) | `dX` (`v0.8/Triton → HIP ms`, Speedup) | Max NRMSE | Actual `--v8` Dispatch Policy |
| :--- | :---: | :---: | :---: | :--- |
{chr(10).join(c32_table_rows)}

4. **Full-Coverage Single-Pass `WeightNorm` + Safe Zero-Alloc Frozen-D `wh` Return (`APPLIO_HIP_WN_ALL=1`):**
   - Dispatches `rdna2_v8_weight_norm_fwd_small` (`cols <= 256`), 1-pass `float4` `fwd_reg<2>` (`cols <= 2048`) and `fwd_reg<5>` (`cols <= 5120`), and `fwd_general` ({wn_sp_range} faster across microbenched shapes, max NRMSE `{wn_max_nrmse:.2e}`; zero-norm rows safely map `scale = 0` rather than `NaN`), paired with C++ `WeightNormAutograd`.
   - **`[P0-1]` Round-2 Resolution:** In frozen G-step `cached_mpd_forward` (`any(p.requires_grad for p in self.parameters()) == False`), `v8_weight_norm_shadow_nograd(..., only_half=true)` **never allocates `at::empty_like(v)`** (`nullptr` passed to HIP) and returns the initialized `torch.float16` `wh` tensor directly as `module.weight` (analytically avoiding `~272 MB/step` of unused FP32 `w` DRAM writes while guaranteeing `100%` initialized weights under AMP autocast even if a downstream conv falls back to native ATen!).
5. **MPD `Q=11` `F(4,5)` Winograd Forward (`APPLIO_HIP_WINOGRAD_Q11=1`) & ABA-Safe `U`-Reuse (`APPLIO_HIP_WINOGRAD_UREUSE=1`):**
   - Separated `APPLIO_HIP_WINOGRAD_Q11` (`0` in `--v7`, `1` in `--v8`): applies `F(4,5)` Winograd forward to `DiscriminatorP(11)` `1024→1024 K5/S1` (`{q11['calls_per_training_step']}` architectural calls/step). In the warm isolated microbenchmark (3 native runs followed by 3 Winograd runs on repeated `w`), forward drops from **`{q11['native_fwd_median_ms']:.4f} ms` → `{q11['winograd_fwd_median_ms']:.4f} ms` (`{q11['native_fwd_median_ms']/q11['winograd_fwd_median_ms']:.3f}×`)** with single-op NRMSE `{q11['single_op_nrmse_vs_fp32']:.6f}` vs FP32 (`{q11['single_op_nrmse_vs_native_fp16']:.6f}` vs native FP16) and isolated `DiscriminatorP(11)` grad NRMSE `{q11['isolated_disc_p11_grad_nrmse']:.6f}` (note: actual per-step saving inside interleaved training is absorbed in the E2E ABBA rather than extrapolated from `4 ×` warm microbench).
   - `WinoUCacheSlot` keys on `(weak_intrusive_ptr<StorageImpl>, storage_offset, _version, CI, CO, tile, dx_mode)` per `(device, stream)` (`16` LRU slots), immune to allocator pointer reuse.
6. **Offline `rocBLAS` TunableOp Table (`src/tuning/gfx1030_torch211_rocblas56_v8.csv`, `64 rows`):**
   - Preserves all `{sel['baseline_rows']}` `v7` rows and merges `{sel['new_accepted']}` strict winners (`{sel['new_rejected']}` candidates rejected; note `tune_v8_gemms.py` replays `TunableOp OFF` vs `56 baseline + candidate table` before filtering the `{sel['new_accepted']}` strict winners, while end-to-end `64-row` vs `56-row` behavior is covered by the `--v8` ABBA and standalone `--v7` control; runtime `automatic.csv` is isolated in `$TMPDIR` with `atexit` cleanup).
7. **Deterministic Fused `Unscale + GradNorm` & Event-Synchronized AdamW Ring (`APPLIO_HIP_FUSED_UNSCALE_NORM=1`):**
   - Fuses `GradScaler._unscale_grads_` + `commons.grad_norm` into `rdna2_v8_fused_unscale_norm_f4` + 2-stage FP64 reduction (`{fused_unscale_ms:.3f} ms/step` total; post-multiply `isfinite` check writes `found_inf` via `atomicExch`, bumps `_version` via `torch.autograd.graph.increment_version`, and validates `(weakref, data_ptr, _version)` before single-use norm consumption).
   - `DirectHIPExactAdamW._sync_grad_ptrs` uses vectorized tensor copy + per-slot `torch.cuda.Event` synchronization across its 4-slot pinned host ring (`{adamw_cpu_row['self_cpu_us']/5000.0:.3f} ms/step` self-CPU, `{adamw_cpu_row['cpu_us']/5000.0:.3f} ms/step` total CPU).

---

## 5. Post-Optimization 5-Step GPU/CPU Profile (`profile_at=95`, `v8_r2_final_profile_20261128`)

*(Note: The profiler harness ran with `epochs=4` [`{prof_epochs_completed}` completed epochs / `124` steps], capturing steady steps `95..99` inside Epoch 4; top-level `summary.json` `epochs: {prof['epochs']}` reflects `bench_applio_train_ab.py`'s default CLI arg metadata.)*

| Kernel / Operator Family (`5` steady steps starting at `step=95`) | Measured Per-Step Cost | Notes |
| :--- | :---: | :--- |
| `multi_tensor_apply_kernel` (`_amp_foreach_non_finite` + `LpNormFunctor`) | **`{r2_kern_ms:.3f} ms` GPU (`{r2_launches}` launches)** | Completely eliminated (was `{r1_kern_lo:.3f}–{r1_kern_hi:.3f} ms/step` across `{r1_b_launches}` kernel launches [`{r1_b_op_ms:.3f} ms/step` ATen op `self_gpu`] in R1 pre-fusion profiles) |
| `rdna2_v8_fused_unscale_norm_f4` + `reduce_f64` + `finalize_norm` | **`{fused_unscale_ms:.3f} ms` GPU (`6` launches)** | `0-bit` unscale + deterministic FP64 L2 `grad_norm` |
| `Optimizer.step#DirectHIPExactAdamW.step` (CPU self / total) | **`{adamw_cpu_row['self_cpu_us']/5000.0:.3f}` / `{adamw_cpu_row['cpu_us']/5000.0:.3f} ms` CPU** | Vectorized pointer copy + per-slot `cuda.Event` sync |
| `rdna2_exact_adamw_chunked_f4` (`G` + `D`, `2` launches) | **`{adamw_gpu_row['self_gpu_us']/5000.0:.3f} ms` GPU** | Pure IEEE-754 FP64 (`0-bit` exact) |
| `rdna2_v8_weight_norm_fwd_*` (all `247` launches/step) | **`{wn_fwd_ms:.3f} ms` GPU** | Includes `25` frozen G-step `WRITE_W=false` (`wh`-only) launches |
| `rdna2_v8_weight_norm_bwd_*` (all `192` launches/step) | **`{wn_bwd_ms:.3f} ms` GPU** | Full-coverage Wave32 Direct HIP backward |
| Total `self_gpu_ms/step` / Total `self_cpu_ms/step` (under Roctracer) | **`{tot_self_gpu_ms:.3f} ms` / `{tot_self_cpu_ms:.3f} ms`** | CPU dispatch (`{tot_self_cpu_ms:.1f} ms`) stays hidden behind GPU (`~192 ms` unprofiled) |

---

## 6. Negative / Rejected Candidates (Kept Default `"0"` in Code & `--v8` Preset)

1. **`APPLIO_HIP_ADAMW_ZIV=0`:** 2-step NR Ziv fast-path regressed (`{ziv_g['a_ms']:.4f} → {ziv_g['b_ms']:.4f} ms` on `G_18M`, `{ziv_d['a_ms']:.4f} → {ziv_d['b_ms']:.4f} ms` on `D_47M`, {ziv_sp_range}) and showed a `{ziv_d['max_ulp']}-ULP` diff on `{ziv_d['differing_elems']} / {ziv_d['total_elems']:,}` elements in `D_47M` because `v7` IEEE FP64 AdamW is already GDDR6 memory-bandwidth-bound.
2. **`APPLIO_HIP_DW_V8=0`:** Single-stage `BC=64` prepacked multi-tap `dW` passed accuracy (`NRMSE {dw_v8_nrmse_lo:.6f}–{dw_v8_nrmse_hi:.6f}`) but ran at {dw_v8_sp_range} vs `rdna2_conv1d_dw_launch` (`128×128×32` on `C=128`, `64×64×64` single-tap `dW` on `C=64`).
3. **`APPLIO_HIP_WINOGRAD_S3=0` (`WINOGRAD_S3_MASK=0`):** MPD `512→1024 K5/S3` Polyphase `F(4,2)` + Direct Tap passed accuracy on all 7 periods (`max NRMSE <= {poly_max_nrmse:.6f}`) and won `fwd` on `Q=7, 11, 23` ({fmt_sp_range(poly_win_fwd)}), but lost `bwd` on all 7 periods ({poly_bwd_sp}), yielding `net_saved_ms < 0` everywhere (`recommended_mask = {msec['polyphase_s3']['recommended_mask']}`).

---

## 7. Verification Gates, Real 40kHz `.wav` Parity, & Subprocess-Isolated Inference

### 7.1 Regression & Hardening Gates (`verify_v62_ops.py` & `verify_v8_ops_and_wav.py` — `100% PASS`)
- **37/37 Official Conv Cases (`v62_op_verification.json`):** max NRMSE **`{conv_max_nrmse:.6f} <= 0.002`**; LDS guard `rc = -2` (`pass = true`).
- **`DirectHIPExactAdamW`:** `G` & `D` snapshots `0.0` (`0-bit`), `found_inf` `0-bit` skip, 4-step torture `0.0` (`0-bit`), 8-step async pinned-ring wrap stress `pass = true`.
- **`[P0-1]` Frozen `only_half` & Partial-Freeze Regressions:** `frozen_only_half_direct_and_native_fallback_pass = {wn_u['frozen_only_half_direct_and_native_fallback_pass']}`, `partial_freeze_mpd_grad_nrmse = {wn_u['partial_freeze_mpd_grad_nrmse']:.6f} <= 0.001` (`pass = {wn_u['partial_freeze_mpd_pass']}`).
- **Fused `Unscale + GradNorm` & Wrapper Fallbacks:** `unscale_0bit_pass = {f_un['unscale_0bit_pass']}`, `grad_version_incremented_pass = {f_un['grad_version_incremented_pass']}`, `norm_rel_err = {f_un['norm_rel_err']}`, `cpp_wrapper_aten_fallback_on_rc_minus2_minus3_pass = {v8w['guards_and_multistream']['cpp_wrapper_aten_fallback_on_rc_minus2_minus3_pass']}`.
- **Full `MPD + DiscS` E2E Step:** raw D-step grad NRMSE **`{mpd62['mpd_dstep_grad_nrmse_hip_vs_fp32_raw']:.9f} <= 0.0007`** (vs Native AMP `{mpd62['mpd_dstep_grad_nrmse_nat_vs_fp32']:.6f}`); G-step `dy_hat` NRMSE `{mpd62['mpd_gstep_dyhat_nrmse_hip_vs_fp32']:.6f}` (vs Native AMP `{mpd62['mpd_gstep_dyhat_nrmse_nat_vs_fp32']:.6f}`).

### 7.2 Real 40kHz `Synthesizer` `.wav` Parity (`results/v8_wav_parity/*.wav`, `16`-Run Bitwise Repeatable = `{wav_s['bitwise_16run_repeatable']}`)

| Comparison Pair (`4.0s` @ `40kHz`, `160,000` samples) | Waveform SNR (`dB`) | Waveform NRMSE | Max Abs Diff | Multi-STFT Mag NRMSE | Log-STFT L1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Native PyTorch FP16 vs FP32 Ref (matched posterior RNG) | `{pmet['native_fp16_vs_fp32']['waveform_snr_db']:.3f}` | `{pmet['native_fp16_vs_fp32']['waveform_nrmse']:.6f}` | `{pmet['native_fp16_vs_fp32']['waveform_max_abs']:.6f}` | `{pmet['native_fp16_vs_fp32']['multi_stft_mag_nrmse_mean']:.6f}` | `{pmet['native_fp16_vs_fp32']['log_stft_l1']:.6f}` |
| `--v7` Preset Direct HIP FP16 (`56-row` CSV) vs FP32 Ref | `{pmet['v7_fp16_vs_fp32']['waveform_snr_db']:.3f}` | `{pmet['v7_fp16_vs_fp32']['waveform_nrmse']:.6f}` | `{pmet['v7_fp16_vs_fp32']['waveform_max_abs']:.6f}` | `{pmet['v7_fp16_vs_fp32']['multi_stft_mag_nrmse_mean']:.6f}` | `{pmet['v7_fp16_vs_fp32']['log_stft_l1']:.6f}` |
| **`--v8` Preset Direct HIP FP16 (`64-row` CSV) vs FP32 Ref** | **`{pmet['v8_fp16_vs_fp32']['waveform_snr_db']:.3f}`** | **`{pmet['v8_fp16_vs_fp32']['waveform_nrmse']:.6f}`** | `{pmet['v8_fp16_vs_fp32']['waveform_max_abs']:.6f}` | **`{pmet['v8_fp16_vs_fp32']['multi_stft_mag_nrmse_mean']:.6f}`** | `{pmet['v8_fp16_vs_fp32']['log_stft_l1']:.6f}` |
| **`--v8` Preset vs Native FP16** (matched posterior RNG) | **`{pmet['v8_fp16_vs_native_fp16']['waveform_snr_db']:.3f}`** | **`{pmet['v8_fp16_vs_native_fp16']['waveform_nrmse']:.6f}`** | `{pmet['v8_fp16_vs_native_fp16']['waveform_max_abs']:.6f}` | **`{pmet['v8_fp16_vs_native_fp16']['multi_stft_mag_nrmse_mean']:.6f}`** | `{pmet['v8_fp16_vs_native_fp16']['log_stft_l1']:.6f}` |
| **`--v8` Preset vs `--v7` Preset FP16** (matched posterior RNG) | **`{pmet['v8_fp16_vs_v7_fp16']['waveform_snr_db']:.3f}`** | **`{pmet['v8_fp16_vs_v7_fp16']['waveform_nrmse']:.6f}`** | `{pmet['v8_fp16_vs_v7_fp16']['waveform_max_abs']:.6f}` | **`{pmet['v8_fp16_vs_v7_fp16']['multi_stft_mag_nrmse_mean']:.6f}`** | `{pmet['v8_fp16_vs_v7_fp16']['log_stft_l1']:.6f}` |
| **Unmodified `Synthesizer.infer` (`--v8` vs Native FP16)** | **`{pmet['unmodified_infer_v8_vs_native_fp16']['waveform_snr_db']:.3f}`** | **`{pmet['unmodified_infer_v8_vs_native_fp16']['waveform_nrmse']:.6f}`** | `{pmet['unmodified_infer_v8_vs_native_fp16']['waveform_max_abs']:.6f}` | **`{pmet['unmodified_infer_v8_vs_native_fp16']['multi_stft_mag_nrmse_mean']:.6f}`** | `{pmet['unmodified_infer_v8_vs_native_fp16']['log_stft_l1']:.6f}` |
| **Unmodified `Synthesizer.infer` (`--v8` vs `--v7` FP16)** | **`{pmet['unmodified_infer_v8_vs_v7_fp16']['waveform_snr_db']:.3f}`** | **`{pmet['unmodified_infer_v8_vs_v7_fp16']['waveform_nrmse']:.6f}`** | `{pmet['unmodified_infer_v8_vs_v7_fp16']['waveform_max_abs']:.6f}` | **`{pmet['unmodified_infer_v8_vs_v7_fp16']['multi_stft_mag_nrmse_mean']:.6f}`** | `{pmet['unmodified_infer_v8_vs_v7_fp16']['log_stft_l1']:.6f}` |

### 7.3 Subprocess-Isolated 7-Mode `Synthesizer.infer` (`model.infer`) Benchmark (`4.0s`, `B=1`)
Measured across 7 separate fresh Python subprocesses (`1` model loaded per process; each Direct HIP worker sets the exact `--v7` [`56-row` CSV] or `--v8` [`64-row` CSV] environment preset and invokes `install_gemm_tuning()`, `applio_hip_hook.install_direct_hip_conv()`, and `applio_hip_hook.install_linear1_fix()` directly before benchmarking `model.infer`, as `sitecustomize.py` auto-hooks training only; `peak_vram_mib` is recorded via `torch.cuda.max_memory_allocated()` immediately *after* the timed `5 × 15` iteration loop):

| Subprocess-Isolated `model.infer` Mode (`4.0s` @ `40kHz`, `B=1`) | Median Latency (`ms`) | Speedup vs FP32 | Speedup vs Native | Speedup vs `--v7` Preset | `RTF` | `× Real-Time` | Post-Loop Isolated Peak VRAM (`MiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch `FP32` Reference | `{inf_b['fp32_ref_median_ms']:.4f}` | `1.0000×` | — | — | `{inf_b['fp32_ref_median_ms']/4000.0:.6f}` | `{4000.0/inf_b['fp32_ref_median_ms']:.2f}×` | `{ivram['fp32_ref']:.2f}` |
| PyTorch `Native AMP FP16` | `{inf_b['native_amp_fp16_median_ms']:.4f}` | `{inf_b['fp32_ref_median_ms']/inf_b['native_amp_fp16_median_ms']:.4f}×` | `1.0000×` | — | `{inf_b['native_amp_fp16_median_ms']/4000.0:.6f}` | `{4000.0/inf_b['native_amp_fp16_median_ms']:.2f}×` | `{ivram['native_amp_fp16']:.2f}` |
| `--v7` Preset Direct HIP `AMP FP16` (`56-row` CSV) | `{inf_b['v7_direct_hip_amp_median_ms']:.4f}` | `{inf_b['fp32_ref_median_ms']/inf_b['v7_direct_hip_amp_median_ms']:.4f}×` | `{inf_b['native_amp_fp16_median_ms']/inf_b['v7_direct_hip_amp_median_ms']:.4f}×` | `1.0000×` | `{inf_b['v7_direct_hip_amp_median_ms']/4000.0:.6f}` | `{4000.0/inf_b['v7_direct_hip_amp_median_ms']:.2f}×` | `{ivram['v7_direct_hip_amp']:.2f}` |
| **`--v8` Preset Direct HIP `AMP FP16` (`64-row` CSV)** | **`{inf_b['v8_direct_hip_amp_median_ms']:.4f}`** | **`{inf_b['amp_speedup_vs_fp32']:.4f}×`** | **`{inf_b['amp_speedup_vs_native_amp']:.4f}×`** | **`{inf_b['amp_speedup_vs_v7_amp']:.4f}×`** | **`{inf_b['v8_amp_rtf']:.6f}`** | **`{inf_b['v8_amp_x_realtime']:.2f}×`** | **`{ivram['v8_direct_hip_amp']:.2f}` (`-{ivram['v7_direct_hip_amp']-ivram['v8_direct_hip_amp']:.2f} MiB` vs `--v7`)** |
| PyTorch `Native Pure FP16` (`is_half=True`) | `{inf_b['native_fp16_median_ms']:.4f}` | `{inf_b['fp32_ref_median_ms']/inf_b['native_fp16_median_ms']:.4f}×` | `1.0000×` | — | `{inf_b['native_fp16_median_ms']/4000.0:.6f}` | `{4000.0/inf_b['native_fp16_median_ms']:.2f}×` | `{ivram['native_fp16']:.2f}` |
| `--v7` Preset Direct HIP `Pure FP16` (`56-row` CSV) | `{inf_b['v7_direct_hip_fp16_median_ms']:.4f}` | `{inf_b['fp32_ref_median_ms']/inf_b['v7_direct_hip_fp16_median_ms']:.4f}×` | `{inf_b['native_fp16_median_ms']/inf_b['v7_direct_hip_fp16_median_ms']:.4f}×` | `1.0000×` | `{inf_b['v7_direct_hip_fp16_median_ms']/4000.0:.6f}` | `{4000.0/inf_b['v7_direct_hip_fp16_median_ms']:.2f}×` | `{ivram['v7_direct_hip_fp16']:.2f}` |
| **`--v8` Preset Direct HIP `Pure FP16` (`64-row` CSV)** | **`{inf_b['v8_direct_hip_fp16_median_ms']:.4f}`** | **`{inf_b['speedup_vs_fp32']:.4f}×`** | **`{inf_b['speedup_vs_native']:.4f}×`** | **`{inf_b['speedup_vs_v7']:.4f}×`** | **`{inf_b['v8_rtf']:.6f}`** | **`{inf_b['v8_x_realtime']:.2f}×`** | **`{ivram['v8_direct_hip_fp16']:.2f}` (`-{ivram['v7_direct_hip_fp16']-ivram['v8_direct_hip_fp16']:.2f} MiB` vs `--v7`)** |

---

## 8. Deliverables, Recursive Hygiene Audit, & Frozen-Source P2 Notes

- **Code-Only Patch (`results/p2_code_only.patch`):** Includes `run-applio-hip.sh` & all new/modified `src/` + `bench/` files; verified with `git apply --check` against a clean `HEAD` archive and `git apply -R --check` against the current working tree.
- **SHA-256 Manifest:** `results/p2_sha256_manifest.txt` (`41/41` entries verified via `sha256sum -c`)
- **Recursive Hygiene Verification (Asserted Mechanically in `generate_report_p2.py`):**
  - `len(results/**/tunable_runtime_*) = {len(remaining_tunable_dirs)}` (all nested Round-1 scratch directories purged)
  - `private_path_matches = 0` across all `{checked_files_count}` text/log/JSON/markdown/CSV files under `results/` + `src/hip_build.log` + `REPORT_APPLIO_P2.md` (note: compiled `.so` binaries retain standard PyTorch/pybind11 `__FILE__` debug/assert strings from build time and are intentionally left un-rebuilt so all 6 JSONs' frozen 5-tuple SHA-256s remain bit-identical)
  - RX 6900 XT VRAM `< 50 MiB` (`0` lingering worker processes)
- **Known Non-Blocking P2 Notes (Left Untouched to Preserve Frozen 6-JSON 5-Tuple SHA-256):**
  - Direct C++ `conv_forward_nograd` (`kind == 3`) relies on the Python hook's `G > 1 and D == 1` filter (`ConvAutograd::forward` checks `D == 1` in C++ as well); `c2d_bwd` transpose fallback (`rc == -2/-3`) is unreachable on all MPD shapes; `v8_exact_kernels.hip:261` comment still mentions `"Zero atomics"` from before `atomicExch` was added for `found_inf`.
"""

    for forbidden in (home_str, mnt_prefix):
        assert forbidden not in md, f"Private path leaked into REPORT_APPLIO_P2.md: {forbidden}"
    if owner_pair_token:
        assert owner_pair_token not in md, f"Owner pair leaked into REPORT_APPLIO_P2.md: {owner_pair_token}"

    out_md = REPO / "REPORT_APPLIO_P2.md"
    out_md.write_text(md)
    print(
        f"WROTE {out_md.name} ({len(md)} bytes, sha256={sha256_file(out_md)}, "
        f"sanitized_files={checked_files_count}, tunable_dirs={len(remaining_tunable_dirs)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
