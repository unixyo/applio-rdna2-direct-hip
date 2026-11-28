"""Frozen-build ABBA of real RMVPE + HuBERT + Synthesizer RVC conversion.

Primary: as-shipped v9 FP32 vs v10's scoped Synthesizer AMP.
Secondary: matched AMP v9/v10, explicitly separating the precision effect.
Stock chunk configuration remains untouched; short-chunk stress is labelled.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import types

from v10_harness_common import (
    REPO_DIR, SRC_DIR, frozen_artifacts, gpu_idle_gate, inside_repo,
    isolated_environment, preset_environment,
)
APP = REPO_DIR / "runtime/applio"
CASES = {
    "stock16": (16, (1, 6, 38, 41), "source default"),
    "stock60": (60, (1, 6, 38, 41), "source default"),
    "stockfull": ("full", (1, 6, 38, 41), "source default, entire 273.9s recording"),
    "short16": (16, (1, 1, 4, 6), "explicit short-chunk stress"),
    "short60": (60, (1, 1, 4, 6), "explicit short-chunk stress"),
}
SEED = 20261128

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

def source_audit():
    initial = json.loads((REPO_DIR/"results/v10/runtime_isolation.json").read_text())
    source = Path(initial["source"])
    result = {}
    for rel in initial["tracked_before"]:
        p = source/rel
        result[rel] = (hashlib.sha256(os.fsencode(os.readlink(p))).hexdigest()
                       if p.is_symlink() else sha(p) if p.is_file() else None)
    assert result == initial["tracked_before"], "read-only source files changed"
    return {"tracked_count": len(result), "source_unchanged": True,
            "tracked_digest": hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()}

def metrics(actual, reference):
    import numpy as np
    from scipy.signal import stft
    a, b = np.asarray(actual, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if a.shape != b.shape:
        return {"shape_match": False, "actual_samples": a.size, "reference_samples": b.size}
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    if not finite:
        return {"shape_match": True, "finite": False}
    den = max(float(np.mean(b*b)), 1e-30)
    mse = float(np.mean((a-b)**2))
    stft_errors = []
    for n in (512, 1024, 2048):
        _, _, aa = stft(a, fs=40000, window="hann", nperseg=n,
                         noverlap=3*n//4, nfft=n, boundary="even", padded=False)
        _, _, bb = stft(b, fs=40000, window="hann", nperseg=n,
                         noverlap=3*n//4, nfft=n, boundary="even", padded=False)
        ma, mb = np.abs(aa), np.abs(bb)
        stft_errors.append(float(np.sqrt(np.mean((ma-mb)**2) /
                                        max(float(np.mean(mb*mb)), 1e-30))))
    return {"shape_match": True, "finite": finite,
            "waveform_snr_db": float(10*np.log10(den/max(mse, 1e-30))),
            "waveform_nrmse": float(np.sqrt(mse/den)),
            "waveform_max_abs": float(np.abs(a-b).max()),
            "multi_stft_mag_nrmse": stft_errors,
            "multi_stft_mag_nrmse_mean": statistics.mean(stft_errors)}

def worker(args):
    out = inside_repo(Path(args.output))
    out.mkdir(parents=True, exist_ok=True)
    frozen = frozen_artifacts()
    audit_before = source_audit()
    isolated_environment(os.environ, REPO_DIR/"runtime/pipeline")
    os.environ["APPLIO_DIR"] = str(APP)
    os.environ["APPLIO_DIRECT_HIP"] = "0"  # Install only the explicit inference hooks below.
    sys.path[:0] = [str(SRC_DIR), str(APP)]
    os.chdir(APP)
    import numpy as np
    import soundfile as sf
    import torch
    torch.set_num_threads(8)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    from rvc.lib.algorithm.synthesizers import Synthesizer
    from rvc.lib.utils import HubertModelWithFinalProj
    from rvc.infer.pipeline import Pipeline
    from v10_pipeline_hook import AutocastSynthesizer, install as install_pipeline, state as pipeline_state
    use_hip = args.worker.startswith(("v9_", "v10_"))
    tuning = None
    C = None
    from v10_resblock_hook import statistics as resblock_statistics
    if use_hip:
        import applio_hip_hook as H
        from applio_gemm_tuning import install_gemm_tuning
        tuning = install_gemm_tuning(out)
        H.install_direct_hip_conv()
        H.install_linear1_fix()
        C = H._get_cpp()
    if args.worker.startswith("v10_"):
        install_pipeline(Pipeline)

    startup = time.perf_counter()
    manifest = json.loads((REPO_DIR/"results/v10/pipeline_inputs/manifest.json").read_text())
    ckpt_path = Path(manifest["checkpoint"])
    cpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    config = list(cpt["config"])
    config[-3] = cpt["weight"]["emb_g.weight"].shape[0]
    net = Synthesizer(*config, use_f0=cpt.get("f0", True),
                      text_enc_hidden_dim=768 if cpt.get("version") == "v2" else 256,
                      vocoder=cpt.get("vocoder", "HiFi-GAN"))
    missing, unexpected = net.load_state_dict(cpt["weight"], strict=False)
    del cpt
    # Match VoiceConverter.setup_network: keep its recursive weight_norm hooks.
    # A harness-only materialization would overstate deployed pipeline performance.
    wn_removed = 0
    if hasattr(net, "enc_q"):
        del net.enc_q
    net.requires_grad_(False).eval().to("cuda:0").float()
    embedder_dir = APP/"rvc/models/embedders/embedders_custom/KLM-SVM"
    hubert = HubertModelWithFinalProj.from_pretrained(str(embedder_dir), local_files_only=True)
    hubert.requires_grad_(False).eval().to("cuda:0").float()
    torch.cuda.synchronize()
    setup_s = time.perf_counter()-startup

    class SynthProbe:
        def __init__(self, model):
            self.model = model
            self.frames = []
        def infer(self, *a, **kw):
            self.frames.append(int(a[0].shape[1]))
            return self.model.infer(*a, **kw)
        def __getattr__(self, name):
            return getattr(self.model, name)

    probe = SynthProbe(net)
    synth = probe
    # v10 adds this context in its production hook. Other AMP arms use the
    # exact same local adapter solely as an explicitly matched precision control.
    if args.worker.endswith("_amp") and not args.worker.startswith("v10_"):
        synth = AutocastSynthesizer(probe, torch)
    records = {}
    for case in args.cases.split(","):
        clip_key, split, description = CASES[case]
        cfg = types.SimpleNamespace(device="cuda:0", x_pad=split[0], x_query=split[1],
                                    x_center=split[2], x_max=split[3])
        pipe = Pipeline(40000, cfg)
        chunks = []
        voice_conversion = pipe.voice_conversion
        def voice_probe(self, model, net_g, sid, audio0, *a, **kw):
            chunks.append(int(audio0.shape[0]))
            return voice_conversion(model, net_g, sid, audio0, *a, **kw)
        pipe.voice_conversion = types.MethodType(voice_probe, pipe)
        input_metadata = manifest["clips"][str(clip_key)]
        input_path = Path(input_metadata["path"])
        input_seconds = float(input_metadata.get("duration_s", input_metadata["samples"]/16000))
        assert sha(input_path) == input_metadata["sha256"]
        samples = []
        waveform = None
        expected_chunks = None
        skipped_before = pipeline_state()["chunk_purges_skipped"]
        block_before = resblock_statistics()
        for iteration in range(args.warmups + args.repeats):
            chunks.clear()
            probe.frames.clear()
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            audio, input_sr = sf.read(input_path, dtype="float32")
            assert input_sr == 16000
            peak = float(np.abs(audio).max()) / 0.95
            if peak > 1:
                audio /= peak
            with torch.no_grad():
                converted = pipe.pipeline(
                    model=hubert, net_g=synth, sid=0, audio=audio, pitch=0,
                    f0_method="rmvpe", file_index="", index_rate=0.0,
                    pitch_guidance=True, volume_envelope=1.0, version="v2", protect=0.33,
                    f0_autotune=False, f0_autotune_strength=1.0,
                    proposed_pitch=False, proposed_pitch_threshold=155.0)
            sf.write(out/f"{case}_latest.wav", converted, 40000, subtype="FLOAT")
            torch.cuda.synchronize()
            wall = time.perf_counter()-begin
            row = {"wall_s": wall, "timed": iteration >= args.warmups,
                   "iteration": iteration, "chunk_input_samples_16k": list(chunks),
                   "synth_frames": list(probe.frames),
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                   "finite": bool(np.isfinite(converted).all()), "samples": len(converted)}
            assert row["finite"] and len(converted)>0
            if expected_chunks is None:
                expected_chunks = list(chunks)
            assert chunks == expected_chunks
            if case != "stock16":
                assert len(chunks)>1, f"{case} failed actual multi-chunk contract"
            samples.append(row)
            if waveform is None and iteration >= args.warmups:
                waveform = np.asarray(converted, dtype=np.float32).copy()
                sf.write(out/f"{case}.wav", waveform, 40000, subtype="FLOAT")
            print(json.dumps({"mode":args.worker,"case":case,**row}), flush=True)
        block_after = resblock_statistics()
        if args.worker.startswith("v10_"):
            assert block_after["calls"] > block_before["calls"], f"{case}: v10 fused ResBlock was not used"
        records[case] = {
            "input_seconds": input_seconds, "chunk_config": list(split), "chunk_policy": description,
            "sample_rate":40000, "input":str(input_path), "rows":samples,
            "chunk_count":len(expected_chunks),
            "chunk_input_seconds":[n/16000 for n in expected_chunks],
            "wave_path":str(out/f"{case}.wav"), "wave_sha256":sha(out/f"{case}.wav"),
            "latest_wave_path":str(out/f"{case}_latest.wav"),
            "latest_wave_sha256":sha(out/f"{case}_latest.wav"),
            "v10_resblock_before":block_before, "v10_resblock_after":block_after,
            "median_wall_s":statistics.median(r["wall_s"] for r in samples if r["timed"]),
            "chunk_purges_skipped":pipeline_state()["chunk_purges_skipped"]-skipped_before,
        }
    profile = None
    if args.profile:
        # Extra untimed pass inspects actual RMVPE Conv2d/BiGRU and HuBERT operators.
        case = "short16" if "short16" in records else next(iter(records))
        clip_key, split, _ = CASES[case]
        pipe = Pipeline(40000, types.SimpleNamespace(device="cuda:0",x_pad=split[0],
                        x_query=split[1],x_center=split[2],x_max=split[3]))
        audio,_ = sf.read(manifest["clips"][str(clip_key)]["path"],dtype="float32")
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
              torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as p:
            with torch.no_grad():
                pipe.pipeline(hubert,synth,0,audio,0,"rmvpe","",0.0,True,1.0,"v2",0.33,False,1.0,False,155.0)
        rows=[]
        for event in p.key_averages(group_by_input_shape=True):
            rows.append({"op":event.key,"count":event.count,"shapes":event.input_shapes,
                         "cpu_total_us":event.cpu_time_total,"cpu_self_us":event.self_cpu_time_total,
                         "device_total_us":getattr(event,"device_time_total",0.0),
                         "device_self_us":getattr(event,"self_device_time_total",0.0)})
        rows.sort(key=lambda r:r["device_self_us"],reverse=True)
        profile={"case":case,"untimed":True,"operators":rows[:100]}
        (out/"operator_profile.json").write_text(json.dumps(profile,indent=2)+"\n")
    report={"mode":args.worker,"model_setup_wall_s":setup_s,"precision":
            {"weights":"FP32", "RMVPE":"FP32", "HuBERT":"FP32",
             "Synthesizer":"scoped AMP FP16" if args.worker.endswith("_amp") else "FP32"},
            "weight_norm_materialized_modules":wn_removed,
            "load_missing":list(missing),"load_unexpected":list(unexpected),
            "checkpoint":str(ckpt_path),"checkpoint_sha256":sha(ckpt_path),
            "embedder":str(embedder_dir),"cases":records,"pipeline_hook":pipeline_state(),
            "hook_hits":dict(H._HITS) if use_hip else {},"tuning":tuning,
            "v10_resblock":resblock_statistics(),
            "v10_profile":C.v10_profile() if C is not None else None,
            "v10_cache_stats":C.v10_cache_stats() if C is not None else None,
            "artifacts":frozen,"artifacts_after":frozen_artifacts(),
            "source_before":audit_before,"source_after":source_audit(),
            "timing_scope":"Input WAV read, actual pipeline including fresh RMVPE load/F0, HuBERT, Synthesizer, chunk stitching, exit purge, WAV write; excludes preloaded Synth/HuBERT setup and seed reset",
            "profile_path":str(out/"operator_profile.json") if profile else None}
    if args.worker.startswith("v10_"):
        assert report["v10_resblock"]["calls"] > 0, "v10 pipeline never executed fused ResBlock"
    assert report["artifacts"]==report["artifacts_after"],"frozen artifacts changed"
    (out/"result.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"result":str(out/"result.json"),"cases":{k:v["median_wall_s"] for k,v in records.items()}}),flush=True)
    return 0

def coordinator(args):
    directory = inside_repo(Path(args.output))
    directory.mkdir(parents=True,exist_ok=True)
    frozen=frozen_artifacts()
    records={}
    order=[]
    modes=[]
    if not args.skip_controls:
        modes += [("native_fp32","native_fp32"),("native_amp","native_amp")]
    if args.suite in ("all","primary"):
        modes += [(f"primary_{a}",m) for a,m in (
            ("a1","v9_fp32"),("b1","v10_amp"),("b2","v10_amp"),("a2","v9_fp32"))]
    if args.suite in ("all","matched"):
        modes += [(f"matched_{a}",m) for a,m in (
            ("a1","v9_amp"),("b1","v10_amp"),("b2","v10_amp"),("a2","v9_amp"))]
    for label,mode in modes:
        assert frozen_artifacts()==frozen,"frozen artifacts changed before "+label
        env={k:v for k,v in os.environ.items() if not k.startswith(("APPLIO_HIP_","PYTORCH_TUNABLEOP_"))}
        preset="v10" if mode.startswith("v10") else "v9" if mode.startswith("v9") else "v1"
        env.update(preset_environment(preset))
        env.update({"APPLIO_DIR":str(APP),"APPLIO_DIRECT_HIP":"0","APPLIO_HIP_V10_PIPELINE_AMP":"1"})
        isolated_environment(env,REPO_DIR/"runtime/pipeline")
        cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--worker",mode,
             "--output",str(directory/label),"--cases",args.cases,
             "--warmups",str(args.warmups),"--repeats",str(args.repeats)]
        if args.profile and label in ("primary_a1","primary_b1"):
            cmd.append("--profile")
        before=gpu_idle_gate(label+":before",100)
        start=time.perf_counter()
        with (directory/f"{label}.log").open("w") as log:
            rc=subprocess.call(cmd,cwd=REPO_DIR,env=env,stdout=log,stderr=subprocess.STDOUT)
        after=gpu_idle_gate(label+":after",50,10.0)
        if rc:
            raise RuntimeError(f"{label} failed rc={rc}; see {directory/label}")
        record=json.loads((directory/label/"result.json").read_text())
        assert record["artifacts"]==frozen and frozen_artifacts()==frozen
        record["gpu_exclusivity"]={"before":before,"after":after}
        record["process_wall_s"]=time.perf_counter()-start
        records[label]=record
        order.append(label)
        print(json.dumps({"completed":label,"process_wall_s":record["process_wall_s"]}),flush=True)
    import soundfile as sf
    comparisons={}
    suites=[s for s in ("primary","matched") if f"{s}_a1" in records]
    for suite in suites:
        suite_rows={}
        for case in args.cases.split(","):
            a=[r["wall_s"] for arm in ("a1","a2") for r in records[f"{suite}_{arm}"]["cases"][case]["rows"] if r["timed"]]
            b=[r["wall_s"] for arm in ("b1","b2") for r in records[f"{suite}_{arm}"]["cases"][case]["rows"] if r["timed"]]
            am,bm=statistics.median(a),statistics.median(b)
            wa,_=sf.read(records[f"{suite}_a1"]["cases"][case]["wave_path"],dtype="float32")
            wb,_=sf.read(records[f"{suite}_b1"]["cases"][case]["wave_path"],dtype="float32")
            parity={"v10_vs_v9":metrics(wb,wa)}
            wa2,_=sf.read(records[f"{suite}_a2"]["cases"][case]["wave_path"],dtype="float32")
            wb2,_=sf.read(records[f"{suite}_b2"]["cases"][case]["wave_path"],dtype="float32")
            parity["v9_cross_process_repeat"]=metrics(wa2,wa)
            parity["v10_cross_process_repeat"]=metrics(wb2,wb)
            parity["v10_vs_v9_second_pair"]=metrics(wb2,wa2)
            repeats={}
            for arm,first_wave in (("a1",wa),("a2",wa2),("b1",wb),("b2",wb2)):
                case_record=records[f"{suite}_{arm}"]["cases"][case]
                last_wave,_=sf.read(case_record["latest_wave_path"],dtype="float32")
                count=sum(r["timed"] for r in case_record["rows"])
                repeats[arm]={"timed_iterations":count,
                              "distinct_timed_iterations":count>1,
                              "first_vs_last_unmodified":metrics(last_wave,first_wave)}
            for control in ("native_fp32","native_amp"):
                if control in records:
                    ref,_=sf.read(records[control]["cases"][case]["wave_path"],dtype="float32")
                    parity["v10_vs_"+control]=metrics(wb,ref)
                    parity["v9_vs_"+control]=metrics(wa,ref)
            suite_rows[case]={"a_mode":records[f"{suite}_a1"]["mode"],"b_mode":"v10_amp",
                "a_samples_s":a,"b_samples_s":b,"a_median_s":am,"b_median_s":bm,
                "speedup":am/bm,"time_reduction_pct":100*(1-bm/am),
                "waveform_metrics":parity, "within_process_repeat_metrics":repeats,
                "chunk_lengths_16k":records[f"{suite}_b1"]["cases"][case]["rows"][0]["chunk_input_samples_16k"]}
        comparisons[suite]=suite_rows
    report={"status":"measured; audio gate must be evaluated from unrounded metrics",
            "worker_order":order,"comparisons":comparisons,"workers":records,
            "artifacts_before":frozen,"artifacts_after":frozen_artifacts(),
            "source_final":source_audit(),
            "precision_note":"Primary includes scoped AMP transition from source FP32. Matched AMP isolates v10 kernels/chunk reuse. No sampling or chunk algorithm changed; short config explicitly stress-only."}
    (directory/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"summary":str(directory/"summary.json"),"comparisons":comparisons}),flush=True)
    return 0

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--worker",choices=["native_fp32","native_amp","v9_fp32","v9_amp","v10_amp"])
    ap.add_argument("--suite",choices=["all","primary","matched"],default="all")
    ap.add_argument("--cases",default="stock16,stock60,short16,short60")
    ap.add_argument("--warmups",type=int,default=1)
    ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--output",default=str(REPO_DIR/"results/v10/pipeline_abba"))
    ap.add_argument("--skip-controls",action="store_true")
    ap.add_argument("--profile",action="store_true")
    args=ap.parse_args()
    assert args.repeats>0 and args.warmups>=0
    assert all(c in CASES for c in args.cases.split(","))
    return worker(args) if args.worker else coordinator(args)
if __name__=="__main__":
    raise SystemExit(main())
