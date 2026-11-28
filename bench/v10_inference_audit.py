#!/usr/bin/env python3
"""Actual Synthesizer.infer v9/v10 ABBA across 32/40/48k and ragged durations.

The coordinator stays CPU-only. Every arm is a fresh process, with only one
model resident at a time. Seeds are reset for waveform comparisons, never in
the timed step function. No feature extraction is included here (see pipeline
ABBA for real full-song end-to-end wall time).
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback
import wave

from v10_harness_common import (
    REPO_DIR,SRC_DIR,frozen_artifacts,gpu_idle_gate,inside_repo,
    isolated_environment,preset_environment,
)

APP=Path(os.environ.get("APPLIO_DIR",str(REPO_DIR/"runtime/applio")))


def _metrics(a,b):
    import torch
    af,bf=a.detach().float().reshape(1,-1),b.detach().float().reshape(1,-1)
    noise=af-bf
    def nr(x,y):
        return float(((x.double()-y.double()).square().mean().sqrt()/
                      y.double().square().mean().sqrt().clamp_min(1e-12)).item())
    snr=float((10*torch.log10(bf.double().square().mean().clamp_min(1e-30)/
                             noise.double().square().mean().clamp_min(1e-30))).item())
    stfts=[]
    for n in (512,1024,2048):
        win=torch.hann_window(n)
        sa=torch.stft(af,n,hop_length=n//4,window=win,return_complex=True).abs()
        sb=torch.stft(bf,n,hop_length=n//4,window=win,return_complex=True).abs()
        stfts.append(nr(sa,sb))
    return {"waveform_snr_db_raw":snr,"waveform_nrmse_raw":nr(af,bf),
            "waveform_max_abs_raw":float(noise.abs().max()),
            "multi_stft_mag_nrmse_raw":stfts,
            "multi_stft_mag_nrmse_mean_raw":statistics.mean(stfts),
            "finite":bool(torch.isfinite(af).all() and torch.isfinite(bf).all())}


def _wav(path,x,sr):
    import torch
    data=(x.float().flatten().clamp(-1,1)*32767).round().to(torch.int16).numpy().tobytes()
    with wave.open(str(path),"wb") as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(sr);w.writeframes(data)
    return {"path":str(path.relative_to(REPO_DIR)),"samples":x.numel(),"sr":sr,
            "sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def _build(sr,torch,DEV):
    from rvc.lib.algorithm.synthesizers import Synthesizer
    cfg_path=(APP/"logs/voice_model_A/config.json" if sr==40000
              else APP/"rvc/configs"/(str(sr)+".json"))
    ckpt_path=(APP/"rvc/models/pretraineds/custom/G_KLM_HFG_40k.pth" if sr==40000
               else APP/"rvc/models/pretraineds/hifi-gan"/("f0G"+str(sr//1000)+"k.pth"))
    cfg=json.loads(cfg_path.read_text())
    mcfg=dict(cfg["model"])
    mcfg.setdefault("text_enc_hidden_dim",768)
    mcfg.setdefault("use_f0",True)
    mcfg["sr"]=sr
    mcfg["vocoder"]="HiFi-GAN"
    mcfg["checkpointing"]=False
    torch.manual_seed(20261128);torch.cuda.manual_seed_all(20261128)
    model=Synthesizer(cfg["data"]["filter_length"]//2+1,
                      cfg["train"]["segment_size"]//cfg["data"]["hop_length"],**mcfg)
    payload=torch.load(ckpt_path,map_location="cpu",weights_only=True)
    state=payload.get("model",payload.get("weight",payload))
    load=model.load_state_dict(state,strict=False)
    # The complete pretrained model must match the config; an incomplete/random
    # model cannot stand in for a genuine sample-rate validation.
    assert not load.missing_keys and not load.unexpected_keys, str(load)
    model.eval().requires_grad_(False)
    model.remove_weight_norm()
    del payload,state
    return model,mcfg,{"config":str(cfg_path.relative_to(APP)),
                      "checkpoint":str(ckpt_path.relative_to(APP)),
                      "checkpoint_sha256":hashlib.sha256(ckpt_path.read_bytes()).hexdigest()}


def _inputs(frames,duration,mcfg,torch,DEV):
    t=torch.linspace(0.0,duration,frames,device=DEV)
    phone=torch.sin(t.view(1,frames,1)*torch.linspace(1,17,768,device=DEV).view(1,1,768))*0.5
    lengths=torch.tensor([frames],device=DEV,dtype=torch.long)
    f0=(220*(2**(0.15*torch.sin(2*math.pi*1.2*t)+0.03*torch.sin(2*math.pi*5.5*t)))).view(1,frames)
    pitch=torch.clamp((12*torch.log2(f0/10)).round().long(),1,255)
    sid=torch.tensor([0],device=DEV,dtype=torch.long)
    torch.manual_seed(314159);torch.cuda.manual_seed_all(314159)
    eps=torch.randn((1,mcfg["inter_channels"],frames),device=DEV)
    return phone,lengths,pitch,f0,sid,eps


def _worker(args):
    sys.path[:0]=[str(SRC_DIR),str(APP)]
    from applio_gemm_tuning import prepare_environment,install_gemm_tuning,tuning_state,assert_readonly_state
    prepare_environment()
    import torch
    import applio_hip_cpp as C
    import applio_hip_hook as H
    from v10_resblock_hook import statistics as block_statistics
    frozen=frozen_artifacts()
    tuning=install_gemm_tuning()
    use_hip=args.mode in ("v9","v10")
    half=args.precision=="fp16"
    amp=args.precision=="amp"
    if use_hip:
        H.install_direct_hip_conv();H.install_linear1_fix()
    DEV=torch.device("cuda:0")
    output=inside_repo(REPO_DIR/args.output)
    payload={"meta":{"mode":args.mode,"precision":args.precision,"artifacts":frozen,
                      "protocol":{"warmup":5,"blocks":args.blocks,"iterations_per_block":args.iterations,
                                  "seed_reset_inside_timed_region":False}},"cases":{}}
    try:
        for sr in args.sample_rates:
            model,mcfg,source=_build(sr,torch,DEV)
            model=model.to(DEV).half() if half else model.to(DEV).float()
            for duration in args.durations:
                frames=round(duration*100)
                phone,lengths,pitch,f0,sid,eps=_inputs(frames,duration,mcfg,torch,DEV)
                p_in=phone.half() if half else phone.float()
                block_before=block_statistics()
                key=str(sr)+"_"+str(frames)
                def reseed():
                    torch.manual_seed(424242);torch.cuda.manual_seed_all(424242)
                def matched():
                    reseed()
                    with torch.inference_mode():
                        g=model.emb_g(sid).unsqueeze(-1)
                        mp,logs,mask=model.enc_p(p_in,pitch,lengths)
                        zp=(mp+torch.exp(logs)*eps.to(mp.dtype)*0.66666)*mask
                        z=model.flow(zp,mask,g=g,reverse=True)
                        return model.dec(z*mask,f0.float(),g=g).squeeze()
                def step():
                    if amp:
                        with torch.amp.autocast("cuda",dtype=torch.float16):
                            return model.infer(p_in,lengths,pitch,f0.float(),sid)[0].squeeze()
                    return model.infer(p_in,lengths,pitch,f0.float(),sid)[0].squeeze()
                with torch.inference_mode():
                    # AMP matched run uses its actual autocast context too.
                    if amp:
                        with torch.amp.autocast("cuda",dtype=torch.float16):
                            wmatched=matched().detach().float().cpu()
                    else:
                        wmatched=matched().detach().float().cpu()
                    reseed();wunmod=step().detach().float().cpu()
                    reseed();repeat=step().detach().float().cpu()
                    repeat_nr=_metrics(repeat,wunmod)["waveform_nrmse_raw"]
                    assert repeat_nr<=0.002
                    assert wunmod.numel()==round(sr*duration),(key,wunmod.numel())
                    assert torch.isfinite(wmatched).all() and torch.isfinite(wunmod).all()
                    C.release_scratch()
                    torch.cuda.synchronize();torch.cuda.empty_cache()
                    for _ in range(5):step()
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                    samples=[];wall=[]
                    for _ in range(args.blocks):
                        e0,e1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        t0=time.perf_counter();e0.record()
                        for _ in range(args.iterations):step()
                        e1.record();e1.synchronize()
                        wall.append((time.perf_counter()-t0)*1000/args.iterations)
                        samples.append(e0.elapsed_time(e1)/args.iterations)
                    peak=torch.cuda.max_memory_allocated()/2**20
                payload["cases"][key]={"meta":{"sample_rate":sr,"duration_s":duration,"frames":frames,
                    "samples_ms_raw":samples,"wall_samples_ms_raw":wall,"median_ms_raw":statistics.median(samples),
                    "peak_vram_mib":peak,"repeat_nrmse_raw":repeat_nr,"sources":source,
                    "hip_hits":dict(H._HITS),
                    "v10_profile":C.v10_profile(),
                    "v10_cache_after_timing":C.v10_cache_stats(),
                    "resblock_statistics_before":block_before,
                    "resblock_statistics_after":block_statistics()},"wav_matched":wmatched,"wav_unmod":wunmod}
                if args.mode=="v10":
                    assert block_statistics()["calls"]>block_before["calls"], ("v10 ResBlock never ran",key)
                print("infer",key,payload["cases"][key]["meta"],flush=True)
                del phone,lengths,pitch,f0,sid,eps,p_in,wmatched,wunmod,repeat
                C.release_scratch();gc.collect();torch.cuda.empty_cache()
            del model
            C.release_scratch();gc.collect();torch.cuda.empty_cache()
        payload["meta"]["v10_profile"]=C.v10_profile()
        payload["meta"]["v10_cache_final_before_release"]=next(reversed(payload["cases"].values()))["meta"]["v10_cache_after_timing"]
        payload["meta"]["v10_environment"]={k:v for k,v in os.environ.items() if k.startswith("APPLIO_HIP_V10")}
        payload["meta"]["tuning"]=tuning_state()
        assert_readonly_state(payload["meta"]["tuning"])
        payload["meta"]["artifacts_unchanged"]=frozen_artifacts()==frozen
        assert payload["meta"]["artifacts_unchanged"]
        torch.save(payload,output)
    except Exception:
        output.with_suffix(".failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        C.release_scratch()


def _run(args,mode,precision,label,frozen):
    import torch
    assert not torch.cuda.is_initialized()
    out=inside_repo(REPO_DIR/args.output).parent
    env=dict(os.environ)
    env.update(preset_environment(mode if mode in ("v9","v10") else "v1",env))
    env["APPLIO_DIRECT_HIP"]="0"
    env["APPLIO_DIR"]=str(inside_repo(APP))
    env["PYTHONPATH"]=str(SRC_DIR)+os.pathsep+str(APP)
    isolated_environment(env,REPO_DIR/"runtime/v10_inference")
    target=out/(label+".pt");log=out/(label+".log")
    before=gpu_idle_gate(label+":before",100)
    cmd=[sys.executable,"-B",str(Path(__file__)),"--worker","--mode",mode,
         "--precision",precision,"--output",str(target),"--blocks",str(args.blocks),
         "--iterations",str(args.iterations),"--sample-rates"]+list(map(str,args.sample_rates))
    cmd+=["--durations"]+list(map(str,args.durations))
    with log.open("w") as f:
        rc=subprocess.call(cmd,cwd=REPO_DIR,env=env,stdout=f,stderr=subprocess.STDOUT)
    after=gpu_idle_gate(label+":after",50,wait_seconds=10)
    assert rc==0,(label,rc,str(log))
    payload=torch.load(target,map_location="cpu",weights_only=False)
    assert payload["meta"]["artifacts"]==frozen and frozen_artifacts()==frozen
    payload["meta"]["gpu_exclusivity"]={"before":before,"after":after}
    return payload


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",action="store_true")
    p.add_argument("--mode",choices=("native","v9","v10"),default="native")
    p.add_argument("--precision",choices=("fp32","fp16","amp"),default="fp16")
    p.add_argument("--output",default="results/v10/inference/summary.json")
    p.add_argument("--sample-rates",nargs="+",type=int,choices=(32000,40000,48000),
                   default=[32000,40000,48000])
    p.add_argument("--durations",nargs="+",type=float,default=[1.37,4.0,9.63])
    p.add_argument("--blocks",type=int,default=5)
    p.add_argument("--iterations",type=int,default=15)
    args=p.parse_args()
    if args.worker:
        _worker(args);return
    output=inside_repo(REPO_DIR/args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    frozen=frozen_artifacts()
    records={}
    report={"schema":"applio_v10_synthesizer_abba","artifacts":frozen,"cases":{},"pass":False}
    try:
        order=[("native","fp32","fp32_ref"),("native","fp16","native_fp16"),
               ("v9",args.precision,"a1"),("v10",args.precision,"b1"),
               ("v10",args.precision,"b2"),("v9",args.precision,"a2")]
        report["order"]=[{"preset":m,"precision":pr,"arm":l} for m,pr,l in order]
        for mode,precision,label in order:
            records[label]=_run(args,mode,precision,label,frozen)
            report.setdefault("workers",{})[label]=records[label]["meta"]
            output.write_text(json.dumps(report,indent=2)+"\n")
        for key,reference in records["fp32_ref"]["cases"].items():
            ref=reference["wav_matched"]
            native=records["native_fp16"]["cases"][key]
            v9=records["a1"]["cases"][key]
            v10=records["b1"]["cases"][key]
            metrics={"native_fp16_vs_fp32":_metrics(native["wav_matched"],ref),
                     "v9_vs_fp32":_metrics(v9["wav_matched"],ref),
                     "v10_vs_fp32":_metrics(v10["wav_matched"],ref),
                     "v10_vs_native_fp16":_metrics(v10["wav_matched"],native["wav_matched"]),
                     "v10_vs_v9":_metrics(v10["wav_matched"],v9["wav_matched"]),
                     "unmodified_v10_vs_native_fp16":_metrics(v10["wav_unmod"],native["wav_unmod"]),
                     "cross_process_v10":_metrics(v10["wav_unmod"],records["b2"]["cases"][key]["wav_unmod"])}
            # Preserve the signed-off audio quality gates; no raw-bit gate is
            # imposed on a different convolution/reduction implementation.
            gates={"finite":all(m["finite"] for m in metrics.values()),
                   "fp32_snr_40db":metrics["v10_vs_fp32"]["waveform_snr_db_raw"]>=40,
                   "native_quality_minus_0_5db":metrics["v10_vs_fp32"]["waveform_snr_db_raw"]>=
                       metrics["native_fp16_vs_fp32"]["waveform_snr_db_raw"]-0.5,
                   "native_pair_snr_55db":metrics["v10_vs_native_fp16"]["waveform_snr_db_raw"]>=55,
                   "unmodified_native_snr_55db":metrics["unmodified_v10_vs_native_fp16"]["waveform_snr_db_raw"]>=55,
                   "cross_process_nrmse":metrics["cross_process_v10"]["waveform_nrmse_raw"]<=0.002}
            a=[n for arm in ("a1","a2") for n in records[arm]["cases"][key]["meta"]["samples_ms_raw"]]
            b=[n for arm in ("b1","b2") for n in records[arm]["cases"][key]["meta"]["samples_ms_raw"]]
            am,bm=statistics.median(a),statistics.median(b)
            sr=reference["meta"]["sample_rate"]
            exports={}
            for label,record in (("fp32",reference),("native",native),("v9",v9),("v10",v10)):
                exports[label]=_wav(output.parent/(key+"_"+label+".wav"),record["wav_matched"],sr)
            report["cases"][key]={"parity":metrics,"gates":gates,"wav_exports":exports,
                 "inference_abba":{"v9_samples_ms_raw":a,"v10_samples_ms_raw":b,
                    "v9_median_ms_raw":am,"v10_median_ms_raw":bm,"speedup_raw":am/bm,
                    "time_reduction_pct_raw":100*(1-bm/am),"v10_18ms_pass":bm<18,
                    "scope":"unmodified Synthesizer.infer, resident model, no feature extraction",
                    "runs":{arm:records[arm]["cases"][key]["meta"] for arm in ("a1","b1","b2","a2")}}}
            output.write_text(json.dumps(report,indent=2)+"\n")
        failures={k:r["gates"] for k,r in report["cases"].items() if not all(r["gates"].values())}
        assert not failures,failures
        report["pass"]=True
    finally:
        report["artifacts_unchanged"]=frozen_artifacts()==frozen
        output.write_text(json.dumps(report,indent=2)+"\n")
    assert report["artifacts_unchanged"]
    print(json.dumps({"pass":True,"cases":len(report["cases"]),"output":str(output)}),flush=True)


if __name__=="__main__":
    main()
