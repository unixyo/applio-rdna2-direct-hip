#!/usr/bin/env python3
"""Fresh-process ABBA of coset shared-input reuse, one frozen v10 binary."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import torch
from v10_harness_common import REPO_DIR,inside_repo,frozen_artifacts
from v10_inference_audit import _run


def numerical(a,b):
    assert a.shape==b.shape,(a.shape,b.shape)
    aa,bb=a.double(),b.double()
    err=aa-bb
    nr=float((err.square().mean().sqrt()/bb.square().mean().sqrt().clamp_min(1e-12)).item())
    return {"nrmse_raw":nr,"max_abs_raw":float(err.abs().max()),
            "finite":bool(torch.isfinite(aa).all() and torch.isfinite(bb).all()),
            "samples":a.numel()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",default="results/v10/shared_input/summary.json")
    p.add_argument("--blocks",type=int,default=3)
    p.add_argument("--iterations",type=int,default=10)
    args=p.parse_args()
    args.sample_rates=[40000];args.durations=[4.0]
    assert not torch.cuda.is_initialized(),"ABBA coordinator must be CPU only"
    dst=inside_repo(REPO_DIR/args.output);dst.parent.mkdir(parents=True,exist_ok=True)
    frozen=frozen_artifacts()
    report={"schema":"applio_v10_shared_input_abba","artifacts":frozen,
            "order":[0,1,1,0],"blocks_per_arm":args.blocks,"iterations_per_block":args.iterations,
            "measurement":"resident-model Synthesizer.infer FP16 400 frames at 40k; fresh process each arm",
            "workers":{},"comparisons":{},"pass":False}
    records={}
    old=os.environ.get("APPLIO_HIP_V10_SHARED_INPUT")
    try:
        for label,flag in (("a1_off","0"),("b1_on","1"),("b2_on","1"),("a2_off","0")):
            os.environ["APPLIO_HIP_V10_SHARED_INPUT"]=flag
            data=_run(args,"v10","fp16",label,frozen)
            assert data["meta"]["v10_environment"]["APPLIO_HIP_V10_SHARED_INPUT"]==flag
            records[label]=data
            report["workers"][label]={"flag":flag,"meta":data["meta"],
                                      "case":data["cases"]["40000_400"]["meta"]}
            dst.write_text(json.dumps(report,indent=2)+"\n")
        for left,right in (("b1_on","a1_off"),("b2_on","a2_off"),
                           ("a1_off","a2_off"),("b1_on","b2_on")):
            results={}
            for kind in ("wav_matched","wav_unmod"):
                a=records[left]["cases"]["40000_400"][kind]
                b=records[right]["cases"]["40000_400"][kind]
                results[kind]=numerical(a,b)
            report["comparisons"][left+"_vs_"+right]=results
        a=[n for arm in ("a1_off","a2_off")
           for n in records[arm]["cases"]["40000_400"]["meta"]["samples_ms_raw"]]
        b=[n for arm in ("b1_on","b2_on")
           for n in records[arm]["cases"]["40000_400"]["meta"]["samples_ms_raw"]]
        am,bm=statistics.median(a),statistics.median(b)
        report["timing"]={"off_samples_ms_raw":a,"on_samples_ms_raw":b,
                          "off_median_ms_raw":am,"on_median_ms_raw":bm,
                          "off_mean_ms_raw":statistics.mean(a),"on_mean_ms_raw":statistics.mean(b),
                          "speedup_raw":am/bm,"time_reduction_pct_raw":100*(1-bm/am),
                          "on_18ms_pass":bm<18}
        report["parity_pass"]=all(m["finite"] and math.isfinite(m["nrmse_raw"]) and m["nrmse_raw"]<=0.002
                                  for r in report["comparisons"].values() for m in r.values())
        assert report["parity_pass"],report["comparisons"]
        assert frozen_artifacts()==frozen,"Sources/binaries changed during ABBA"
        assert not torch.cuda.is_initialized()
        report["pass"]=True
    finally:
        if old is None:os.environ.pop("APPLIO_HIP_V10_SHARED_INPUT",None)
        else:os.environ["APPLIO_HIP_V10_SHARED_INPUT"]=old
        report["artifacts_unchanged"]=frozen_artifacts()==frozen
        dst.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"pass":report["pass"],"timing":report["timing"],
                      "comparisons":report["comparisons"],"output":str(dst)},indent=2),flush=True)


if __name__=="__main__":main()
