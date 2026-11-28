"""CPU-only preparation of real-vocal excerpts, full recording, and metadata."""
from pathlib import Path
import hashlib, json, math, os, sys
ROOT=Path(__file__).resolve().parents[1]
APP=ROOT/"runtime/applio"
sys.path.insert(0,str(ROOT/"bench"))
from v10_harness_common import isolated_environment
isolated_environment(os.environ,ROOT/"runtime/pipeline")
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
source=APP/"assets/datasets/bench/full_recording_A.wav"
audio,sr=sf.read(source,dtype="float32",always_2d=True)
audio=audio.mean(axis=1)
report={"source":str(source),"source_sample_rate":sr,"source_samples":len(audio),"source_duration_s":len(audio)/sr,"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest()}
assert len(audio)>=60*sr, "Real source is shorter than 60s; do not silently loop/pad"
g=math.gcd(sr,16000)
audio=resample_poly(audio,16000//g,sr//g).astype(np.float32)
output=ROOT/"results/v10/pipeline_inputs"
output.mkdir(parents=True,exist_ok=True)
clips={}
for key,clip,filename in (
    ("16",audio[:16*16000],"full_recording_A_first_16s_16k.wav"),
    ("60",audio[:60*16000],"full_recording_A_first_60s_16k.wav"),
    ("full",audio,"full_recording_A_full_16k.wav"),
):
    path=output/filename
    if path.exists():
        existing,existing_sr=sf.read(path,dtype="float32")
        assert existing_sr==16000 and np.array_equal(existing,clip), f"Existing waveform differs: {path}"
    else:
        sf.write(path,clip,16000,subtype="FLOAT")
    clips[key]={"path":str(path),"samples":len(clip),"duration_s":len(clip)/16000,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"rms":float(np.sqrt(np.mean(clip.astype(np.float64)**2))),"peak":float(np.abs(clip).max())}
checkpoint=APP/"logs/voice_model_A/voice_model_A_100e_3100s.pth"
cpt=torch.load(checkpoint,map_location="cpu",weights_only=True)
report.update(clips=clips,checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),checkpoint_keys=sorted(cpt),config=cpt["config"],version=cpt.get("version"),f0=cpt.get("f0"),vocoder=cpt.get("vocoder"),embedder="KLM-SVM (HuBERT architecture; matches trained model)")
report["hip_context_initialized"]=torch.cuda.is_initialized()
assert not report["hip_context_initialized"]
(ROOT/"results/v10/pipeline_inputs/manifest.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
