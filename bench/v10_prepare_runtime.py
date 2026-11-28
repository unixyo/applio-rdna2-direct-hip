"""Prepare a bounded private runtime; never write to the source Applio tree."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess
ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path("~/DevSpace/applio-lab")
DEST=ROOT/"runtime/applio"
assert ROOT.is_dir()
assert not DEST.exists(), "Refusing to overwrite an existing runtime"
DEST.mkdir(parents=True)
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
tracked=[os.fsdecode(v) for v in subprocess.check_output(["git","-C",str(SOURCE),"ls-files","-z"]).split(b"\0") if v]
before={rel: (hashlib.sha256(os.fsencode(os.readlink(SOURCE/rel))).hexdigest() if (SOURCE/rel).is_symlink() else digest(SOURCE/rel) if (SOURCE/rel).is_file() else None) for rel in tracked}
copied={}
def copy(rel):
    p=SOURCE/rel
    q=DEST/rel
    assert q.resolve().is_relative_to(DEST.resolve())
    if q.exists():return
    if not p.is_file(): return
    q.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(p,q)
    copied[str(rel)]=p.stat().st_size
for rel in tracked:copy(Path(rel))
for dirname in ("rvc","assets","tabs"):
    for base,dirs,files in os.walk(SOURCE/dirname,followlinks=False):
        dirs[:]=[d for d in dirs if d not in {"__pycache__",".git","models","datasets","audios","zluda","cache"}]
        for name in files:
            p=Path(base)/name
            if p.suffix in {".pyc",".pth",".pt",".onnx",".safetensors",".wav",".flac",".mp3"}:continue
            if p.stat().st_size>16*1024*1024:continue
            copy(p.relative_to(SOURCE))
for name in ("config.json","filelist.txt","model_info.json"):
    copy(Path("logs/voice_model_A")/name)
fl=SOURCE/"logs/voice_model_A/filelist.txt"
for line in fl.read_text().splitlines():
    for entry in line.split("|")[:-1]:
        p=Path(entry)
        if p.is_absolute():p=p.relative_to(SOURCE)
        copy(p)
        if p.suffix==".wav":
            for sidecar in (p.with_suffix(".spec.pt"),Path(str(p)+".spec.pt"),p.with_suffix(".spec")):
                copy(sidecar)
for rel in ("rvc/models/pretraineds/custom/G_KLM_HFG_40k.pth","rvc/models/pretraineds/custom/D_KLM_HFG_40k.pth"):
    copy(Path(rel))
# Inference assets are copied, never symlinked to writable source directories.
for rel in (
    "rvc/models/predictors/rmvpe.pt",
    "rvc/models/embedders/contentvec/config.json",
    "rvc/models/embedders/contentvec/pytorch_model.bin",
    "rvc/models/embedders/embedders_custom/KLM-SVM/config.json",
    "rvc/models/embedders/embedders_custom/KLM-SVM/pytorch_model.bin",
    "rvc/models/pretraineds/hifi-gan/f0G32k.pth",
    "rvc/models/pretraineds/hifi-gan/f0G48k.pth",
    "logs/voice_model_A/voice_model_A_100e_3100s.pth",
    "assets/datasets/bench/full_recording_A.wav",
):
    copy(Path(rel))
for d in ("tmp","cache/triton","cache/torch","cache/miopen","cache/xdg","results/v10"):
    (ROOT/d).mkdir(parents=True,exist_ok=True)
after={rel: (hashlib.sha256(os.fsencode(os.readlink(SOURCE/rel))).hexdigest() if (SOURCE/rel).is_symlink() else digest(SOURCE/rel) if (SOURCE/rel).is_file() else None) for rel in tracked}
assert before==after
report={"source":str(SOURCE),"runtime":str(DEST),"tracked_count":len(tracked),"tracked_before":before,"tracked_after":after,"source_unchanged":True,"copied_count":len(copied),"copied_bytes":sum(copied.values()),"copied_files":copied}
(ROOT/"results/v10/runtime_isolation.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps({k:v for k,v in report.items() if k not in ("tracked_before","tracked_after","copied_files")}),flush=True)
