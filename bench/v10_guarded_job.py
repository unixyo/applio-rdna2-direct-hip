"""Run one GPU child with workspace-only caches and a serialized GPU lease."""
from pathlib import Path
import argparse,fcntl,json,os,resource,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser()
ap.add_argument("--label",required=True)
ap.add_argument("--cpu",action="store_true")
ap.add_argument("command",nargs=argparse.REMAINDER)
args=ap.parse_args()
cmd=args.command[1:] if args.command[:1]==["--"] else args.command
if not cmd:raise SystemExit("missing command")
assert "/" not in args.label and args.label not in (".","..")
out=ROOT/"results/v10/jobs"/args.label
out.mkdir(parents=True,exist_ok=True)
(out/"app").mkdir(parents=True,exist_ok=True)
cache=ROOT/"cache"
for p in (ROOT/"tmp",cache/"triton",cache/"torch",cache/"miopen",cache/"xdg",cache/"hip",cache/"config",cache/"huggingface",cache/"numba"):
    p.mkdir(parents=True,exist_ok=True)
env=os.environ.copy()
env.update({"APPLIO_DIR":str(ROOT/"runtime/applio"),
"APPLIO_HIP_AB_OUTPUT":str(out/"app"),
"APPLIO_SOURCE_DIR":"~/DevSpace/applio-lab",
"APPLIO_SOURCE_AUDIT_DIR":"~/DevSpace/applio-lab",
"PYTHON_BIN":"~/DevSpace/applio-lab/.venv-rocm10/bin/python",
"APPLIO_VENV":"~/DevSpace/applio-lab/.venv-rocm10",
"PYTHONDONTWRITEBYTECODE":"1","PYTHONUNBUFFERED":"1",
"MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1":"0",
"MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53":"0","MIOPEN_FIND_MODE":"FAST",
"HSA_DISABLE_COREDUMP_ON_EXCEPTION":"1",
"TMPDIR":str(ROOT/"tmp"),"TRITON_CACHE_DIR":str(cache/"triton"),
"TORCH_HOME":str(cache/"torch"),"XDG_CACHE_HOME":str(cache/"xdg"),
"MIOPEN_USER_DB_PATH":str(cache/"miopen"),
"HIP_CACHE_DIR":str(cache/"hip"),
"XDG_CONFIG_HOME":str(cache/"config"),"HF_HOME":str(cache/"huggingface"),
"NUMBA_CACHE_DIR":str(cache/"numba"),"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"})
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
vram=Path("/sys/class/drm/card1/device/mem_info_vram_used")
lease=(ROOT/"tmp/gpu_execution.lock").open("a+")
fcntl.flock(lease.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
before=int(vram.read_text())
if not args.cpu and before>=100*1024**2:
    raise SystemExit(f"GPU exclusivity failed: {before} bytes; no process started")
record={"command":cmd,"cwd":str(ROOT),"gpu":not args.cpu,"vram_before":before,"started_unix":time.time()}
(out/"status.json").write_text(json.dumps(record,indent=2)+"\n")
t=time.monotonic()
with (out/"stdout.log").open("w") as log:
    process=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    record["pid"]=process.pid
    (out/"status.json").write_text(json.dumps(record,indent=2)+"\n")
    rc=process.wait()
record.update(exit_code=rc,wall_s=time.monotonic()-t)
after=int(vram.read_text())
for _ in range(40):
    if args.cpu or after<50*1024**2:break
    time.sleep(.25)
    after=int(vram.read_text())
record["vram_after"]=after
record["vram_post_pass"]=args.cpu or after<50*1024**2
(out/"status.json").write_text(json.dumps(record,indent=2)+"\n")
print(json.dumps(record),flush=True)
raise SystemExit(rc if rc else 0 if record["vram_post_pass"] else 97)
