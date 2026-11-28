"""CPU-only contract test for scoped chunk purge removal."""
from pathlib import Path
import contextlib, json, os, sys, threading, types
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
os.environ["APPLIO_HIP_V10"]="1"
os.environ.pop("APPLIO_HIP_V10_PIPELINE",None)
import v10_pipeline_hook as hook
calls=[]
cuda=types.SimpleNamespace(is_available=lambda: True,empty_cache=lambda: calls.append(threading.get_ident()))
torch=types.SimpleNamespace(cuda=cuda,no_grad=contextlib.nullcontext)
class Pipeline:
    def voice_conversion(self, value):
        with torch.no_grad():
            result=value*3
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return result
    def pipeline(self,value):
        result=self.voice_conversion(value)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return result
original_global=torch.cuda.empty_cache
original_code=Pipeline.voice_conversion.__code__
assert hook.install(Pipeline)["installed"]
assert Pipeline.voice_conversion.__code__ is original_code
assert Pipeline().pipeline(7)==21
assert len(calls)==1, calls
assert torch.cuda.empty_cache is original_global
worker=threading.Thread(target=torch.cuda.empty_cache)
worker.start();worker.join()
assert len(calls)==2
assert hook.state()["chunk_purges_skipped"]==1
replacement=Pipeline.voice_conversion
hook.install(Pipeline)
assert Pipeline.voice_conversion is replacement
amp={"active":False,"seen":[]}
@contextlib.contextmanager
def autocast(device,dtype):
    assert device=="cuda" and dtype=="float16"
    amp["active"]=True
    try: yield
    finally: amp["active"]=False
torch.autocast=autocast
torch.float16="float16"
class Model:
    def parameters(self):
        yield types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"))
    def infer(self,value):
        amp["seen"].append(amp["active"])
        return value+5
class ActualSignature:
    def voice_conversion(self, model, net_g, value):
        with torch.no_grad():
            result=net_g.infer(value)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return result
assert hook.install(ActualSignature)["installed"]
assert ActualSignature().voice_conversion(None,Model(),4)==9
assert amp["seen"]==[True] and not amp["active"]
os.environ["APPLIO_HIP_V10_PIPELINE_AMP"]="0"
assert ActualSignature().voice_conversion(None,Model(),7)==12
assert amp["seen"]==[True,False] and not amp["active"]
assert torch.cuda.empty_cache is original_global
os.environ.pop("APPLIO_HIP_V10_PIPELINE_AMP")
report={"pass":True,"unchanged_method_bytecode":True,"pipeline_exit_retained":True,"other_thread_retained":True,"global_torch_unchanged":True,"idempotent":True,"synth_amp_scoped":True,"synth_amp_opt_out":True,"state":hook.state(),"hip_context_created":False}
out=ROOT/"results/v10/pipeline_hook_contract.json"
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
