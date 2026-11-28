"""CPU-only audit of v10 Python weight-cache lifecycle and mutation handling."""
from pathlib import Path
import json, os, sys, traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import torch
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils import parametrize
import v10_resblock_hook as H
torch.set_num_threads(2)
rows=[]
def run(name,fn):
    try:
        detail=fn() or {}
        rows.append({"case":name,"pass":True,**detail})
    except Exception as exc:
        rows.append({"case":name,"pass":False,"error":repr(exc),"traceback":traceback.format_exc()})
def model():
    torch.manual_seed(77)
    return weight_norm(torch.nn.Conv1d(8,8,3,padding=1)).eval()
def same(w,m):
    ref=m.weight.detach()
    assert w.shape==ref.shape and w.dtype==ref.dtype and torch.equal(w,ref),float((w.float()-ref.float()).abs().max())
def hits():
    m=model()
    with torch.no_grad():
        a=H._cached_weight(m);b=H._cached_weight(m)
        assert a is b
        same(a,m)
        assert not torch.is_inference(a)
    return {"stable_object":True}
def mutation():
    m=model()
    with torch.no_grad():
        a=H._cached_weight(m)
        m.parametrizations.weight.original1.add_(0.01)
        b=H._cached_weight(m)
        assert a is not b
        same(b,m)
    return {"version_invalidated":True}
def load_state():
    m=model()
    with torch.no_grad():
        a=H._cached_weight(m)
        state={k:v.clone() for k,v in m.state_dict().items()}
        state["parametrizations.weight.original1"].mul_(0.8).add_(0.1)
        m.load_state_dict(state)
        b=H._cached_weight(m)
        assert a is not b
        same(b,m)
def replacement():
    m=model()
    with torch.no_grad():
        a=H._cached_weight(m)
        p=m.parametrizations.weight.original0
        m.parametrizations.weight.original0=torch.nn.Parameter(p.detach().clone()+0.1)
        b=H._cached_weight(m)
        assert a is not b
        same(b,m)
def dtype():
    m=model()
    with torch.no_grad():
        a=H._cached_weight(m)
        m.double()
        b=H._cached_weight(m)
        assert b.dtype==torch.float64 and b is not a
        same(b,m)
def inference_context():
    m=model()
    with torch.inference_mode():
        a=H._cached_weight(m);b=H._cached_weight(m)
        assert a is b and not torch.is_inference(a)
        assert isinstance(a._version,int)
        same(a,m)
def versionless():
    with torch.inference_mode():
        m=torch.nn.Conv1d(8,8,3,padding=1).eval().requires_grad_(False)
        identity=id(m.weight)
        a=H._cached_weight(m)
        assert id(m.weight)==identity and torch.is_inference(m.weight)
        assert not torch.is_inference(a)
        m.weight.add_(0.03)
        b=H._cached_weight(m)
        assert id(m.weight)==identity and a is not b and not torch.is_inference(b)
        same(b,m)
    return {"parameter_identity_preserved":True,"versionless_uncached":True}
def grad_and_train():
    m=model()
    with torch.no_grad():old=H._cached_weight(m)
    with torch.enable_grad():
        m.train()
        value=H._cached_weight(m)
        assert value.requires_grad and value is not old
        value.square().sum().backward()
        assert all(p.grad is not None for p in m.parametrizations.weight.parameters())
    return {"normal_autograd_retained":True}
def raw_update_after_train():
    m=model()
    with torch.no_grad():old=H._cached_weight(m)
    m.train()
    H._cached_weight(m)
    p=m.parametrizations.weight.original1
    previous_version=p._version
    # Fault injection models a raw HIP optimizer write: TensorImpl version unchanged.
    with torch.no_grad():p.data.add_(0.025)
    assert p._version==previous_version
    m.eval()
    with torch.no_grad():
        actual=H._cached_weight(m)
        same(actual,m)
    return {"training_bypass_invalidates_previous_eval_cache":True}
def ordinary_parameter_view():
    torch.manual_seed(78)
    m=torch.nn.Conv1d(8,8,3,padding=1).eval()
    p=m.weight
    marker=object()
    p.user_metadata=marker
    attributes=dict(vars(p))
    with torch.no_grad():
        cached=H._cached_weight(m)
        repeated=H._cached_weight(m)
        assert cached is repeated and cached is not p
        assert not isinstance(cached,torch.nn.Parameter) and not cached.requires_grad
        assert cached.data_ptr()==p.data_ptr() and cached.storage_offset()==p.storage_offset()
        assert m.weight is p and set(vars(p))==set(attributes)
        assert all(vars(p)[key] is value for key,value in attributes.items())
        assert not hasattr(p,"_applio_v7_half_shadow")
        assert torch.equal(cached._applio_v7_half_shadow[0],p.half())
        previous=p._version
        p.add_(0.02)
        assert cached._version==p._version and p._version>previous
        refreshed=H._cached_weight(m)
        assert refreshed is not cached
        assert torch.equal(refreshed._applio_v7_half_shadow[0],p.half())
        assert m.weight is p and not hasattr(p,"_applio_v7_half_shadow")
    return {"parameter_identity_and_attributes_preserved":True,
            "detached_view_shares_storage_and_version":True,
            "ordinary_mutation_refreshes_half_shadow":True}
def ordinary_raw_update_after_train():
    torch.manual_seed(79)
    m=torch.nn.Conv1d(8,8,3,padding=1).eval()
    p=m.weight
    with torch.no_grad():
        old=H._cached_weight(m)
        old_half=old._applio_v7_half_shadow[0].clone()
    m.train()
    with torch.enable_grad():
        training=H._cached_weight(m)
        assert training is p and not hasattr(training,"_applio_v7_half_shadow")
        training.square().sum().backward()
        assert p.grad is not None and torch.equal(p.grad,2*p.detach())
    previous_version=p._version
    # Model the raw HIP optimizer write without changing TensorImpl's version.
    with torch.no_grad():p.data.add_(0.25)
    assert p._version==previous_version
    assert not hasattr(p,"_applio_v7_half_shadow")
    m.eval()
    with torch.no_grad():
        actual=H._cached_weight(m)
        assert actual is not old and actual is not p
        same(actual,m)
        actual_half=actual._applio_v7_half_shadow[0]
        assert torch.equal(actual_half,p.half()) and not torch.equal(actual_half,old_half)
        assert m.weight is p and not hasattr(p,"_applio_v7_half_shadow")
    return {"training_has_no_eval_shadow":True,"normal_parameter_autograd_retained":True,
            "raw_optimizer_update_refreshes_eval_half_shadow":True}
class Scale(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale",torch.tensor(1.0))
    def forward(self,value):
        return value*self.scale
def parametrization_change():
    m=model()
    with torch.no_grad():
        old=H._cached_weight(m)
        parametrize.register_parametrization(m,"weight",Scale())
        m.parametrizations.weight[-1].scale.fill_(2.0)
        actual=H._cached_weight(m)
        same(actual,m)
    return {"extra_transform_accounted_for":True}
for name,fn in (
    ("eval_stable_hit",hits),("ordinary_inplace_mutation",mutation),
    ("load_state_dict",load_state),("parameter_replacement",replacement),
    ("dtype_change",dtype),("inference_context_normal_parameters",inference_context),
    ("versionless_parameters",versionless),("training_gradient_bypass",grad_and_train),
    ("raw_optimizer_update_after_train",raw_update_after_train),
    ("ordinary_parameter_detached_view",ordinary_parameter_view),
    ("ordinary_parameter_raw_update_after_train",ordinary_raw_update_after_train),
    ("parametrization_structure_and_buffer_change",parametrization_change)):
    run(name,fn)
report={"pass":all(r["pass"] for r in rows),"cases":rows,"statistics":H.statistics(),
        "hip_context_initialized":torch.cuda.is_initialized()}
assert not report["hip_context_initialized"]
out=ROOT/"results/v10/cache_lifecycle_cpu.json"
out.write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
raise SystemExit(0 if report["pass"] else 1)
