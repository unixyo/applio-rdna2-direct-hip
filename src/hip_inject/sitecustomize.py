"""Process-local import hook for Direct HIP Applio A/B; zero edits to applio-lab."""
import importlib.abc
import importlib.machinery
import os
import sys


class _HipLabLoader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        m = getattr(self.original, "create_module", None)
        return m(spec) if m else None

    def exec_module(self, module):
        self.original.exec_module(module)
        import applio_hip_hook
        applio_hip_hook.install(module)


class _HipLabFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "rvc.train.lab_hooks":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = _HipLabLoader(spec.loader)
        return spec


if os.environ.get("APPLIO_HIP_AB_OUTPUT"):
    sys.meta_path.insert(0, _HipLabFinder())


# Real inference never imports the training installer. Install only at the
# pipeline import boundary and only for the explicit v10 preset.
class _HipInferenceLoader(importlib.abc.Loader):
    def __init__(self,original):
        self.original=original
    def create_module(self,spec):
        fn=getattr(self.original,"create_module",None)
        return fn(spec) if fn else None
    def exec_module(self,module):
        self.original.exec_module(module)
        import applio_hip_hook as hip
        hip._install_gemm_tuning(os.environ.get("APPLIO_HIP_AB_OUTPUT"))
        hip.install_direct_hip_conv()
        hip.install_linear1_fix()
        from v10_pipeline_hook import install
        install(module.Pipeline)

class _HipInferenceFinder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname!="rvc.infer.pipeline":
            return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path,target)
        if spec and spec.loader:
            spec.loader=_HipInferenceLoader(spec.loader)
        return spec

if os.environ.get("APPLIO_HIP_V10","0")=="1" and os.environ.get("APPLIO_DIRECT_HIP","1")=="1":
    sys.meta_path.insert(0,_HipInferenceFinder())
