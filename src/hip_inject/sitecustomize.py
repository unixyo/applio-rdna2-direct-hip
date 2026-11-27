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
