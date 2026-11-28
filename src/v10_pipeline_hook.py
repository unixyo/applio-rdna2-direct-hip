"""Process-local v10 hook for RVC chunk allocation reuse.

Only Pipeline.voice_conversion receives a private torch.cuda view. The real
torch module and Pipeline.pipeline keep their original empty_cache behavior,
including the release at pipeline exit. Other modules and threads are untouched.
"""
from __future__ import annotations
import ast
import functools
import importlib.abc
import importlib.machinery
import inspect
import os
import sys
import textwrap
import types

_STATE = {"installed": False, "chunk_purges_skipped": 0, "synth_amp_calls": 0, "reason": "not installed"}
_FINDER = None

class _CudaView:
    def __init__(self, original):
        self._original = original

    def __getattr__(self, name):
        return getattr(self._original, name)

    def empty_cache(self):
        _STATE["chunk_purges_skipped"] += 1

class _TorchView:
    def __init__(self, original):
        self._original = original
        self.cuda = _CudaView(original.cuda)

    def __getattr__(self, name):
        return getattr(self._original, name)

class AutocastSynthesizer:
    """A call-local adapter: FP32 model ownership and feature/pitch precision stay intact."""
    def __init__(self, model, torch_module=None):
        self.model = model
        if torch_module is None:
            import torch as torch_module
        self.torch = torch_module

    def infer(self, *args, **kwargs):
        first = next(self.model.parameters(), None)
        if first is None or first.device.type != "cuda":
            return self.model.infer(*args, **kwargs)
        _STATE["synth_amp_calls"] += 1
        with self.torch.autocast("cuda", dtype=self.torch.float16):
            return self.model.infer(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.model, name)

def _target_call(node):
    f = node.func if isinstance(node, ast.Call) else None
    return (isinstance(f, ast.Attribute) and f.attr == "empty_cache" and
            isinstance(f.value, ast.Attribute) and f.value.attr == "cuda" and
            isinstance(f.value.value, ast.Name) and f.value.value.id == "torch")

def install(pipeline_class=None):
    """Install against a verified class; unrecognized source falls back unchanged."""
    if os.environ.get("APPLIO_HIP_V10", "0") != "1" or os.environ.get("APPLIO_HIP_V10_PIPELINE", "1") == "0":
        return state()
    if pipeline_class is None:
        module = sys.modules.get("rvc.infer.pipeline")
        if module is None:
            return install_lazy()
        pipeline_class = module.Pipeline
    original = pipeline_class.voice_conversion
    if getattr(original, "_applio_v10_chunk_reuse", False):
        return state()
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
        count = sum(_target_call(node) for node in ast.walk(tree))
        if count != 1 or "torch" not in original.__globals__:
            _STATE["reason"] = f"unsupported voice_conversion source: {count} purge calls"
            return state()
        private_globals = dict(original.__globals__)
        private_globals["torch"] = _TorchView(original.__globals__["torch"])
        replacement = types.FunctionType(
            original.__code__, private_globals, original.__name__,
            original.__defaults__, original.__closure__)
        replacement.__kwdefaults__ = original.__kwdefaults__
        functools.update_wrapper(replacement, original)
        replacement._applio_v10_chunk_reuse = True
        if "net_g" in inspect.signature(original).parameters:
            chunk_body = replacement
            @functools.wraps(original)
            def voice_conversion(self, model, net_g, *args, **kwargs):
                if os.environ.get("APPLIO_HIP_V10_PIPELINE_AMP", "1") != "0":
                    net_g = AutocastSynthesizer(net_g, original.__globals__["torch"])
                return chunk_body(self, model, net_g, *args, **kwargs)
            voice_conversion._applio_v10_chunk_reuse = True
            voice_conversion._applio_v10_chunk_body = chunk_body
            replacement = voice_conversion
        pipeline_class.voice_conversion = replacement
        _STATE.update(installed=True, reason="private chunk CUDA view and scoped Synthesizer AMP; pipeline exit retained")
    except (OSError, TypeError, SyntaxError, AttributeError) as exc:
        _STATE["reason"] = "source inspection fallback: " + str(exc)
    return state()

class _Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        create = getattr(self.original, "create_module", None)
        return create(spec) if create else None

    def exec_module(self, module):
        self.original.exec_module(module)
        install(module.Pipeline)

class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "rvc.infer.pipeline":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec and spec.loader and hasattr(spec.loader, "exec_module"):
            spec.loader = _Loader(spec.loader)
        return spec

def install_lazy():
    """Arm one exact-module import hook without loading inference dependencies."""
    global _FINDER
    if os.environ.get("APPLIO_HIP_V10", "0") != "1" or os.environ.get("APPLIO_HIP_V10_PIPELINE", "1") == "0":
        return state()
    if "rvc.infer.pipeline" in sys.modules:
        return install(sys.modules["rvc.infer.pipeline"].Pipeline)
    if _FINDER is None:
        _FINDER = _Finder()
        sys.meta_path.insert(0, _FINDER)
        _STATE["reason"] = "armed for rvc.infer.pipeline import"
    return state()

def state():
    return dict(_STATE)
