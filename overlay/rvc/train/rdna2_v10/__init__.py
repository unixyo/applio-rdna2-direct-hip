"""RDNA2 (RX 6900 XT, gfx1030) v1.0 training speedups on top of v0.8. Opt-in: APPLIO_RDNA2_V10=1.

Needs APPLIO_RDNA2_V08=1 as well. Adopted configuration (2026-11-10): v0.8 "B" + the native
replacement below. The fusion is off by default (APPLIO_RDNA2_V10_FUSION=1 turns it on):
the full B' (fusion + native) was held after blind listening on 2026-11-09, and the profile
showed the speed came from the native replacement alone.
  * ResBlock fusion (off by default) for 12 validated pairs (fusion_selection.json): LeakyReLU on the
    Conv input load, residual add on the Conv2 store, matching masks/residual gradient
    in backward. FP32 split partials with a fixed reduction order, no atomics.
  * Direct Triton kernels for 68 more directions / 31 shapes that MIOpen ran slower
    (native_dispatch.json): remaining Conv1d, discriminator period Conv2d, ConvTranspose1d.
Any other shape, dtype, layout or GPU keeps the v0.8 / native path.

Measured on the operating core.py train path (voice_model_A, 40k HiFi-GAN, KLM49 pretrain,
fp16, batch 8, FIND_MODE=FAST), one 100-epoch run per arm:
process 1285.2 s (v0.8 B) -> 1178.2 s (B + native, adopted) / 1172.2 s (B', held),
steady epoch 12.57 -> 11.44 / 11.47 s. B + native passed blind vocal listening (indistinguishable).
Not valid with APPLIO_DILATION_FOLD=1 (the fusion refuses to start).

Sources (byte-identical copies, the manifests check these SHAs on entry):
  <research-dir>/rdna2-ops/v10_fused_resblock.py, v10_native_conv.py,
  v08_direct_conv.py, v08_solver_select.py (case_id only),
  results/v10/fusion_full/selection.json, results/v10/native_selected/dispatch.json.
  See SOURCE.md. The fusion is keyed to rdna2_v08/dispatch.json.
"""

import os
import sys
from pathlib import Path

_DIR = Path(__file__).resolve().parent
ENABLED = os.environ.get("APPLIO_RDNA2_V10", "0") == "1"
FUSION = os.environ.get("APPLIO_RDNA2_V10_FUSION", "0") == "1"
FUSION_PAIRS = 12
NATIVE_SHAPES = 31

_state = {}


def _enter(fusion_hits, native_hits):
    """Enter both research contexts exactly as the v1.0 runs did (after v0.8)."""
    # The research modules import v08_direct_conv / v08_solver_select as top-level
    # modules and check their own file SHAs, so they run unmodified from this folder.
    if str(_DIR) not in sys.path:
        sys.path.insert(0, str(_DIR))
    os.environ.setdefault("APPLIO_RDNA2_V10_NATIVE", "1")
    import v10_fused_resblock
    import v10_native_conv

    contexts = []
    try:
        if FUSION:
            ctx = v10_fused_resblock.fused_resblocks(
                _DIR.parent / "rdna2_v08" / "dispatch.json",
                selection=str(_DIR / "fusion_selection.json"),
                hits=fusion_hits,
            )
            ctx.__enter__()
            contexts.append(ctx)
        ctx = v10_native_conv.measured_dispatch(_DIR / "native_dispatch.json", hits=native_hits)
        ctx.__enter__()
        contexts.append(ctx)
    except BaseException:
        for ctx in reversed(contexts):
            ctx.__exit__(None, None, None)
        raise
    return contexts


def install(train_module):
    """Run right after rdna2_v08.install(), before the models are built."""
    if not ENABLED or "contexts" in _state:
        return
    from rvc.train import rdna2_v08

    try:
        if not rdna2_v08.ENABLED or "dispatch" not in rdna2_v08._state:
            raise RuntimeError(
                "needs APPLIO_RDNA2_V08=1 and an enabled v0.8 install: "
                + rdna2_v08._state.get("disabled", "v0.8 is off")
            )
        _state["fusion_hits"], _state["native_hits"] = {}, {}
        _state["contexts"] = _enter(_state["fusion_hits"], _state["native_hits"])
    except Exception as exc:  # v0.8 off, APPLIO_DILATION_FOLD=1, changed source, ...
        _state.pop("fusion_hits", None)
        _state.pop("native_hits", None)
        _state["disabled"] = str(exc)
        print(f"[rdna2_v10] disabled, v0.8 training continues: {exc}")
        return
    print(
        f"[rdna2_v10] enabled: fusion_pairs={FUSION_PAIRS if FUSION else 0} native_shapes={NATIVE_SHAPES} "
        f"native={os.environ.get('APPLIO_RDNA2_V10_NATIVE')}"
    )


def report_epoch(epoch):
    """One line per epoch so the log shows whether the v1.0 kernels actually ran."""
    fusion, native = _state.get("fusion_hits"), _state.get("native_hits")
    if fusion is None:
        return
    print(
        f"[rdna2_v10] epoch={epoch} fused_pairs={len(fusion)}/{FUSION_PAIRS if FUSION else 0} "
        f"native_shapes={len(native)}/{NATIVE_SHAPES} calls={sum(fusion.values()) + sum(native.values())}"
    )
