"""Opt-in lab instrumentation for Applio training (branch lab/linux-rocm).

Everything here is a no-op unless its environment variable is set, so the
default training path is unchanged.

APPLIO_COMPILE=dec,d,enc   torch.compile these parts in place (nn.Module.compile
                           keeps state_dict keys, so checkpoints stay compatible).
                           dec = net_g.dec (vocoder), enc = net_g.enc_p + enc_q + flow,
                           d = net_d (discriminator).
APPLIO_COMPILE_MODE=...    torch.compile mode (default "default").
APPLIO_PROFILE_AT=N        profile global steps N..N+APPLIO_PROFILE_STEPS-1 (default 5)
                           and write <experiment_dir>/profile_step<N>.txt.
APPLIO_AMP_LOG=1           per epoch: GradScaler scale, skipped (inf/NaN) G/D steps,
                           non-finite losses, max grad norms.
APPLIO_RDNA2_V08=1         RX 6900 XT (gfx1030) solver DB + direct Conv1d + non-conv
                           speedups, see rvc/train/rdna2_v08/__init__.py.
APPLIO_WORKER_NO_GPU=1     hide the GPU from DataLoader worker processes (default: on
                           when APPLIO_RDNA2_V08=1, else off).
APPLIO_RDNA2_V10=1         v1.0 ResBlock fusion + 68 more direct Conv directions on top of
                           APPLIO_RDNA2_V08=1, see rvc/train/rdna2_v10/__init__.py.
"""

import os
import time

import torch

from rvc.train import rdna2_v08, rdna2_v10

rdna2_v08.prepare_env()

_COMPILE = [p for p in os.environ.get("APPLIO_COMPILE", "").split(",") if p]
_PROFILE_AT = int(os.environ.get("APPLIO_PROFILE_AT", "0") or 0)
_PROFILE_STEPS = int(os.environ.get("APPLIO_PROFILE_STEPS", "5") or 5)
_AMP_LOG = os.environ.get("APPLIO_AMP_LOG", "0") == "1"

_prof = None
_prof_dir = None
_amp = {}


def _unwrap(m):
    return m.module if hasattr(m, "module") else m


def maybe_compile(net_g, net_d):
    if not _COMPILE:
        return
    mode = os.environ.get("APPLIO_COMPILE_MODE", "default")
    g = _unwrap(net_g)
    targets = []
    if "dec" in _COMPILE:
        targets.append(("net_g.dec", g.dec))
    if "enc" in _COMPILE:
        targets += [("net_g.enc_p", g.enc_p), ("net_g.enc_q", g.enc_q), ("net_g.flow", g.flow)]
    if "d" in _COMPILE:
        targets.append(("net_d", _unwrap(net_d)))
    for name, mod in targets:
        mod.compile(mode=mode, dynamic=None)
        print(f"[lab] torch.compile {name} mode={mode}")


def _reset_amp():
    _amp.update(steps=0, skip_g=0, skip_d=0, bad_loss=0, gmax=0.0, dmax=0.0, t0=time.time())


def before_epoch():
    if _AMP_LOG:
        _reset_amp()


def after_step(global_step, scaler, experiment_dir, loss_disc=None, loss_gen=None,
               grad_norm_d=None, grad_norm_g=None, scale_before=None):
    global _prof, _prof_dir
    if _AMP_LOG:
        if not _amp:
            _reset_amp()
        _amp["steps"] += 1
        if scaler is not None and scaler.is_enabled() and scale_before is not None:
            # GradScaler halves the scale whenever a step was skipped for inf/NaN grads
            if scaler.get_scale() < scale_before:
                _amp["skip_g"] += 1
        for loss in (loss_disc, loss_gen):
            if loss is not None and not torch.isfinite(loss.detach()).all():
                _amp["bad_loss"] += 1
        for key, v in (("gmax", grad_norm_g), ("dmax", grad_norm_d)):
            if v is not None:
                v = float(v)
                if v == v and v != float("inf"):
                    _amp[key] = max(_amp[key], v)
    if _PROFILE_AT:
        if global_step == _PROFILE_AT - 1 and _prof is None:
            torch.cuda.synchronize()
            _prof_dir = experiment_dir
            _prof = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True,
            )
            _prof.__enter__()
        elif _prof is not None and global_step == _PROFILE_AT - 1 + _PROFILE_STEPS:
            torch.cuda.synchronize()
            _prof.__exit__(None, None, None)
            path = os.path.join(_prof_dir, f"profile_step{_PROFILE_AT}.txt")
            ka = _prof.key_averages()
            with open(path, "w") as f:
                f.write(f"steps profiled: {_PROFILE_STEPS}\n\n== by device time ==\n")
                f.write(ka.table(sort_by="self_device_time_total", row_limit=45))
                f.write("\n\n== by shape (top 30) ==\n")
                f.write(_prof.key_averages(group_by_input_shape=True).table(
                    sort_by="self_device_time_total", row_limit=30))
            print(f"[lab] profile written: {path}")
            _prof = False


def install_rdna2(train_module):
    # DataLoader workers (spawn) re-import train.py, and each worker opened its own GPU
    # queues (6 processes / 19 queues during training). On the 6900 XT that slowed every
    # kernel of the training process: 22 s -> 16 s per epoch (voice_model_A, 2026-11-08).
    # The workers only read data; pin_memory runs in this process. Create this process's
    # GPU context first, then hide the GPU from the processes it starts.
    default = "1" if rdna2_v08.ENABLED else "0"
    if os.environ.get("APPLIO_WORKER_NO_GPU", default) == "1" and torch.cuda.is_available():
        torch.zeros(1, device="cuda")
        os.environ["HIP_VISIBLE_DEVICES"] = "-1"
        print("[lab] DataLoader workers: GPU hidden (APPLIO_WORKER_NO_GPU=1)")
    rdna2_v08.install(train_module)
    rdna2_v10.install(train_module)


def after_epoch(epoch, scaler):
    rdna2_v08.report_epoch(epoch)
    rdna2_v10.report_epoch(epoch)
    if not _AMP_LOG or not _amp:
        return
    scale = scaler.get_scale() if scaler is not None and scaler.is_enabled() else None
    print(
        f"[lab] amp epoch={epoch} steps={_amp['steps']} scale={scale} "
        f"skipped_steps={_amp['skip_g']} nonfinite_losses={_amp['bad_loss']} "
        f"max_grad_g={_amp['gmax']:.1f} max_grad_d={_amp['dmax']:.1f}"
    )
    _reset_amp()
