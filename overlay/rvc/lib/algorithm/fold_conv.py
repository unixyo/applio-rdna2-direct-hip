"""Opt-in dilated Conv1d replacement for AMD ROCm (lab/linux-rocm branch).

MIOpen on gfx1030 has no fast path for dilated 1D convolution. A dilated conv
with dilation d is mathematically the same as a dense conv run on d
interleaved phases of the input, so we reshape (B, C, T) -> (B*d, C, T/d),
run the dense conv, and reshape back.

Parameters, state_dict keys and weight_norm parametrizations are untouched:
checkpoints trained with or without this stay interchangeable.

Enabled only when APPLIO_DILATION_FOLD=1.
"""

import os

import torch
import torch.nn.functional as F

ENABLED = os.environ.get("APPLIO_DILATION_FOLD", "0") == "1"


class FoldConv1d(torch.nn.Conv1d):
    def _conv_forward(self, input, weight, bias):
        d = self.dilation[0]
        if (
            d == 1
            or self.stride[0] != 1
            or self.groups != 1
            or self.padding_mode != "zeros"
            or isinstance(self.padding, str)
            or input.dim() != 3
        ):
            return super()._conv_forward(input, weight, bias)
        B, C, T = input.shape
        p = self.padding[0]
        k = self.kernel_size[0]
        out_len = T + 2 * p - d * (k - 1)
        x = F.pad(input, (p, p))
        L = x.shape[-1]
        L2 = -(-L // d) * d
        if L2 != L:
            x = F.pad(x, (0, L2 - L))
        # (B, C, L2) -> (B, C, L2/d, d) -> (B, d, C, L2/d) -> (B*d, C, L2/d)
        x = x.view(B, C, L2 // d, d).permute(0, 3, 1, 2).reshape(B * d, C, L2 // d)
        y = F.conv1d(x, weight, bias)
        O = y.shape[1]
        y = y.view(B, d, O, -1).permute(0, 2, 3, 1).reshape(B, O, -1)
        return y[..., :out_len]


Conv1d = FoldConv1d if ENABLED else torch.nn.Conv1d
