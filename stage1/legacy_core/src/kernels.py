"""Exact width-7 recomposition over official differentiable width-4/3 kernels."""
from types import MethodType

import torch
from torch.nn import functional as F
from profiler_gate import model_cuda_scope


def split_depthwise_conv7(signal, weight, bias, narrow):
    if signal.ndim != 3 or weight.shape != (signal.shape[1], 7):
        raise ValueError("Expected [B,D,T] inputs and [D,7] cross-correlation weights")
    # y[t] = sum_{i=0..6} w[i] * x[t+i-6]. The width-4 term
    # reads [t-3,t] and the width-3 term reads [t-6,t-4].
    recent = narrow(signal, weight[:, 3:].contiguous(), bias)
    history = narrow(signal, weight[:, :3].contiguous(), None)
    lagged = F.pad(history, (4, 0))[..., :signal.shape[-1]]
    return recent + lagged


def install_wide_training_route(language_model, trace):
    from causal_conv1d import causal_conv1d_fn
    changed = []
    for name, module in language_model.named_modules():
        if type(module).__name__ != "Lfm3ShortConv":
            continue
        if module.conv_kernel_size != 7:
            raise ValueError(f"Unexpected LM conv width at {name}")

        def width7(self, signal, owner=name):
            if not signal.is_cuda or signal.dtype != torch.bfloat16:
                raise RuntimeError("Width-7 route requires CUDA BF16")
            trace.add(owner)
            with model_cuda_scope("p11/model/conv/"+owner):
                return split_depthwise_conv7(signal, self.conv.weight.squeeze(1), self.conv.bias, causal_conv1d_fn)

        def no_segmented(self, signal, seq_idx, owner=name):
            raise RuntimeError(f"Unexpected packed/document training convolution at {owner}")

        module._conv = MethodType(width7, module)
        module._segmented_conv = MethodType(no_segmented, module)
        changed.append(name)
    if len(changed) != 13:
        raise ValueError(f"Unexpected count of fixed LFM3 width-7 language convs: {len(changed)}")
    return changed
