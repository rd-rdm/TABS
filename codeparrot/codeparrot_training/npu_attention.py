"""Device-specific FP32 guard for Transformers 4.41 GPT-2 upcast attention.

Its CUDA autocast guard does not disable NPU autocast. Keep the original
attention algorithm, masks, dropout and parameter layout; guard its NPU scope.
"""

import functools
import types


def install_npu_attention_fp32(model):
    from transformers.models.gpt2.modeling_gpt2 import GPT2Attention

    layers = [module for module in model.modules() if isinstance(module, GPT2Attention)]
    if not layers or any(not layer.reorder_and_upcast_attn for layer in layers):
        raise ValueError("npu_attention_fp32 requires GPT-2 reorder_and_upcast_attn")
    for layer in layers:
        if getattr(layer, "_npu_attention_fp32_installed", False):
            continue
        original = layer._upcast_and_reordered_attn

        @functools.wraps(original)
        def guarded(self, query, key, value, *args, _original=original, **kwargs):
            if query.device.type == "npu":
                import torch_npu

                with torch_npu.npu.amp.autocast(enabled=False):
                    return _original(query, key, value, *args, **kwargs)
            return _original(query, key, value, *args, **kwargs)

        layer._upcast_and_reordered_attn = types.MethodType(guarded, layer)
        layer._npu_attention_fp32_installed = True
    return len(layers)
