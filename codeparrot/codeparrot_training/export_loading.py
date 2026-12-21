"""Offline loader shipped with each export; restores the NPU attention policy.

Use load_export_model(export_directory, device='npu:0') under NPU autocast.
The shipped npu_attention.py is loaded by absolute path, without remote code.
"""

import importlib.util
import json
from pathlib import Path


def load_export_model(path, device="cpu"):
    from transformers import GPT2LMHeadModel

    path = Path(path)
    policy = json.loads((path / "numerical_policy.json").read_text())
    if policy != {
        "schema_version": 1,
        "npu_attention_fp32": True,
        "parameter_dtype": "float32",
        "npu_autocast_dtype": "float16",
    }:
        raise ValueError("unsupported export numerical policy")
    model = GPT2LMHeadModel.from_pretrained(path, local_files_only=True).eval()
    if not getattr(model.config, "npu_attention_fp32", False):
        raise ValueError("export config is missing the NPU attention policy")
    spec = importlib.util.spec_from_file_location(
        "_export_npu_attention", path / "npu_attention.py"
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    count = helper.install_npu_attention_fp32(model)
    if count != model.config.n_layer:
        raise ValueError("incomplete NPU attention protection")
    return model.to(device)
