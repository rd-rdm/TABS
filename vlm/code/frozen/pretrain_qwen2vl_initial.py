#!/usr/bin/env python3
"""Instrumented Qwen2-VL entrypoint for isolated pipeline validation."""

from __future__ import annotations

import math
import os

import mindspeed.megatron_adaptor  # noqa: F401
import torch
from megatron.core.enums import ModelType
from megatron.training import print_rank_0
from megatron.training.utils import average_losses_across_data_parallel_group
from mindspeed_mm.configs.config import mm_extra_args_provider
from mindspeed_mm.training import pretrain
from pretrain_qwen2vl import get_batch, loss_func

import pretrain_qwen2vl_full as base


IMAGE_CONTEXT_TOKEN_ID = 151655
ENABLE_GRAD_AUDIT = os.environ.get("VLM_GRAD_AUDIT", "1") == "1"
ENABLE_ZERO_IMAGE_EVAL = os.environ.get("VLM_ZERO_IMAGE_EVAL", "1") == "1"
_batch_audit_printed = False


def _register_gradient_audit(model) -> None:
    if not ENABLE_GRAD_AUDIT:
        return

    selected = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or parameter.ndim < 2:
            continue
        lower_name = name.lower()
        if lower_name.startswith("image_encoder.encoder."):
            module = "vision"
        elif lower_name.startswith("image_encoder.projector."):
            module = "projector"
        else:
            module = "llm"
        selected.setdefault(module, (name, parameter))

    seen = set()

    def make_hook(module: str, name: str):
        def hook(gradient):
            if module in seen:
                return gradient
            seen.add(module)
            norm = float(gradient.float().norm().item())
            finite = math.isfinite(norm)
            print_rank_0(
                "VLM gradient audit: "
                f"module={module}, parameter={name}, norm={norm:.8e}, finite={finite}"
            )
            return gradient

        return hook

    for module, (name, parameter) in selected.items():
        parameter.register_hook(make_hook(module, name))
    print_rank_0("VLM gradient audit armed for: " + ",".join(sorted(selected)))


def model_provider(pre_process=True, post_process=True):
    model = base.model_provider(pre_process=pre_process, post_process=post_process)
    _register_gradient_audit(model)
    return model


def _loss_with_zero_image(outputs):
    original, zero_image = outputs
    original_loss = original["loss"].mean()
    zero_image_loss = zero_image["loss"].mean()
    averaged = average_losses_across_data_parallel_group(
        [original_loss, zero_image_loss]
    )
    return original_loss.unsqueeze(0), {
        "loss": averaged[0],
        "zero image loss": averaged[1],
        "zero image delta": averaged[1] - averaged[0],
    }


def forward_step(data_iterator, model):
    global _batch_audit_printed

    input_ids, labels, attention_mask, pixel_values, image_grid_thw = get_batch(
        data_iterator
    )
    if not _batch_audit_printed:
        supervised = int((labels != -100).sum().item())
        total = labels.numel()
        image_tokens = int((input_ids == IMAGE_CONTEXT_TOKEN_ID).sum().item())
        print_rank_0(
            "VLM batch audit: "
            f"tokens={total}, supervised={supervised}, "
            f"supervised_fraction={supervised / max(total, 1):.6f}, "
            f"image_context_tokens={image_tokens}, "
            f"pixel_shape={tuple(pixel_values.shape)}, "
            f"grid_shape={tuple(image_grid_thw.shape)}"
        )
        _batch_audit_printed = True

    output = model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        attention_mask=attention_mask,
        labels=labels,
    )
    if ENABLE_ZERO_IMAGE_EVAL and not getattr(model, "training", True):
        zero_image_output = model(
            input_ids=input_ids,
            pixel_values=torch.zeros_like(pixel_values),
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            labels=labels,
        )
        return (output, zero_image_output), _loss_with_zero_image
    return output, loss_func


if __name__ == "__main__":
    base.train_valid_test_datasets_provider.is_distributed = True
    pretrain(
        base.train_valid_test_datasets_provider,
        model_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        extra_args_provider=mm_extra_args_provider,
        args_defaults={"dataloader_type": "external", "vision_pretraining": False},
    )
