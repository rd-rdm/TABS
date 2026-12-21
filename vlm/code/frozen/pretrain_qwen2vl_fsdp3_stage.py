#!/usr/bin/env python3
"""Qwen2-VL training stages for language, vision, and multimodal pretraining."""

from __future__ import annotations

from copy import deepcopy
from functools import partial
import math
import os
from types import MethodType

import mindspeed.megatron_adaptor  # noqa: F401
from megatron.core import parallel_state
import megatron.core.optimizer as megatron_optimizer
from megatron.core.optimizer import distrib_optimizer as megatron_distrib_optimizer
import megatron.training.training as megatron_training
import mindspeed_mm.training as mm_training
from mindspeed_mm.models.vision.vision_encoders import qwen2vl_vit_model
import torch
import torch.nn.functional as F
from megatron.core.enums import ModelType
from megatron.training import get_args, print_rank_0
from megatron.training.utils import average_losses_across_data_parallel_group
from mindspeed_mm.configs.config import mm_extra_args_provider
from mindspeed_mm.data.datasets import qwen2vl_dataset
from mindspeed_mm.utils.transformer_model_config import get_model_config
from torch import nn
from torch.utils.data import Subset
from torchvision import datasets, transforms

import pretrain_gpt as gpt_pretraining
import pretrain_qwen2vl_initial as instrumented
from torch210_checkpoint_compat import apply_checkpoint_compatibility


apply_checkpoint_compatibility()

if os.environ.get("VLM_FORMAL_SUITE"):
    from tar_reader_cache import install as install_tar_cache

    install_tar_cache(64)

STAGE = os.environ.get("VLM_TRAIN_STAGE", "").lower()
if STAGE not in {"language", "vision", "stage1", "projector", "joint"}:
    raise ValueError(f"unsupported VLM_TRAIN_STAGE={STAGE!r}")

OPTIMIZER_IMPL = os.environ.get("OPTIMIZER_IMPL", "adamw").lower()
if OPTIMIZER_IMPL == "muon":
    from muon_optimizer import HybridMuonAdamW as BaseHybridMuonAdamW

    class StageHybridMuonAdamW(BaseHybridMuonAdamW):
        """Transfer original matrix metadata to custom-FSDP optimizer shards."""

        def __init__(self, params, *args, **kwargs):
            source_groups = list(params)
            if source_groups and not isinstance(source_groups[0], dict):
                source_groups = [{"params": source_groups}]

            inferred_numel = 0
            inferred_local_numel = 0
            inferred_tensors = 0
            sharded_tensors = 0
            dimension_counts = {}
            group_audit = []
            for group in source_groups:
                update_group = float(group.get("lr_mult", 1.0)) != 0.0
                group_dimensions = {}
                for parameter in group["params"]:
                    original = getattr(parameter, "orig_param", parameter)
                    original_ndim = original.ndim
                    dimension_counts[original_ndim] = (
                        dimension_counts.get(original_ndim, 0) + 1
                    )
                    group_dimensions[original_ndim] = (
                        group_dimensions.get(original_ndim, 0) + 1
                    )
                    eligible = (
                        update_group
                        and bool(getattr(original, "_muon_eligible", False))
                    )
                    parameter._muon_eligible = eligible
                    if eligible:
                        inferred_numel += original.numel()
                        inferred_local_numel += parameter.numel()
                        inferred_tensors += 1
                        if USE_CUSTOM_FSDP:
                            if not hasattr(original, "fully_shard_param_local_index"):
                                raise RuntimeError(
                                    "custom-FSDP Muon parameter is missing its shard range"
                                )
                            parameter._muon_full_shape = tuple(original.shape)
                            parameter._muon_shard_range = tuple(
                                original.fully_shard_param_local_index
                            )
                            sharded_tensors += 1
                group_audit.append(
                    {
                        "lr_mult": float(group.get("lr_mult", 1.0)),
                        "dimensions": group_dimensions,
                    }
                )

            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                print(
                    "VLM optimizer Muon inference audit: "
                    f"numel={inferred_numel:,}, tensors={inferred_tensors}, "
                    f"local_numel={inferred_local_numel:,}, "
                    f"fsdp_sharded={sharded_tensors}, "
                    f"dimensions={dimension_counts}, groups={group_audit}",
                    flush=True,
                )
            if inferred_tensors == 0:
                raise RuntimeError(
                    "Muon found no matrix parameters at optimizer construction; "
                    "refusing to fall back silently to AdamW"
                )
            if USE_CUSTOM_FSDP:
                kwargs["muon_process_group"] = parallel_state.get_data_parallel_group(
                    with_context_parallel=True
                )
            super().__init__(source_groups, *args, **kwargs)

    # Megatron's SGD branch avoids allocating Adam state for Muon matrices.
    megatron_optimizer.SGD = StageHybridMuonAdamW
    # DistributedOptimizer only uses Adam here as an accepted-type guard. A
    # nested tuple lets Muon pass that guard without taking HybridDeviceOptimizer
    # save/load branches whose interface and state layout are different.
    megatron_distrib_optimizer.Adam = (
        megatron_distrib_optimizer.Adam,
        StageHybridMuonAdamW,
    )
elif OPTIMIZER_IMPL == "lamb":
    from lamb_optimizer import ShardedLamb

    class StageLamb(ShardedLamb):
        def __init__(self, params, *args, **kwargs):
            groups = list(params)
            if groups and not isinstance(groups[0], dict):
                groups = [{"params": groups}]
            if USE_CUSTOM_FSDP:
                for group in groups:
                    if group.get("lr_mult", 1) == 0:
                        continue
                    for parameter in group["params"]:
                        original = getattr(parameter, "orig_param", parameter)
                        if not hasattr(original, "fully_shard_param_local_index"):
                            raise RuntimeError("LAMB missing original FSDP shard metadata")
                        parameter._lamb_full_numel = original.numel()
                        parameter._lamb_shard_range = tuple(original.fully_shard_param_local_index)
                kwargs["process_group"] = parallel_state.get_data_parallel_group(
                    with_context_parallel=True)
            super().__init__(groups, *args, **kwargs)

    megatron_optimizer.SGD = StageLamb
    megatron_distrib_optimizer.Adam = (megatron_distrib_optimizer.Adam, StageLamb)
elif OPTIMIZER_IMPL == "signsgd":
    from benchmark_optimizers import SignSGD

    megatron_optimizer.SGD = SignSGD
    # SignSGD is elementwise and remains valid on custom-FSDP flat shards.
    megatron_distrib_optimizer.HybridDeviceOptimizer = SignSGD
elif OPTIMIZER_IMPL != "adamw":
    raise ValueError(f"unsupported OPTIMIZER_IMPL={OPTIMIZER_IMPL!r}")

USE_CUSTOM_FSDP = os.environ.get("VLM_USE_CUSTOM_FSDP", "1") == "1"

IMAGENET_ROOT = os.environ.get(
    "IMAGENET_ROOT", "/mnt/liuyx_data/ImageNet_imagefolder"
)
IMAGENET_SMOKE_SAMPLES = int(os.environ.get("IMAGENET_SMOKE_SAMPLES", "64"))
IMAGENET_DATA_MODE = os.environ.get(
    "IMAGENET_DATA_MODE", "balanced_smoke"
).lower()
if IMAGENET_DATA_MODE not in {"balanced_smoke", "full"}:
    raise ValueError(f"unsupported IMAGENET_DATA_MODE={IMAGENET_DATA_MODE!r}")
NUM_CLASSES = 1000
PATCH_SIZE = 14
TEMPORAL_PATCH_SIZE = 2
SPATIAL_MERGE_SIZE = 2
_batch_audit_printed = False
_mrope_audit_printed = False


def _patch_consistent_image_resolution() -> None:
    """Keep dataset token expansion and collator pixels on one resolution."""
    original = qwen2vl_dataset.AutoProcessor.from_pretrained
    image_resolution = int(os.environ.get("VLM_IMAGE_RESOLUTION", "224"))

    class DatasetAutoProcessor:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            processor = original(*args, **kwargs)
            processor.image_resolution = image_resolution
            return processor

    qwen2vl_dataset.AutoProcessor = DatasetAutoProcessor


def _patch_mini_mrope_sections() -> None:
    original = qwen2vl_vit_model.apply_multimodal_rotary_pos_emb

    def apply_mrope_compat(
        q, k, cos, sin, mrope_section, unsqueeze_dim=1, use_fused_rope=True
    ):
        global _mrope_audit_printed
        target = cos.shape[-1] // 2
        if sum(mrope_section) != target:
            first = target // 4
            second = (target - first) // 2
            mrope_section = [first, second, target - first - second]
            if not _mrope_audit_printed:
                print_rank_0(
                    "VLM mRoPE audit: "
                    f"head_dim={cos.shape[-1]}, sections={mrope_section}"
                )
                _mrope_audit_printed = True
        return original(
            q,
            k,
            cos,
            sin,
            mrope_section,
            unsqueeze_dim=unsqueeze_dim,
            use_fused_rope=use_fused_rope,
        )

    qwen2vl_vit_model.apply_multimodal_rotary_pos_emb = apply_mrope_compat


_patch_mini_mrope_sections()
_patch_consistent_image_resolution()


def stage_extra_args_provider(parser):
    parser = mm_extra_args_provider(parser)
    if not any(
        action.dest == "delay_param_gather"
        for action in parser._actions
    ):
        group = parser.add_argument_group("MindSpeed-MM compatibility")
        group.add_argument(
            "--delay-param-gather", action="store_true", default=False
        )
    return parser


def current_megatron_train(
    forward_step_func,
    model,
    optimizer,
    opt_param_scheduler,
    train_data_iterator,
    valid_data_iterator,
    process_non_loss_data_func,
    config,
):
    if os.environ.get("VLM_FORMAL_SUITE"):
        from formal_comparison_runtime import evaluate_initial

        evaluate_initial(
            forward_step_func, valid_data_iterator, model,
            process_non_loss_data_func, config,
        )
    result = megatron_training.train(
        forward_step_func,
        model,
        optimizer,
        opt_param_scheduler,
        train_data_iterator,
        valid_data_iterator,
        process_non_loss_data_func,
        config,
        {},
        None,
    )
    if os.environ.get("VLM_BATCH_PROFILE"):
        print(
            f"BATCH_PROFILE_MEMORY rank={torch.distributed.get_rank()} "
            f"allocated_mib={torch.cuda.max_memory_allocated() / 2**20:.1f} "
            f"reserved_mib={torch.cuda.max_memory_reserved() / 2**20:.1f}",
            flush=True,
        )
    return result


def _module_for_parameter(name: str) -> str:
    lower_name = name.lower()
    while lower_name.startswith("module."):
        lower_name = lower_name.removeprefix("module.")
    if lower_name.startswith("image_encoder.encoder."):
        return "vision"
    if lower_name.startswith("image_encoder.projector."):
        return "projector"
    if lower_name.startswith("vision_classifier."):
        return "classifier"
    return "llm"


def _configure_trainable_parameters(model) -> None:
    selected = {
        "language": {"llm"},
        "vision": {"vision", "classifier"},
        "stage1": {"vision"},
        "projector": {"projector"},
        "joint": {"vision", "projector", "llm"},
    }[STAGE]
    backprop_modules = {
        "language": {"llm"},
        "vision": {"vision", "classifier"},
        # Custom FSDP needs the complete differentiable path to participate in
        # backward. Only the ViT is updated; the projector and LLM use lr_mult=0.
        "stage1": {"vision", "projector", "llm"},
        "projector": {"vision", "projector", "llm"},
        "joint": {"vision", "projector", "llm"},
    }[STAGE]
    if not USE_CUSTOM_FSDP:
        backprop_modules = selected
    counts = {
        name: [0, 0, 0]
        for name in ("vision", "projector", "llm", "classifier")
    }
    for name, parameter in model.named_parameters():
        module = _module_for_parameter(name)
        is_native_projector_norm = name.startswith(
            "image_encoder.projector.layernorm."
        )
        is_outer_input_embedding = name == "embedding.word_embeddings.weight"
        is_fsdp_unsupported = USE_CUSTOM_FSDP and (
            is_native_projector_norm or is_outer_input_embedding
        )
        parameter.requires_grad = (
            module in backprop_modules and not is_fsdp_unsupported
        )
        counts[module][0] += parameter.numel()
        if parameter.requires_grad:
            counts[module][1] += parameter.numel()
        if module in selected and not is_fsdp_unsupported:
            counts[module][2] += parameter.numel()

    unexpected = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and _module_for_parameter(name) not in backprop_modules
    ]
    if unexpected:
        raise RuntimeError(f"unexpected trainable parameters: {unexpected[:5]}")
    if any(counts[module][2] == 0 for module in selected):
        raise RuntimeError(f"stage {STAGE} has an empty trainable module: {counts}")

    summary = ",".join(
        f"{module}:backprop={backprop}/update={update}/total={total}"
        for module, (total, backprop, update) in counts.items()
    )
    print_rank_0(f"VLM stage parameter audit: stage={STAGE}, {summary}")


def _stage_scale_lr_cond(name, parameter) -> bool:
    del parameter
    selected = {
        "language": {"llm"},
        "vision": {"vision", "classifier"},
        "stage1": {"vision"},
        "projector": {"projector"},
        "joint": {"vision", "projector", "llm"},
    }[STAGE]
    return _module_for_parameter(name) not in selected


def _mark_muon_parameters(model) -> None:
    excluded_fragments = (
        "embedding",
        "word_embeddings",
        "position_embeddings",
        "output_layer",
        "lm_head",
        "patch_embed",
    )
    muon_numel = 0
    adam_numel = 0
    muon_tensors = 0
    adam_tensors = 0
    for name, parameter in model.named_parameters():
        lower_name = name.lower()
        eligible = (
            parameter.requires_grad
            and not _stage_scale_lr_cond(name, parameter)
            and parameter.ndim == 2
            and min(parameter.shape) >= 128
            and not any(fragment in lower_name for fragment in excluded_fragments)
        )
        parameter._muon_eligible = eligible
        if not parameter.requires_grad:
            continue
        if eligible:
            muon_numel += parameter.numel()
            muon_tensors += 1
        else:
            adam_numel += parameter.numel()
            adam_tensors += 1
    print_rank_0(
        "VLM Muon parameter audit: "
        f"stage={STAGE}, muon={muon_numel:,}/{muon_tensors} tensors, "
        f"adamw={adam_numel:,}/{adam_tensors} tensors"
    )


def stage_setup_model_and_optimizer(model_provider_func, model_type):
    print_rank_0(
        "VLM optimizer audit: stage="
        f"{STAGE}, non-stage backprop parameters use lr_mult=0"
    )
    return megatron_training.setup_model_and_optimizer(
        model_provider_func,
        model_type,
        scale_lr_cond=_stage_scale_lr_cond,
        lr_mult=0.0,
    )


def _register_gradient_audit(model) -> None:
    chosen = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or parameter.ndim < 2:
            continue
        chosen.setdefault(_module_for_parameter(name), (name, parameter))

    seen = set()

    def make_hook(module: str, name: str):
        def hook(gradient):
            if module in seen:
                return gradient
            seen.add(module)
            norm = float(gradient.float().norm().item())
            print_rank_0(
                "VLM stage gradient audit: "
                f"stage={STAGE}, module={module}, parameter={name}, "
                f"norm={norm:.8e}, finite={math.isfinite(norm)}"
            )
            return gradient

        return hook

    for module, (name, parameter) in chosen.items():
        parameter.register_hook(make_hook(module, name))
    print_rank_0(
        f"VLM stage gradient audit armed: stage={STAGE}, "
        + ",".join(sorted(chosen))
    )


def model_provider(pre_process=True, post_process=True):
    model = instrumented.base.model_provider(
        pre_process=pre_process, post_process=post_process
    )
    vision_config = deepcopy(get_args().mm.model.image_encoder.vision_encoder)
    vision_config = get_model_config(vision_config)
    if STAGE == "vision" or USE_CUSTOM_FSDP:
        model.vision_classifier = nn.Linear(vision_config.hidden_size, NUM_CLASSES)
    if STAGE == "language":
        # Keep the image modules in the checkpoint while bypassing them for C4.
        model.add_image_encoder = False

        def enable_embedding_output_grad(_module, _inputs, output):
            return output.requires_grad_(True)

        model.embedding.register_forward_hook(enable_embedding_output_grad)
        print_rank_0(
            "C4 language stage audit: full VLM checkpoint enabled, "
            "image path bypassed, frozen embedding output requires grad"
        )
    elif STAGE == "vision":
        model.forward = MethodType(_vision_model_forward, model)
    _configure_trainable_parameters(model)
    if OPTIMIZER_IMPL == "muon":
        _mark_muon_parameters(model)
    _register_gradient_audit(model)
    return model


def _vision_model_forward(self, patches, grid_thw, batch_size):
    features = self.image_encoder.encoder(patches, grid_thw)
    features = features.squeeze(1).reshape(batch_size, -1, features.shape[-1])
    return self.vision_classifier(features.mean(dim=1))


def _balanced_subset(dataset, sample_count: int) -> Subset:
    if sample_count <= 0 or sample_count % 8:
        raise ValueError("ImageNet smoke sample count must be positive and divisible by 8")
    first_by_class = {}
    for index, (_, label) in enumerate(dataset.samples):
        first_by_class.setdefault(label, index)
        if len(first_by_class) == sample_count:
            break
    if len(first_by_class) != sample_count:
        raise RuntimeError(
            f"needed {sample_count} ImageNet classes, found {len(first_by_class)}"
        )
    return Subset(dataset, list(first_by_class.values()))


def _image_transform(training: bool):
    spatial = (
        [
            transforms.RandomResizedCrop(
                224,
                scale=(0.5, 1.0),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
        ]
        if training
        else [
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
        ]
    )
    return transforms.Compose(
        spatial
        + [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )


def imagenet_datasets_provider(train_val_test_num_samples):
    del train_val_test_num_samples
    train = datasets.ImageFolder(
        os.path.join(IMAGENET_ROOT, "train"), _image_transform(training=True)
    )
    validation = datasets.ImageFolder(
        os.path.join(IMAGENET_ROOT, "val"), _image_transform(training=False)
    )
    if len(train.classes) != NUM_CLASSES or len(validation.classes) != NUM_CLASSES:
        raise RuntimeError(
            f"expected ImageNet-1K, found train={len(train.classes)}, "
            f"validation={len(validation.classes)} classes"
        )
    if IMAGENET_DATA_MODE == "balanced_smoke":
        train = _balanced_subset(train, IMAGENET_SMOKE_SAMPLES)
        validation = _balanced_subset(validation, IMAGENET_SMOKE_SAMPLES)
    print_rank_0(
        f"ImageNet stage audit: mode={IMAGENET_DATA_MODE}, classes={NUM_CLASSES}, "
        f"train_samples={len(train)}, validation_samples={len(validation)}"
    )
    return train, validation, None


def _qwen_flatten_patches(images: torch.Tensor):
    batch, channels, height, width = images.shape
    if height % (PATCH_SIZE * SPATIAL_MERGE_SIZE) or width % (
        PATCH_SIZE * SPATIAL_MERGE_SIZE
    ):
        raise ValueError(f"invalid Qwen2-VL image size: {(height, width)}")
    grid_h = height // PATCH_SIZE
    grid_w = width // PATCH_SIZE
    patches = images.unsqueeze(1).repeat(1, TEMPORAL_PATCH_SIZE, 1, 1, 1)
    patches = patches.reshape(
        batch,
        1,
        TEMPORAL_PATCH_SIZE,
        channels,
        grid_h // SPATIAL_MERGE_SIZE,
        SPATIAL_MERGE_SIZE,
        PATCH_SIZE,
        grid_w // SPATIAL_MERGE_SIZE,
        SPATIAL_MERGE_SIZE,
        PATCH_SIZE,
    )
    patches = patches.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
    patches = patches.reshape(
        batch * grid_h * grid_w,
        channels * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE,
    )
    grid_thw = torch.tensor(
        [[1, grid_h, grid_w]] * batch, dtype=torch.long, device=images.device
    )
    return patches, grid_thw


def classification_loss(labels, logits):
    loss = F.cross_entropy(logits.float(), labels)
    accuracy = (logits.argmax(dim=-1) == labels).float().mean()
    averaged = average_losses_across_data_parallel_group([loss, accuracy])
    return loss.unsqueeze(0), {"loss": averaged[0], "accuracy": averaged[1]}


def language_forward_step(data_iterator, model):
    global _batch_audit_printed
    tokens, labels, loss_mask, attention_mask, position_ids = (
        gpt_pretraining.get_batch(data_iterator)
    )
    if attention_mask is None:
        # Qwen2VLModel otherwise chooses seq_len + 1 as the causal-mask target,
        # while C4's no-padding GPT batch has exactly seq_len key positions.
        attention_mask = torch.ones_like(tokens, dtype=torch.long)
    if not _batch_audit_printed:
        print_rank_0(
            "C4 language batch audit: "
            f"tokens={tuple(tokens.shape)}, labels={tuple(labels.shape)}, "
            f"loss_mask={tuple(loss_mask.shape)}, "
            f"attention_mask={None if attention_mask is None else tuple(attention_mask.shape)}, "
            f"position_ids={tuple(position_ids.shape)}, "
            f"supervised={int(loss_mask.sum().item())}, image_path=false"
        )
        _batch_audit_printed = True
    output = model(
        input_ids=tokens,
        pixel_values=None,
        image_grid_thw=None,
        attention_mask=attention_mask,
        labels=labels,
        position_ids=position_ids,
    )
    return output["loss"], partial(gpt_pretraining.loss_func, loss_mask)


def vision_forward_step(data_iterator, model):
    global _batch_audit_printed
    images, labels = next(data_iterator)
    device = torch.cuda.current_device()
    patches, grid_thw = _qwen_flatten_patches(images)
    patches = patches.to(device, non_blocking=True)
    grid_thw = grid_thw.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    logits = model(patches, grid_thw, images.shape[0])
    if not _batch_audit_printed:
        print_rank_0(
            "ImageNet batch audit: "
            f"images={tuple(images.shape)}, patches={tuple(patches.shape)}, "
            f"grid={tuple(grid_thw.shape)}, logits={tuple(logits.shape)}"
        )
        _batch_audit_printed = True
    return logits, partial(classification_loss, labels)


def multimodal_forward_step(data_iterator, model):
    global _batch_audit_printed
    input_ids, labels, attention_mask, pixel_values, image_grid_thw = (
        instrumented.get_batch(data_iterator)
    )
    image_tokens = int(
        (input_ids == instrumented.IMAGE_CONTEXT_TOKEN_ID).sum().item()
    )
    expected_image_tokens = int(
        (image_grid_thw.prod(dim=1) // (SPATIAL_MERGE_SIZE ** 2)).sum().item()
    )
    if image_tokens != expected_image_tokens:
        raise RuntimeError(
            "image token/grid mismatch: "
            f"input_ids={image_tokens}, grid={expected_image_tokens}, "
            f"grid_thw={image_grid_thw.tolist()}"
        )
    # Custom FSDP marks the first trainable module ready from its full backward
    # hook. The hook only fires on grad-input when at least one input requires
    # gradients, so keep the pixel leaf in the graph for projector/joint stages.
    pixel_values.requires_grad_(True)
    if not _batch_audit_printed:
        supervised = int((labels != -100).sum().item())
        print_rank_0(
            "VLM batch audit: "
            f"tokens={labels.numel()}, supervised={supervised}, "
            f"supervised_fraction={supervised / max(labels.numel(), 1):.6f}, "
            f"image_context_tokens={image_tokens}, "
            f"expected_image_tokens={expected_image_tokens}, "
            f"pixel_shape={tuple(pixel_values.shape)}, "
            f"pixel_input_grad={pixel_values.requires_grad}, "
            f"grid_thw={image_grid_thw.tolist()}"
        )
        _batch_audit_printed = True

    output = model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        attention_mask=attention_mask,
        labels=labels,
    )
    if instrumented.ENABLE_ZERO_IMAGE_EVAL and not getattr(
        model, "training", True
    ):
        zero_image_output = model(
            input_ids=input_ids,
            pixel_values=torch.zeros_like(pixel_values),
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            labels=labels,
        )
        return (output, zero_image_output), instrumented._loss_with_zero_image
    return output, instrumented.loss_func


if __name__ == "__main__":
    if STAGE == "language":
        gpt_pretraining.train_valid_test_datasets_provider.is_distributed = True
        dataset_provider = gpt_pretraining.train_valid_test_datasets_provider
        forward_step = language_forward_step
        defaults = {"dataloader_type": "cyclic", "vision_pretraining": False}
    elif STAGE == "vision":
        imagenet_datasets_provider.is_distributed = True
        dataset_provider = imagenet_datasets_provider
        forward_step = vision_forward_step
        defaults = {"dataloader_type": "cyclic", "vision_pretraining": False}
    else:
        instrumented.base.train_valid_test_datasets_provider.is_distributed = True
        dataset_provider = instrumented.base.train_valid_test_datasets_provider
        if os.environ.get("VLM_FORMAL_SUITE"):
            from formal_comparison_runtime import fixed_provider

            dataset_provider = fixed_provider(dataset_provider)
        forward_step = multimodal_forward_step
        defaults = {"dataloader_type": "external", "vision_pretraining": False}

    mm_training.train = current_megatron_train
    mm_training.setup_model_and_optimizer = stage_setup_model_and_optimizer
    mm_training.pretrain(
        dataset_provider,
        model_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        extra_args_provider=stage_extra_args_provider,
        args_defaults=defaults,
    )
