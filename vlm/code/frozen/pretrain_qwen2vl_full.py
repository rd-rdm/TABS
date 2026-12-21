#!/usr/bin/env python3
"""MindSpeed-MM Qwen2-VL full-parameter pretraining entrypoint with validation."""

from copy import deepcopy
import os

import mindspeed.megatron_adaptor  # noqa: F401
from PIL import ImageFile
import megatron.core.optimizer as megatron_optimizer
from megatron.core import mpu
from megatron.core.enums import ModelType
from megatron.core.transformer.enums import AttnBackend
from megatron.training import get_args, print_rank_0

from mindspeed_mm.configs.config import mm_extra_args_provider
from mindspeed_mm.data import build_mm_dataloader, build_mm_dataset
from mindspeed_mm.data.data_utils.utils import build_iterations
from mindspeed_mm.models.qwen2vl_model import Qwen2VLModel
from mindspeed_mm.training import pretrain
from mindspeed_mm.utils.transformer_model_config import get_model_config
from pretrain_qwen2vl import forward_step


# Public web-scale corpora can contain otherwise-decodable images with short tails.
ImageFile.LOAD_TRUNCATED_IMAGES = True

OPTIMIZER_IMPL = os.environ.get("OPTIMIZER_IMPL", "adamw").lower()
MUON_SCOPE = os.environ.get("MUON_SCOPE", "all").lower()
if MUON_SCOPE not in {"all", "llm", "vision", "projector", "none"}:
    raise ValueError(f"unsupported MUON_SCOPE={MUON_SCOPE!r}")
if OPTIMIZER_IMPL == "muon":
    from muon_optimizer import HybridMuonAdamW

    # Use Megatron's SGD branch to avoid its Adam-only state initializer. The
    # actual optimizer still combines Muon with AdamW fallback parameter groups.
    megatron_optimizer.SGD = HybridMuonAdamW
elif OPTIMIZER_IMPL == "signsgd":
    from benchmark_optimizers import SignSGD

    megatron_optimizer.SGD = SignSGD
elif OPTIMIZER_IMPL == "lamb":
    from benchmark_optimizers import Lamb

    megatron_optimizer.SGD = Lamb
elif OPTIMIZER_IMPL != "adamw":
    raise ValueError(f"unsupported OPTIMIZER_IMPL={OPTIMIZER_IMPL!r}")


def _as_dict(config):
    return config.to_dict() if hasattr(config, "to_dict") else dict(config)


def _count_parameters(model, prefix=None):
    parameters = (
        (name, parameter)
        for name, parameter in model.named_parameters()
        if prefix is None or name.startswith(prefix)
    )
    total = 0
    trainable = 0
    for _, parameter in parameters:
        total += parameter.numel()
        if parameter.requires_grad:
            trainable += parameter.numel()
    return total, trainable


def _mark_muon_parameters(model):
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
    module_counts = {
        module: {"numel": 0, "tensors": 0}
        for module in ("llm", "vision", "projector")
    }
    for name, parameter in model.named_parameters():
        lower_name = name.lower()
        if lower_name.startswith("image_encoder.encoder."):
            module = "vision"
        elif lower_name.startswith("image_encoder.projector."):
            module = "projector"
        else:
            module = "llm"
        scope_selected = MUON_SCOPE == "all" or MUON_SCOPE == module
        eligible = (
            parameter.requires_grad
            and parameter.ndim == 2
            and min(parameter.shape) >= 128
            and not any(fragment in lower_name for fragment in excluded_fragments)
            and scope_selected
        )
        parameter._muon_eligible = eligible
        parameter._muon_module = module
        if not parameter.requires_grad:
            continue
        if eligible:
            muon_numel += parameter.numel()
            muon_tensors += 1
            module_counts[module]["numel"] += parameter.numel()
            module_counts[module]["tensors"] += 1
        else:
            adam_numel += parameter.numel()
            adam_tensors += 1
    module_summary = ",".join(
        f"{module}:{values['numel']}/{values['tensors']}"
        for module, values in module_counts.items()
    )
    print_rank_0(
        "Muon parameter audit: "
        f"scope={MUON_SCOPE}, "
        f"muon={muon_numel:,}/{muon_tensors} tensors, "
        f"adamw={adam_numel:,}/{adam_tensors} tensors, "
        f"muon_by_module={module_summary}"
    )


def model_provider(pre_process=True, post_process=True):
    args = get_args()
    print_rank_0("building full-parameter Qwen2-VL model ...")
    vlm_config = deepcopy(args.mm.model)
    vlm_config.pre_process = pre_process
    vlm_config.post_process = post_process

    full_pretrain = bool(getattr(vlm_config, "full_pretrain", False))
    freeze_vision = bool(getattr(vlm_config.image_encoder.vision_encoder, "freeze", False))
    freeze_projector = bool(getattr(vlm_config.image_encoder.vision_projector, "freeze", False))
    if full_pretrain and (freeze_vision or freeze_projector):
        raise ValueError("full_pretrain requires both the vision encoder and projector to be unfrozen")

    vlm_config.image_encoder.vision_encoder = get_model_config(vlm_config.image_encoder.vision_encoder)
    vlm_config.image_encoder.vision_projector = get_model_config(vlm_config.image_encoder.vision_projector)
    vlm_config.text_decoder = get_model_config(vlm_config.text_decoder)
    if not hasattr(vlm_config, "attention_backend"):
        vlm_config.attention_backend = AttnBackend.auto

    model = Qwen2VLModel(vlm_config)
    model.freeze(
        freeze_text_decoder=False,
        freeze_image_encoder=freeze_vision,
        freeze_image_projection=freeze_projector,
    )

    total, trainable = _count_parameters(model)
    image_total, image_trainable = _count_parameters(model, "image_encoder")
    print_rank_0(
        "formal parameter audit: "
        f"trainable={trainable:,}/{total:,}, "
        f"image_trainable={image_trainable:,}/{image_total:,}"
    )
    if full_pretrain and image_trainable != image_total:
        raise RuntimeError("full_pretrain parameter audit found frozen image parameters")
    if OPTIMIZER_IMPL == "muon":
        _mark_muon_parameters(model)
    return model


def _build_loader(dataset_param, dataloader_param, consumed_samples, training):
    args = get_args()
    dataset = build_mm_dataset(dataset_param)
    loader_config = _as_dict(dataloader_param)

    # The stock config keeps this value at one, which silently diverges from Megatron's MBS.
    loader_config["batch_size"] = args.micro_batch_size
    loader_config["shuffle"] = False

    if training and consumed_samples:
        if not hasattr(dataset, "dataset") or not hasattr(dataset.dataset, "skip"):
            raise RuntimeError("cannot restore the streaming data cursor for this dataset type")
        dp_world_size = mpu.get_data_parallel_world_size()
        if consumed_samples % dp_world_size:
            raise RuntimeError(
                f"consumed samples {consumed_samples} are not divisible by DP size {dp_world_size}"
            )
        rank_samples = consumed_samples // dp_world_size
        dataset.dataset = dataset.dataset.skip(rank_samples)
        print_rank_0(f"restoring formal streaming cursor at {rank_samples} samples per DP rank")

    return build_mm_dataloader(
        dataset,
        loader_config,
        process_group=mpu.get_data_parallel_group(),
        dataset_param=dataset_param,
        consumed_samples=consumed_samples,
    )


def train_valid_test_datasets_provider(train_val_test_num_samples):
    del train_val_test_num_samples
    args = get_args()
    if (
        args.tensor_model_parallel_size != 1
        or args.pipeline_model_parallel_size != 1
        or getattr(args, "context_parallel_size", 1) != 1
    ):
        raise RuntimeError("formal streaming v1 currently requires TP=PP=CP=1")

    data_config = args.mm.data
    train_dataloader = _build_loader(
        data_config.dataset_param,
        data_config.dataloader_param,
        args.consumed_train_samples,
        training=True,
    )

    validation_dataset_param = getattr(data_config, "validation_dataset_param", None)
    validation_dataloader_param = getattr(data_config, "validation_dataloader_param", None)
    if validation_dataset_param is None or validation_dataloader_param is None:
        raise ValueError("formal data config must define validation dataset and dataloader parameters")
    validation_dataloader = _build_loader(
        validation_dataset_param,
        validation_dataloader_param,
        consumed_samples=0,
        training=False,
    )
    return build_iterations(train_dataloader, validation_dataloader, None)


if __name__ == "__main__":
    train_valid_test_datasets_provider.is_distributed = True
    pretrain(
        train_valid_test_datasets_provider,
        model_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        extra_args_provider=mm_extra_args_provider,
        args_defaults={"dataloader_type": "external", "vision_pretraining": False},
    )
