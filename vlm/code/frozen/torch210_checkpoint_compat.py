"""Compatibility helpers for Megatron distributed checkpoints on torch 2.10."""

from __future__ import annotations

import inspect


def apply_checkpoint_compatibility() -> None:
    from megatron.core.dist_checkpointing.strategies import filesystem_async

    write_item = filesystem_async._write_item
    if "serialization_format" in inspect.signature(write_item).parameters:
        from torch.distributed.checkpoint.filesystem import SerializationFormat

        def write_item_compat(*args, **kwargs):
            if len(args) < 6 and "serialization_format" not in kwargs:
                kwargs["serialization_format"] = SerializationFormat.TORCH_SAVE
            return write_item(*args, **kwargs)

        filesystem_async._write_item = write_item_compat

    from megatron.core.dist_checkpointing.core import CheckpointingException
    from megatron.core.dist_checkpointing.dict_utils import nested_values
    from megatron.core.dist_checkpointing.strategies import torch as torch_strategy
    from megatron.core.dist_checkpointing.strategies.resharding import (
        TensorReformulationMetadata,
        is_nd_flattened_tensor,
        nd_flattened_tensor_reformulated_global_shape,
    )
    from torch.distributed.checkpoint import FileSystemReader

    original = torch_strategy.get_reformulation_metadata

    def get_reformulation_metadata_compat(sharded_state_dict, checkpoint_dir):
        metadata = FileSystemReader(checkpoint_dir).read_metadata()
        if hasattr(metadata, "mcore_data"):
            return original(sharded_state_dict, checkpoint_dir)

        reformulation_metadata = {}
        for sharded_tensor in nested_values(sharded_state_dict):
            if not is_nd_flattened_tensor(sharded_tensor):
                continue
            checkpoint_tensor = metadata.state_dict_metadata.get(sharded_tensor.key)
            if checkpoint_tensor is None:
                continue
            current_saved_shape = nd_flattened_tensor_reformulated_global_shape(
                sharded_tensor
            )
            checkpoint_saved_shape = tuple(checkpoint_tensor.size)
            if current_saved_shape != checkpoint_saved_shape:
                raise CheckpointingException(
                    "torch 2.10 checkpoint is missing MCore N-D metadata and the "
                    f"saved layout differs for {sharded_tensor.key}: "
                    f"checkpoint={checkpoint_saved_shape}, "
                    f"current={current_saved_shape}"
                )
            reformulation_metadata[sharded_tensor.key] = TensorReformulationMetadata(
                tuple(sharded_tensor.global_shape), checkpoint_saved_shape
            )
        return reformulation_metadata

    torch_strategy.get_reformulation_metadata = get_reformulation_metadata_compat

