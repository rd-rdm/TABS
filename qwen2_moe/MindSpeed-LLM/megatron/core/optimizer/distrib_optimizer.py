# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Megatron distributed optimizer."""


import itertools
import math
from collections import Counter
from dataclasses import replace
from logging import INFO, WARNING, getLogger
from typing import Callable, Dict, List, Optional, Tuple

import torch

HAVE_APEX_OR_TE = True
try:
    from transformer_engine.pytorch.optimizers import FusedAdam as Adam
except ImportError:
    try:
        from apex.optimizers import FusedAdam as Adam
    except ImportError:
        from torch.optim import AdamW as Adam

        HAVE_APEX_OR_TE = False

from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer

from .. import parallel_state, tensor_parallel
from ..config_logger import has_config_logger_enabled, log_config_to_disk
from ..dist_checkpointing import ShardedTensor
from ..dist_checkpointing.dict_utils import nested_values
from ..dist_checkpointing.mapping import (
    LocalNonpersistentObject,
    ShardedObject,
    ShardedStateDict,
    ShardedTensorFactory,
)
from ..dist_checkpointing.utils import extract_sharded_tensors_and_factories
from ..distributed.param_and_grad_buffer import (
    _ParamAndGradBuffer,
    dist_all_gather_func,
    partition_buckets,
    shard_buffer,
)
from ..fp8_utils import is_float8tensor, quantize_param_shard
from ..transformer.module import MegatronModule
from ..utils import log_single_rank
from .grad_scaler import MegatronGradScaler
from .lamb import compute_lamb_trust_ratio
from .optimizer import MixedPrecisionOptimizer, _zero_grad_group_helper
from .optimizer_config import OptimizerConfig
from .muon import (
    _get_muon_ns_compute_dtype,
    adjust_lr_for_muon,
    apply_muon_update,
    compute_muon_update_and_lr,
    get_or_create_fp32_momentum_buffer,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
)
from .muonecho import (
    MUONECHO_Q_CACHE_VERSION,
    _muonecho_mode_uses_standard_ns,
    _should_refresh_muonecho_q,
    compute_muonecho_update_and_lr,
)
from .muonpl import (
    DEFAULT_MUONPL_C2,
    MUONPL_OFFSTEP_SCHEDULES,
    _get_low_precision_compute_dtype,
    muonpl_lr_scaling_uses_global_tp_shape,
    muonpl_offstep_uses_deferred_apply,
    offstep_tp_suffix_deferred_factor_from_gram_batched,
    offstep_tp_suffix_from_x,
    refresh_shared_left_factor_from_gram0_batched,
)
from .remuon import compute_remuon_update_and_lr

logger = getLogger(__name__)
MUONPL_BATCHED_GRAM_MAX_NUMEL = 16 * 1024 * 1024


class Range:
    """
    A range represents a start and end points for indexing a shard
    from a full tensor.

    Args:
        start (int): Start index.
        end (int): End index.
    """

    def __init__(self, start: int, end: int):
        self.start = start
        self.end = end
        self.size = end - start

    def normalize(self, start: int = 0):
        """Shift start/end indexes to start at new start index.

        Both start and end indexes will be shifted by [new start] - [old start].

        Args:
            start (int): New start index.
        """
        return Range(start, start + self.size)

    def __str__(self):
        return "%d,%d [%d]" % (self.start, self.end, self.size)

    def __len__(self):
        return self.end - self.start


class DistributedOptimizer(MixedPrecisionOptimizer):
    """Distributed optimizer, for all data types (fp16, bf16, and fp32).

    See __init__() below for argument details.
    """

    @classmethod
    def _build_model_gbuf_param_range_map(
        cls,
        param_world_index_map: Dict[torch.nn.Parameter, Tuple],
        gbuf_world_range: Range,
        bucket_offset: int,
    ):
        """
        Build mapping from param reference to grad buffer shard ranges.

        This method builds a mapping from parameter references to grad
        buffer shard ranges, specific to each data-parallel (DP) rank's
        set of 'owned' parameters. Each grad buffer (padded to be an even
        multiple of DP-world-size) is conceptually divided into DP-world-size
        contiguous regions, where each DP rank 'owns' a contiguous region.
        Ownership in this sense means DP rank is responsible for reducing
        the relevant subset of grads, and updating the relevant subset of
        params.

        This conceptual partitioning of the grad buffer does NOT respect
        parameter boundaries, and as such it is assumed that each created
        range references a shard (or subset) of the full parameter. It is
        easiest to think of each DP rank as operating (i.e., reducing,
        gathering) purely on views into the grad buffer, for all model-to-
        main & main-to-model operations.

        This method creates four ranges:
        - The param's range within the entire grad buffer (i.e., world index).
        - The param's range within the relevant grad bucket's buffer.
        - The param's range within the DP rank's local view of the grad buffer.
        - The param's range within itself (i.e., its shard).
        """

        # Param range map.
        param_range_map = {}
        for param, param_world_indexes in param_world_index_map.items():

            # Param range.
            param_world_start, param_world_end, _ = param_world_indexes
            param_local_start = max(0, param_world_start - gbuf_world_range.start)
            param_local_end = min(gbuf_world_range.size, param_world_end - gbuf_world_range.start)

            # Add param, if within local gbuf range.
            if param_local_end > param_local_start:
                param_local_range = Range(param_local_start, param_local_end)
                param_world_range = param_local_range.normalize(
                    param_local_start + gbuf_world_range.start
                )
                param_world_range_in_bucket = Range(
                    param_world_range.start - bucket_offset, param_world_range.end - bucket_offset
                )
                sub_param_start = max(0, gbuf_world_range.start - param_world_start)
                sub_param_range = param_local_range.normalize(sub_param_start)
                param_range_map[param] = {
                    "gbuf_world": param_world_range,
                    "gbuf_world_in_bucket": param_world_range_in_bucket,
                    "gbuf_local": param_local_range,
                    "param": sub_param_range,
                }

        return param_range_map

    @classmethod
    def _build_model_gbuf_range(cls, param_and_grad_buffer: _ParamAndGradBuffer, bucket_index: int):
        """
        Build mapping between params and their grad buffers.

        This method does the initial setup for the method above. This setup
        includes determining the shard ranges into the param_and_grad_buffer
        for each data-parallel (DP) rank. Each DP rank keeps range info for
        all other DP ranks, for the purpose of creating args for
        reduce-scatter and all-gather.
        """

        data_parallel_rank = torch.distributed.get_rank(param_and_grad_buffer.data_parallel_group)
        data_parallel_world_size = param_and_grad_buffer.data_parallel_group.size()

        bucket = param_and_grad_buffer.buckets[bucket_index]
        gbuf_size = bucket.grad_data.numel()
        assert (
            gbuf_size % data_parallel_world_size == 0
        ), f"Each bucket's buffer size should be divisible by {data_parallel_world_size}"
        max_gbuf_range_size = gbuf_size // data_parallel_world_size

        # All world ranges (i.e., across all data parallel ranks).
        gbuf_world_all_ranges = []
        for r in range(data_parallel_world_size):
            # Compute start of chunk in this bucket.
            gbuf_world_start = r * max_gbuf_range_size
            gbuf_world_end = min(gbuf_size, gbuf_world_start + max_gbuf_range_size)
            # Add bucket's offset in grad buffer.
            gbuf_world_range = Range(
                gbuf_world_start + bucket.offset, gbuf_world_end + bucket.offset
            )
            gbuf_world_all_ranges.append(gbuf_world_range)

        # Local DP's ranges.
        gbuf_world_range = gbuf_world_all_ranges[data_parallel_rank]

        # Get each param's ranges.
        param_range_map = cls._build_model_gbuf_param_range_map(
            param_and_grad_buffer.param_index_map, gbuf_world_range, bucket.offset
        )

        # Group into dict.
        data = {"param_map": param_range_map}

        return data

    @classmethod
    def _build_gbuf_range_map(cls, param_and_grad_buffer: _ParamAndGradBuffer):
        """
        Build mapping between params and their grad buffers. These mappings are
        partitioned according to data type.

        Iterate through all buckets of grad buffer to construct param ranges
        that this rank "owns" (the dp_rank'th shard of each bucket, where each
        shard is 1/dp_world_size of the bucket).

        Args:
            param_and_grad_buffer (_ParamAndGradBuffer): buffer to build mapping for.
        """
        return {
            (param_and_grad_buffer.param_dtype, param_and_grad_buffer.grad_dtype): [
                cls._build_model_gbuf_range(param_and_grad_buffer, bucket_index)
                for bucket_index in range(len(param_and_grad_buffer.buckets))
            ]
        }

    @classmethod
    def _build_model_param_gbuf_map(
        cls, gbuf_ranges: List[Dict]
    ) -> Dict[torch.nn.Parameter, Tuple]:
        """
        Create a reverse of the gbuf_ranges, for referencing in opposite direction.
        """
        param_gbuf_map = {}
        for gbuf_index, gbuf_range_map in enumerate(gbuf_ranges):
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_map.items():
                for bucket_index, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):
                    for param, _ in gbuf_range_map["param_map"].items():
                        assert param not in param_gbuf_map, (
                            "Param should not be in param_gbuf_map; each param only belongs "
                            "to a single bucket."
                        )
                        param_gbuf_map[param] = (gbuf_index, dtype, bucket_index)
        return param_gbuf_map

    @classmethod
    def _build_optimizer_group_ranges(cls, param_groups: List[Dict], gbuf_ranges: List[Dict]):
        """
        Create optimizer groups.

        Given the set of parameter shard ranges that are owned by the current
        data-parallel (DP) rank, gather the set of parameters that will be
        used (in the method below) to create the current DP's optimizer
        groups.
        """

        # Param group map.
        # World param group map.
        # - Store a mapping of <model_parameter:group_index> for all parameters
        #   across all DP ranks. This is necessary because it is our first
        #   cross reference between the DDP mappings and the optimizer group
        #   parameters. This mapping only for use in the next step of building
        #   the local mapping over this DP rank's parameters.
        world_param_group_map = cls._build_world_param_group_index_map(param_groups)

        # Optimizer group ranges & param-group mapping.
        # - Build a mapping from groups to their contained parameters, and also
        #   from parameters to their containing group index and order within
        #   the group. The group index and order are particularly important for
        #   saving and loading checkpoints.
        local_param_group_map = {}
        group_ranges = [{"params": []} for _ in param_groups]
        for gbuf_range_map in gbuf_ranges:
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_map.items():
                for gbuf_range_map in gbuf_range_map_for_all_buckets:
                    for param in gbuf_range_map["param_map"]:
                        if param not in world_param_group_map:
                            # This optimizer may be responsible for only a subset of parameters.
                            continue
                        group_index = world_param_group_map[param]
                        group_range = group_ranges[group_index]
                        group_range["params"].append(param)
                        local_param_group_map[param] = (group_index, len(group_range["params"]) - 1)

        # Squeeze zero-size group ranges.
        for group_index, group_range in enumerate(group_ranges):
            group_range["orig_group"] = param_groups[group_index]
            group_range["orig_group_idx"] = param_groups[group_index]

        return local_param_group_map, group_ranges

    @staticmethod
    def _build_world_param_group_index_map(
        param_groups: List[Dict],
    ) -> Dict[torch.nn.Parameter, int]:
        world_param_group_map = {}
        for group_index, group in enumerate(param_groups):
            for param in group["params"]:
                assert param.requires_grad
                world_param_group_map[param] = group_index
        return world_param_group_map

    @staticmethod
    def _get_packed_model_param_view(model_param: torch.nn.Parameter) -> torch.Tensor:
        packed_tensor = model_param.detach()
        if getattr(model_param, "muonpl_transposed_packed", False):
            packed_tensor = packed_tensor.transpose(0, 1)
        return packed_tensor

    @classmethod
    def _get_packed_model_grad_view(cls, model_param: torch.nn.Parameter) -> torch.Tensor:
        model_grad = model_param.main_grad
        if getattr(model_param, "muonpl_transposed_packed", False):
            model_grad = model_grad.transpose(0, 1)
        return model_grad

    @classmethod
    def _build_model_and_main_param_groups(
        cls,
        gbuf_ranges: List[Dict],
        param_gbuf_map: Dict[torch.nn.Parameter, Tuple],
        opt_group_ranges: List,
        config: OptimizerConfig,
        buffers: Optional[List[_ParamAndGradBuffer]] = None,
    ):
        """
        Create main parameter groups needed for the optimizer step.

        These groups encompass both: 1) groups used by this class, for
        reducing/gather, and 2) groups used by the inner optimizer for the
        parameter update. Given that the conceptual grad buffer partitioning
        (created in earlier method) doesn't respect parameter boundaries,
        the optimizer operates on shards of the model parameters, rather than
        the full parameters.
        """

        # Parameter groups:
        #   model_float16_groups: original float16 parameters
        #   model_fp32_groups: original fp32 parameters
        #   shard_float16_groups: shards of original float16 parameters
        #   shard_fp32_groups: shards of original fp32 parameters
        #   shard_fp32_from_float16_groups: fp32 copy of float16 parameters
        model_float16_groups = []
        model_fp32_groups = []
        shard_float16_groups = []
        shard_fp32_groups = []
        shard_fp32_from_float16_groups = []

        # Allocate (or slice) each group's param shard.
        for group_range in opt_group_ranges:

            # Params of this group.
            model_float16_params_this_group = []
            model_fp32_params_this_group = []
            shard_float16_params_this_group = []
            shard_fp32_params_this_group = []
            shard_fp32_from_float16_params_this_group = []
            model_float16_groups.append(model_float16_params_this_group)
            model_fp32_groups.append(model_fp32_params_this_group)
            shard_float16_groups.append(shard_float16_params_this_group)
            shard_fp32_groups.append(shard_fp32_params_this_group)
            shard_fp32_from_float16_groups.append(shard_fp32_from_float16_params_this_group)

            for model_param in group_range["params"]:

                assert model_param.requires_grad

                gbuf_index, dtype, bucket_index = param_gbuf_map[model_param]
                gbuf_range = gbuf_ranges[gbuf_index][dtype][bucket_index]
                param_range = gbuf_range["param_map"][model_param]["param"]

                # fp16, bf16 params.
                if model_param.type() in ['torch.cuda.HalfTensor', 'torch.cuda.BFloat16Tensor']:

                    # Generate sharded model param.
                    packed_model_param = cls._get_packed_model_param_view(model_param)
                    shard_model_param = packed_model_param.view(-1)[
                        param_range.start : param_range.end
                    ]
                    tensor_parallel.copy_tensor_model_parallel_attributes(
                        shard_model_param, model_param
                    )
                    if hasattr(model_param, 'shared'):
                        shard_model_param.shared = model_param.shared
                    if hasattr(model_param, 'muonpl_transposed_packed'):
                        shard_model_param.muonpl_transposed_packed = (
                            model_param.muonpl_transposed_packed
                        )
                        shard_model_param.muonpl_packed_shape = getattr(
                            model_param, 'muonpl_packed_shape', tuple(model_param.shape)
                        )

                    # Generate main param.
                    if not config.use_precision_aware_optimizer:
                        # If we use FP8 params to initialize FP32 main params (compared to using the
                        # bf16/fp16 params to initialize the main params), there will be a loss of
                        # precision at the beginning of training (this problem will not occur if the
                        # training is long enough or if the main params are loaded from a
                        # checkpoint).
                        if is_float8tensor(model_param) and hasattr(
                            model_param, 'get_high_precision_init_val'
                        ):
                            high_precision_init = model_param.get_high_precision_init_val()
                            if getattr(model_param, "muonpl_transposed_packed", False):
                                high_precision_init = high_precision_init.transpose(0, 1)
                            shard_main_param = (
                                high_precision_init
                                .view(-1)[param_range.start : param_range.end]
                                .clone()
                                .to(shard_model_param.device)
                                .float()
                            )
                            model_param.clear_high_precision_init_val()
                        else:
                            shard_main_param = shard_model_param.clone().float()

                        tensor_parallel.copy_tensor_model_parallel_attributes(
                            shard_main_param, model_param
                        )
                        if hasattr(model_param, 'shared'):
                            shard_main_param.shared = model_param.shared
                    else:
                        # When using precision-aware optimizer, main params are held by FusedAdam.
                        shard_main_param = None

                    # Store handle to main_param.
                    model_param.main_param = shard_main_param
                    model_param.main_param_sharded = True

                    # Add to group.
                    model_float16_params_this_group.append(model_param)
                    shard_float16_params_this_group.append(shard_model_param)
                    shard_fp32_from_float16_params_this_group.append(shard_main_param)

                # fp32 params.
                elif model_param.type() == 'torch.cuda.FloatTensor':
                    packed_model_param = cls._get_packed_model_param_view(model_param)
                    shard_model_param = packed_model_param.view(-1)[
                        param_range.start : param_range.end
                    ]
                    model_fp32_params_this_group.append(model_param)
                    shard_fp32_params_this_group.append(shard_model_param)
                    tensor_parallel.copy_tensor_model_parallel_attributes(
                        shard_model_param, model_param
                    )
                    if hasattr(model_param, 'shared'):
                        shard_model_param.shared = model_param.shared
                    if hasattr(model_param, 'muonpl_transposed_packed'):
                        shard_model_param.muonpl_transposed_packed = (
                            model_param.muonpl_transposed_packed
                        )
                        shard_model_param.muonpl_packed_shape = getattr(
                            model_param, 'muonpl_packed_shape', tuple(model_param.shape)
                        )

                else:
                    raise TypeError(
                        'Wrapped parameters must be one of '
                        'torch.cuda.FloatTensor,  '
                        'torch.cuda.HalfTensor, or '
                        'torch.cuda.BFloat16Tensor. '
                        'Received {}'.format(model_param.type())
                    )

            # Update optimizer's params.
            if not config.use_precision_aware_optimizer:
                group_range["orig_group"]["params"] = [
                    *shard_fp32_params_this_group,
                    *shard_fp32_from_float16_params_this_group,
                ]
            else:
                group_range["orig_group"]["params"] = [
                    *shard_fp32_params_this_group,
                    *shard_float16_params_this_group,
                ]

        return (
            model_float16_groups,
            model_fp32_groups,
            shard_float16_groups,
            shard_fp32_groups,
            shard_fp32_from_float16_groups,
        )

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        config: OptimizerConfig,
        grad_scaler: MegatronGradScaler,
        init_state_fn: Optional[Callable],
        model_chunks: List[MegatronModule],
        per_model_buffers: Dict[int, List[_ParamAndGradBuffer]],
        data_parallel_group: torch.distributed.ProcessGroup,
        data_parallel_group_gloo: Optional[torch.distributed.ProcessGroup],
        data_parallel_group_idx: int,
        distributed_optimizer_instance_id: int,
    ):
        """
        Distributed optimizer, for all data types (fp16, bf16, and fp32).

        The steps in this method create the core mapping between param and grad buffers,
        parameters, and parameter shard ranges, that is needed for converting between model
        param indexes and main parameter shard indexes. This method also updates the optimizer
        parameter groups with the newly created shards.

        Args:
            optimizer (torch.optim.Optimizer): base optimizer such as Adam or SGD.
            config (OptimizerConfig): configuration object for optimizer.
            grad_scaler (MegatronGradScaler): used for scaling gradients. Note that
                this can be None. This case happens when `bf16 = True` and we don't
                use any loss scale. Note that for `bf16 = True`, we can have
                a constant gradient scaler. Also for `bf16 = False`, we
                always require a grad scaler.
            init_state_fn (Callable, optional): function to initialize state in the optimizer.
            model_chunks (List[MegatronModule]): list of model chunks.
            per_model_buffers (Dict[int, List[_ParamAndGradBuffer]]): the implementation of the
                distributed optimizer is centered on using a contiguous buffer for
                communicating grads & params between the model state and the optimizer state.
                You can find a more detailed description in
                https://github.com/NVIDIA/Megatron-LM/blob/main/docs/source/distrib_optimizer.md.
            data_parallel_group (torch.distributed.ProcessGroup): data-parallel group to use to
                all-gather params after optimizer.step().
            data_parallel_group_gloo (torch.distributed.ProcessGroup): gloo data-parallel group
                (used in checkpoint loading and saving).
            data_parallel_group_idx (int): index in data-parallel group (used by
                distributed checkpointing logic).
            distributed_optimizer_instance_id (int): index of the Distributed Optimizer instance.
        """

        if has_config_logger_enabled(config):
            log_config_to_disk(config, locals(), prefix=type(self).__name__)

        super().__init__(optimizer, config, grad_scaler, init_state_fn)
        self.model_chunks = model_chunks
        self.ddp_config = self.model_chunks[0].ddp_config
        for model_chunk in self.model_chunks:
            assert self.ddp_config == model_chunk.ddp_config
        self.distributed_optimizer_instance_id = distributed_optimizer_instance_id

        if optimizer is not None and not (
            isinstance(optimizer, (Adam, HybridDeviceOptimizer))
            or hasattr(optimizer, "state_keys")
        ):
            raise AssertionError(
                "Only Adam, HybridDeviceOptimizer, or optimizers that define "
                "`state_keys` are supported (checkpointing requirement)."
            )

        # when freezing sub-models we have no real optimizer
        # but still need a stub DistributedOptimizer class
        if optimizer is None:
            self.is_stub_optimizer = True
            return

        self.is_stub_optimizer = False
        if self.ddp_config.use_custom_fsdp:
            return

        # Model grad buffer ranges.
        assert per_model_buffers is not None, "per_model_buffers must be provided"
        self.buffers = list(itertools.chain(*per_model_buffers.values()))
        self.per_model_buffers = per_model_buffers
        self.world_model_param_group_index_map = self._build_world_param_group_index_map(
            self.optimizer.param_groups
        )
        self.data_parallel_group = data_parallel_group
        self.data_parallel_group_gloo = data_parallel_group_gloo
        self.data_parallel_group_idx = data_parallel_group_idx

        self.gbuf_idx_to_model_idx_map = {}
        gbuf_idx = 0
        for model_idx, buffers in self.per_model_buffers.items():
            for _ in buffers:
                self.gbuf_idx_to_model_idx_map[gbuf_idx] = model_idx
                gbuf_idx += 1

        self.per_model_bucket_groups = {}
        for model_idx, buffers in self.per_model_buffers.items():
            self.per_model_bucket_groups[model_idx] = partition_buckets(buffers)

        self.gbuf_ranges = []
        self.per_bucket_numel = []
        self.per_bucket_numel_unpadded = []
        for buffer in self.buffers:

            self.per_bucket_numel.append(
                {
                    (buffer.param_dtype, buffer.grad_dtype): [
                        bucket.grad_data.numel() for bucket in buffer.buckets
                    ]
                }
            )
            self.per_bucket_numel_unpadded.append(
                {
                    (buffer.param_dtype, buffer.grad_dtype): [
                        bucket.numel_unpadded for bucket in buffer.buckets
                    ]
                }
            )
            self.gbuf_ranges.append(self._build_gbuf_range_map(buffer))
        self.model_param_gbuf_map = self._build_model_param_gbuf_map(self.gbuf_ranges)

        # Add main_param field to each parameter. We will use this fp32 copy to compute
        # the param norm.
        # For parameters with optimizer state on this rank, None will be overwritten by
        # the corresponding sharded main_param tensor.
        for param_group in self.optimizer.param_groups:
            # For all the parameters in this group.
            for param in param_group['params']:
                if param.requires_grad:
                    # fp32 copy only needed for 16-bit parameters.
                    if param.type() in ['torch.cuda.HalfTensor', 'torch.cuda.BFloat16Tensor']:
                        param.main_param = None
                        param.main_param_sharded = True

        # Optimizer ranges.
        (self.model_param_group_index_map, self.opt_group_ranges) = (
            self._build_optimizer_group_ranges(self.optimizer.param_groups, self.gbuf_ranges)
        )

        # Allocate main param shards.
        (
            self.model_float16_groups,
            self.model_fp32_groups,
            self.shard_float16_groups,
            self.shard_fp32_groups,
            self.shard_fp32_from_float16_groups,
        ) = self._build_model_and_main_param_groups(
            self.gbuf_ranges, self.model_param_gbuf_map, self.opt_group_ranges, config, self.buffers
        )

        if isinstance(self.optimizer, HybridDeviceOptimizer):
            self.optimizer = HybridDeviceOptimizer(
                params=[g["orig_group"] for g in self.opt_group_ranges], **self.optimizer.defaults
            )
        else:
            self.optimizer.param_groups = [g["orig_group"] for g in self.opt_group_ranges]
            self.optimizer.load_state_dict(self.optimizer.state_dict())

    def _get_model_param_range_map(self, param: torch.nn.Parameter):
        """
        Given a model param, get the index sub-range of the param that this
        data-parallel rank owns.
        """
        gbuf_index, dtype, bucket_index = self.model_param_gbuf_map[param]
        gbuf_range_map = self.gbuf_ranges[gbuf_index][dtype][bucket_index]
        param_range_map = gbuf_range_map["param_map"][param]
        return param_range_map

    def _get_world_group_for_model_param(self, model_param: torch.nn.Parameter) -> Dict:
        group_index = self.world_model_param_group_index_map[model_param]
        return self.optimizer.param_groups[group_index]

    def _get_optimizer_state_keys(self) -> List[str]:
        """Return optimizer state keys to be checkpointed for each param shard."""
        if hasattr(self.optimizer, "state_keys"):
            return list(self.optimizer.state_keys)
        return ["exp_avg", "exp_avg_sq"]

    @staticmethod
    def _extract_common_step(state_entries) -> Optional[float]:
        steps = []
        for state in state_entries:
            if not isinstance(state, dict) or "step" not in state:
                continue
            step = state["step"]
            if torch.is_tensor(step):
                assert step.numel() == 1, f"Expected scalar step tensor, got {step.shape}"
                step = step.item()
            steps.append(float(step))
        if not steps:
            return None
        first_step = steps[0]
        assert all(step == first_step for step in steps), f"steps: {steps}"
        if first_step.is_integer():
            return int(first_step)
        return first_step

    @classmethod
    def _extract_common_step_from_param_groups(cls, param_groups: List[Dict]) -> Optional[float]:
        return cls._extract_common_step(param_groups)

    @classmethod
    def _extract_common_step_from_optimizer_state(cls, inner_state_dict: Dict) -> Optional[float]:
        return cls._extract_common_step(inner_state_dict["state"].values())

    @staticmethod
    def _make_step_tensor(step: float) -> torch.Tensor:
        return torch.tensor(step, dtype=torch.float32, device="cpu")

    def _param_in_optimizer(self, model_param: torch.nn.Parameter) -> bool:
        """Return True if this optimizer instance owns the model_param."""
        return model_param in self.model_param_group_index_map

    def get_grad_stats_parallel_group(self) -> torch.distributed.ProcessGroup:
        """
        With the distributed optimizer, gradient statistics (num_zeros & norm) are reduced over
        all ranks (versus only the model-parallel ranks with the non-distributed optimizer).
        """
        return None

    def state_dict(self):
        """
        The state dict contains all non-DP-rank-dependent (i.e., non-parameter-
        related) optimizer variables. The returned state dict can be stored in
        the standard model/RNG checkpoint file. The parameter and dependent
        optimizer state (e.g., exp_avg, exp_avg_sq) are stored in a separate
        checkpoint file by calling 'save_parameter_state()'.
        """

        inner_state_dict = self.optimizer.state_dict()
        state_dict = {}

        # Extract 'step' when the inner optimizer stores it in per-parameter state.
        step = None
        if not HAVE_APEX_OR_TE:
            step = self._extract_common_step_from_optimizer_state(inner_state_dict)
            assert step is not None
        elif isinstance(self.optimizer, HybridDeviceOptimizer):
            step = None
            for optimizer in self.optimizer.sub_optimizers:
                if isinstance(optimizer, torch.optim.AdamW):
                    if len(optimizer.state) == 0:
                        continue
                    steps = list(set([s["step"].item() for s in optimizer.state.values()]))
                    assert len(steps) == 1, f"steps: {optimizer.state}"
                    step = steps[0]
                    break
        elif hasattr(self.optimizer, "state_keys"):
            step = self._extract_common_step_from_optimizer_state(inner_state_dict)

        # Optimizer state (do not store parameter state here).
        state_dict['optimizer'] = {k: v for k, v in inner_state_dict.items() if k != "state"}
        for param_group in state_dict["optimizer"]["param_groups"]:
            del param_group["params"]
            if not HAVE_APEX_OR_TE:
                # Native PyTorch param group requires step (i.e., iteration).
                param_group["step"] = step
            elif hasattr(self.optimizer, "state_keys") and step is not None:
                param_group["step"] = step
            elif isinstance(self.optimizer, HybridDeviceOptimizer) and step is not None:
                param_group["step"] = int(step)

        # Grad scaler state.
        if self.grad_scaler:
            state_dict['grad_scaler'] = self.grad_scaler.state_dict()

        return state_dict

    def load_state_dict(self, state_dict):
        """Load the state dict.

        As detailed in state_dict(), the state dict contains all non-
        parameter-related variables. This method is notably longer than
        state_dict(), because the Torch optimizers state has yet to be
        allocated at this point, and so we must do a cross referencing between
        the optimizers state (and the ordering it expects for parameter state)
        and this DP rank's shards. The optimizer at this point does not contain
        any tensor dimension information, so we must get these dimensions from
        the DP shards mapped during DistributedOptimizer.__init__().

        The tensor parameter state is loaded via load_parameter_state(), and
        so this method also must populate the loaded state dict with dummy
        tensor data (i.e., via torch.empty() below). This will be overwritten
        during load_parameter_state().

        ** Note: Torch optimizer's state structure. **
        The Torch optimizer stores its state in two levels. The top level is a
        list of groups, where each group contains a list of integer indexes
        (corresponding to parameters) that index into a master parameter list
        that is shared by all groups. As such, three values are necessary for
        maintaining this ordering:

        - group_index : The group to which a parameter belongs.
        - group_order : The index of a parameter within its group.
        - state_order : The index of a parameter within the shared parameter
            list.
        """
        if len(self.optimizer.state) == 0:
            if isinstance(self.optimizer, HybridDeviceOptimizer):
                self.optimizer.dummy_step()
            elif self.ddp_config.use_custom_fsdp:
                # Initializes optimizer states with dummy values.

                # This step is necessary to ensure that the optimizer's states are
                # initialized correctly. These dummy states will be replaced in-place
                # during the loading of distributed checkpoints.
                for group in self.optimizer.param_groups:
                    for param in group["params"]:
                        if param.numel() == 0:
                            # Avoid FusedAdam errors on empty tensor input.
                            continue
                        param.grad = torch.randn_like(param)
                self.optimizer.step()
                self.optimizer.zero_grad()

        # Get the Torch optimizer's state dict.
        # - This 'inner' optimizer at this point is unallocated, and only
        #   contains an integer ordering of parameters within each group, and
        #   the ordering of parameters within its flattened parameter state
        #   list.
        inner_state_dict = self.optimizer.state_dict()
        state_dict_param_groups = [
            {**group, "params": list(inner_state_dict["param_groups"][idx]["params"])}
            for idx, group in enumerate(state_dict["optimizer"]["param_groups"])
        ]

        # Allocate or retrieve optimizer state (i.e., tensors).
        if len(self.optimizer.state) == 0:
            # Allocate empty optimizer state if not previously initialized.
            # - If len(self.optimizer.state) == 0, this means that the optimizer
            #   state has not been previously initialized. Once it has been
            #   initialized, we skip this code block to avoid reallocating
            #   empty tensors (i.e., torch.empty), which in turn reduces memory
            #   fragmentation.
            # - Real data is overwritten during load_parameter_state().
            state_dict_state = []
            state_keys = self._get_optimizer_state_keys()
            for gbuf_range_maps in self.gbuf_ranges:
                for gbuf_range_map_for_all_buckets in gbuf_range_maps.values():
                    for gbuf_range_map in gbuf_range_map_for_all_buckets:
                        for model_param, param_range_map in gbuf_range_map["param_map"].items():
                            if not self._param_in_optimizer(model_param):
                                continue

                            # Get parameter ordering information (see method docstring
                            # for details).
                            group_index, group_order = self.model_param_group_index_map[model_param]
                            state_order = inner_state_dict["param_groups"][group_index]["params"][
                                group_order
                            ]

                            # Allocate dummy tensors.
                            numel = len(param_range_map["gbuf_world"])
                            init_shard = lambda: torch.empty(
                                (numel,), dtype=torch.float32, device=torch.cuda.current_device()
                            )

                            tensors = {key: init_shard() for key in state_keys}
                            if self.config.use_precision_aware_optimizer:
                                tensors["master_param"] = init_shard()
                            state_dict_state.append((state_order, tensors))

            # Sort by state order (see method docstring for details).
            state_dict_state.sort(key=lambda s: s[0])
            state_dict_state = {s[0]: s[1] for s in state_dict_state}

        else:
            # Retrieve existing optimizer state.
            state_dict_state = inner_state_dict["state"]

        # Restore 'step' when the inner optimizer stores it in per-parameter state.
        if not HAVE_APEX_OR_TE:
            step = self._extract_common_step_from_param_groups(state_dict["optimizer"]["param_groups"])
            assert step is not None
            step = self._make_step_tensor(step)

            for s in state_dict_state.values():
                # Native PyTorch state dict requires step (i.e., iteration).
                s["step"] = step.detach().clone()
        elif isinstance(self.optimizer, HybridDeviceOptimizer):
            # Handle Torch AdamW special case, which, unlike FusedAdam, Torch AdamW
            # has an extra optimizer state “step”.
            steps = list(
                set([g["step"] for g in state_dict["optimizer"]["param_groups"] if "step" in g])
            )
            if len(steps) != 0:
                assert len(steps) == 1, f"steps: {steps}"
                step = torch.tensor(steps[0], dtype=torch.float32, device="cpu")
                for v in self.optimizer.state.values():
                    v["step"] = step.detach().clone()
        elif hasattr(self.optimizer, "state_keys"):
            step = self._extract_common_step_from_param_groups(state_dict["optimizer"]["param_groups"])
            if step is not None:
                step = self._make_step_tensor(step)
                for s in state_dict_state.values():
                    s["step"] = step.detach().clone()

        # Optimizer.
        self.optimizer.load_state_dict(
            {"state": state_dict_state, "param_groups": state_dict_param_groups}
        )

        # Grad scaler.
        if 'grad_scaler' not in state_dict:
            if self.config.fp16:
                logger.info(
                    '***WARNING*** found an old checkpoint, will not ' 'load grad scaler ...'
                )
        else:
            if self.grad_scaler:
                self.grad_scaler.load_state_dict(state_dict['grad_scaler'])
            else:
                logger.info(
                    '***WARNING*** fould the grad scaler in the '
                    'checkpoint but it is None in the class. '
                    'Skipping loading grad scaler ...'
                )

        if 'param_state' in state_dict:
            assert 'param_state_sharding_type' in state_dict, state_dict.keys()
            param_state = state_dict['param_state']
            sharding_type = state_dict['param_state_sharding_type']
            if self.ddp_config.use_custom_fsdp:
                assert (
                    sharding_type == "fully_sharded_model_space"
                ), "Only fully sharded model space is supported"
            logger.info(f'Loading distributed optimizer sharded state of type {sharding_type}')
            if sharding_type == 'dp_zero_gather_scatter':
                self.load_parameter_state_from_dp_zero(param_state)
            elif sharding_type == 'fully_sharded_bucket_space':
                self.load_parameter_state_from_fs_bucket_space(param_state)
            elif sharding_type == 'fully_sharded_model_space':
                self.load_parameter_state_from_fs_model_space(param_state)
            else:
                raise NotImplementedError(f'Unknown sharding_type: {sharding_type}')

    def _get_main_param_and_optimizer_states(self, model_param):
        """Return a dict containing the main param and optimizer states corresponding to the input
        model_param.

        The structure of the returned dict:
        tensors = {
            "param": torch.Tensor
            "exp_avg": torch.Tensor
            "exp_avg_sq": torch.Tensor
        }
        """
        if self.ddp_config.use_custom_fsdp:
            for model_chunk in self.model_chunks:
                pg_buffer = model_chunk.param_and_grad_buffer
                if model_param not in pg_buffer.param_to_name:
                    continue
                param_name = pg_buffer.param_to_name[model_param]
                main_param = dict(pg_buffer.optimizer_named_parameters)[param_name]
            assert param_name is not None, f"Not found main_param"

            return {"param": main_param, **self.optimizer.state[main_param]}

        group_index, group_order = self.model_param_group_index_map[model_param]
        state_keys = self._get_optimizer_state_keys()
        if self.config.use_precision_aware_optimizer:
            sharded_model_param = self.optimizer.param_groups[group_index]["params"][group_order]
            tensors = {}
            for k in self.optimizer.state[sharded_model_param]:
                if k != "master_param" and k not in state_keys:
                    continue
                if isinstance(self.optimizer, HybridDeviceOptimizer):
                    tensors[k] = self.optimizer.state[sharded_model_param][k]
                    continue

                tensors[k] = self.optimizer.get_unscaled_state(sharded_model_param, k)
            tensors["param"] = tensors.pop("master_param")
        else:
            main_param = self.optimizer.param_groups[group_index]["params"][group_order]
            optim_state = self.optimizer.state[main_param]
            tensors = {"param": main_param}
            for key in state_keys:
                if key not in optim_state:
                    optim_state[key] = torch.zeros_like(
                        main_param, memory_format=torch.contiguous_format
                    )
                tensors[key] = optim_state[key]
        return tensors

    def _set_main_param_and_optimizer_states(self, model_param, tensors):
        """Set the main param and optimizer states corresponding to the input model_param.

        The structure of the input `tensors`:
        tensors = {
            "param": torch.Tensor
            "exp_avg": torch.Tensor
            "exp_avg_sq": torch.Tensor
        }
        """
        if self.ddp_config.use_custom_fsdp:
            for model_chunk in self.model_chunks:
                pg_buffer = model_chunk.param_and_grad_buffer
                if model_param not in pg_buffer.param_to_name:
                    continue
                param_name = pg_buffer.param_to_name[model_param]
                main_param = dict(pg_buffer.optimizer_named_parameters)[param_name]
            assert param_name is not None, f"Not found parameter"

            for key in tensors:
                if key == "param":
                    main_param.copy_(tensors[key])
                else:
                    self.optimizer.state[main_param][key] = tensors[key]
            return

        group_index, group_order = self.model_param_group_index_map[model_param]
        state_keys = self._get_optimizer_state_keys()
        if self.config.use_precision_aware_optimizer:
            sharded_model_param = self.optimizer.param_groups[group_index]["params"][group_order]
            for k, v in tensors.items():
                if isinstance(self.optimizer, HybridDeviceOptimizer):
                    if k == "param":
                        k = "master_param"
                    self.optimizer.state[sharded_model_param][k] = v
                    continue

                if k == "param":
                    self.optimizer.set_scaled_state(sharded_model_param, "master_param", v)
                else:
                    self.optimizer.set_scaled_state(sharded_model_param, k, v)
        else:
            main_param = self.optimizer.param_groups[group_index]["params"][group_order]
            optim_state = self.optimizer.state[main_param]
            for key in state_keys:
                if key not in optim_state:
                    optim_state[key] = torch.zeros_like(
                        main_param, memory_format=torch.contiguous_format
                    )
            dst_tensors = {"param": main_param, **{k: optim_state[k] for k in state_keys}}
            for key in dst_tensors:
                dst_tensors[key].copy_(tensors[key])

    def get_parameter_state_fs_bucket_space(self):
        """Get internal representation of parameter state without any copies and modifications.

        This is referred to as "fully sharded bucket space" because the optimizer state is
        fully sharded (e.g. no gather involved) and bucket-centric (the state
        follows the internal structure of the Distributed Optimizer buckets)
        as opposed to model-centric (typical structure of PyT optimizers)
        """
        state = {
            "per_bucket_numel": self.per_bucket_numel,
            "per_bucket_numel_unpadded": self.per_bucket_numel_unpadded,
        }
        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):

            # Iterate grad buffers (by data type).
            dtype_state = {}
            assert len(gbuf_range_maps) == 1, "single dtype supported, for now."
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_maps.items():
                buckets_state = []
                for bucket_idx, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):
                    bucket_state = []
                    for model_param, param_range_map in gbuf_range_map["param_map"].items():
                        if not self._param_in_optimizer(model_param):
                            continue
                        tensors = self._get_main_param_and_optimizer_states(model_param)
                        tensors.update(
                            {
                                "gbuf_local_start": param_range_map["gbuf_local"].start,
                                "gbuf_local_end": param_range_map["gbuf_local"].end,
                            }
                        )
                        bucket_state.append(tensors)
                    buckets_state.append(bucket_state)
                dtype_state[dtype] = buckets_state
            state[gbuf_idx] = dtype_state
        return state

    def get_parameter_state_dp_zero(self):
        """Get parameter state (i.e., parameter & optimizer tensors).

        This method performs two steps:
        - For each DP rank, copy param & optimizer shards to contiguous CPU
          buffers (e.g., one buffer each for main_param, exp_avg, and
          exp_avg_sq).
        - Gather contiguous buffers on DP rank 0 and concatenate to world
          buffers.
        """
        if self.ddp_config.use_custom_fsdp:
            state = {"buckets_coalesced": True}
            for model_chunk in self.model_chunks:
                pg_buffer = model_chunk.param_and_grad_buffer
                for group_id, group in enumerate(pg_buffer.parameter_groups):
                    this_group_state = {}
                    mbuf = group.master_weight_buffer
                    for item_id, _ in enumerate(group.params):
                        main_param = mbuf.get_item(item_id)
                        optim_state = self.optimizer.state[main_param]
                        object_list = [None] * mbuf.dp_world_size
                        torch.distributed.all_gather_object(
                            object_list, optim_state, group=mbuf.data_parallel_group
                        )

                        for rank, obj in enumerate(object_list):
                            for name, value in obj.items():
                                assert torch.is_tensor(value), f"Expected tensor, got {type(value)}"
                                this_group_state.setdefault(name, []).append(value)

                        for name, values in this_group_state.items():
                            this_group_state[name] = torch.cat(values).cpu()

                    state[f"group_{group_id}"] = this_group_state

            return state

        # Data parallelism variables.
        assert self.data_parallel_group_gloo is not None
        data_parallel_world_size = self.data_parallel_group_gloo.size()
        data_parallel_rank = torch.distributed.get_rank(self.data_parallel_group_gloo)
        data_parallel_group_gloo = self.data_parallel_group_gloo
        data_parallel_global_ranks = torch.distributed.get_process_group_ranks(
            self.data_parallel_group_gloo
        )
        state_keys = self._get_optimizer_state_keys()

        state_keys = self._get_optimizer_state_keys()
        # Collect param states.
        state = {"buckets_coalesced": True}
        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):

            # Iterate grad buffers (by data type).
            dtype_state = {}
            assert len(gbuf_range_maps) == 1, "single dtype supported, for now."
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_maps.items():
                buffer_numel_unpadded = self.buffers[gbuf_idx].numel_unpadded
                # Create coalesced tensors for all state related to parameters in this buffer.
                world_tensors = {}
                if data_parallel_rank == 0:
                    world_tensors = {
                        key: torch.zeros(
                            (buffer_numel_unpadded,), dtype=torch.float32, device="cpu"
                        )
                        for key in (["param"] + state_keys)
                    }
                    world_tensors["numel_unpadded"] = buffer_numel_unpadded
                offset_in_world_tensors = 0
                for bucket_idx, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):

                    # Compute local DP contiguous shard's size.
                    gbuf_world_numel = self.buffers[gbuf_idx].buckets[bucket_idx].grad_data.numel()
                    assert gbuf_world_numel % data_parallel_world_size == 0
                    gbuf_local_numel = gbuf_world_numel // data_parallel_world_size

                    gbuf_world_numel_unpadded = (
                        self.buffers[gbuf_idx].buckets[bucket_idx].numel_unpadded
                    )
                    assert gbuf_world_numel_unpadded <= gbuf_world_numel

                    local_shards = {
                        key: torch.zeros((gbuf_local_numel,), dtype=torch.float32, device="cpu")
                        for key in (["param"] + state_keys)
                    }

                    # Build contiguous DP rank shards (for param + optim states).
                    for model_param, param_range_map in gbuf_range_map["param_map"].items():
                        if not self._param_in_optimizer(model_param):
                            continue
                        tensors = self._get_main_param_and_optimizer_states(model_param)

                        # Copy states into contiguous shard.
                        gbuf_local_start = param_range_map["gbuf_local"].start
                        gbuf_local_end = param_range_map["gbuf_local"].end
                        for key in local_shards:
                            local_shards[key][gbuf_local_start:gbuf_local_end].data.copy_(
                                tensors[key].detach().cpu()
                            )

                    # Gather contiguous shards on DP rank 0.
                    for key, send_tensor in local_shards.items():

                        # Gather tensor list.
                        if data_parallel_rank == 0:
                            recv_tensors = [
                                torch.zeros((gbuf_local_numel,), dtype=torch.float32, device="cpu")
                                for _ in range(data_parallel_world_size)
                            ]
                        else:
                            recv_tensors = None

                        # Gather.
                        torch.distributed.gather(
                            send_tensor,
                            recv_tensors,
                            data_parallel_global_ranks[0],
                            data_parallel_group_gloo,
                        )

                        # Concatenate.
                        if data_parallel_rank == 0:
                            recv_tensors_concatenated = torch.cat(recv_tensors)
                            # Copy this bucket's collected all-gather tensors into the right place
                            # in the tensor for the buffer. The tensor for the buffer gets rid of
                            # the padding between buckets.
                            start = offset_in_world_tensors
                            end = offset_in_world_tensors + gbuf_world_numel_unpadded
                            world_tensors[key][start:end].copy_(
                                recv_tensors_concatenated[:gbuf_world_numel_unpadded]
                            )

                    offset_in_world_tensors += gbuf_world_numel_unpadded

                # Collect world state.
                dtype_state[dtype] = world_tensors
            state[gbuf_idx] = dtype_state

        return state

    def save_parameter_state(self, filename: str):
        """Save the distributed parameter state on DP rank 0.

        Args:
            filename (str): path to save parameter state to.
        """

        state_dict = self.get_parameter_state_dp_zero()
        if torch.distributed.get_rank(self.data_parallel_group) == 0:
            torch.save(state_dict, filename)

    def sharded_state_dict(
        self,
        model_sharded_state_dict: ShardedStateDict,
        is_loading: bool = False,
        sharding_type: str = 'fully_sharded_model_space',
    ):
        """
        Chooses between 3 param state sharding implementations as requested by `sharding_type`.

        Regular state dict parameters are saved on DP rank 0 and loaded on all ranks.
        """
        if not is_loading and sharding_type == 'fully_sharded_bucket_space':
            logger.warning(
                '`fully_sharded_bucket_space` sharding for DistributedOptimizer'
                ' checkpoint is deprecated and will be removed in the future.'
                ' Please switch to `full_sharded_model_space`.'
            )

        if self.ddp_config.use_custom_fsdp:
            assert sharding_type == 'fully_sharded_model_space', (
                f'For FSDP, only `fully_sharded_model_space` is supported. ' f'Got: {sharding_type}'
            )

        state_dict = self.state_dict()
        if sharding_type != 'fully_sharded_model_space':
            # State dict differs between different model parallel groups
            state_dict = {
                k: ShardedObject(
                    f'optimizer.distributed.dp_group_idx_{self.data_parallel_group_idx}.{k}',
                    v,
                    (1,),
                    (0,),
                    replica_id=torch.distributed.get_rank(self.data_parallel_group),
                )
                for k, v in state_dict.items()
            }

        if is_loading:
            # Call the distributed optimizer's specialized load_state_dict(),
            # which conditionally skips re-allocating the optimizer's state if
            # already initialized, which in turn reduces memory fragmentation.
            self.load_state_dict(self.state_dict())
        if sharding_type == 'fully_sharded_bucket_space':
            param_state = self.sharded_param_state_fs_bucket_space(
                model_sharded_state_dict, is_loading
            )

        elif sharding_type == 'dp_zero_gather_scatter':
            param_state = self.sharded_param_state_dp_zero(model_sharded_state_dict, is_loading)
        elif sharding_type == 'fully_sharded_model_space':
            param_state = self.sharded_param_state_fs_model_space(
                model_sharded_state_dict, is_loading
            )
        else:
            raise NotImplementedError(f'Unknown sharding_type: {sharding_type}')

        state_dict['param_state'] = param_state
        state_dict['param_state_sharding_type'] = sharding_type
        return state_dict

    def sharded_param_state_dp_zero(
        self, model_sharded_state_dict: ShardedStateDict, is_loading: bool = False
    ):
        """Naive implementation which reuses gather/scatter from the legacy ckpt format.

        During saving, gathers the parameters state on DP rank 0 and saves a ShardedObject
        with fixed TPxPP structure. During loading, loads the saved data on DP rank 0
        (None on other ranks). Relies on the parameters scatter done in load_state_dict.
        """
        if is_loading:
            param_state_data = None
        else:
            if self.distributed_optimizer_instance_id == 0:
                # Gather on rank 0
                param_state_data = self.get_parameter_state_dp_zero()

        if (
            torch.distributed.get_rank(self.data_parallel_group) == 0
            and self.distributed_optimizer_instance_id == 0
        ):
            # Fixed TPxPP. Save on DP rank 0 only
            param_state = ShardedObject(
                f'optimizer.distributed.dp_group_idx_{self.data_parallel_group_idx}.param_state',
                param_state_data,  # pylint: disable=E0606
                (1,),
                (0,),
            )
        else:
            # DP ranks > 0 don't save. During loading, the param_state needs to be None.
            param_state = LocalNonpersistentObject(None)

        return param_state

    def sharded_param_state_fs_bucket_space(
        self, model_sharded_state_dict: ShardedStateDict, is_loading: bool = False
    ):
        """Sharded state dict where each noncontiguous buffer is a separate ShardedTensor.

        Results in fully parallel save and load without any inter-process
        communication or intermediate buffers/copies.
        """
        data_parallel_rank = torch.distributed.get_rank(self.data_parallel_group)
        data_parallel_world_size = torch.distributed.get_world_size(self.data_parallel_group)

        state = self.get_parameter_state_fs_bucket_space()
        # per_bucket_numel metadata is saved separately for each TPxPP domain.
        for per_bucket_key in ('per_bucket_numel', 'per_bucket_numel_unpadded'):
            key = (
                f'optimizer.distributed.dp_group_idx_{self.data_parallel_group_idx}'
                f'.{per_bucket_key}'
            )
            state[per_bucket_key] = ShardedObject(
                key, state[per_bucket_key], (1,), (0,), replica_id=data_parallel_rank
            )

        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
            for dtype, gbuf_range_map_for_all_buckets in state[gbuf_idx].items():
                for bucket_idx, bucket_state in enumerate(gbuf_range_map_for_all_buckets):
                    # Compute local DP contiguous shard's size.
                    gbuf_world_numel = self.buffers[gbuf_idx].buckets[bucket_idx].grad_data.numel()
                    assert gbuf_world_numel % data_parallel_world_size == 0
                    gbuf_local_numel = gbuf_world_numel // data_parallel_world_size
                    state_keys = self._get_optimizer_state_keys()

                    sharded_bucket_key = (
                        f'optimizer.distributed.dp_group_idx_{self.data_parallel_group_idx}'
                        f'.gbuf_idx_{gbuf_idx}.dtype_{dtype}.bucket_idx_{bucket_idx}'
                    )

                    # The global ckpt tensors must be fully covered.
                    # We add extra empty padding if necessary.
                    if not bucket_state:
                        pad_tensors = {
                            key: torch.empty(
                                gbuf_local_numel,
                                dtype=torch.float32,
                                device=self.buffers[gbuf_idx].buckets[bucket_idx].grad_data.device,
                            )
                            for key in (["param"] + state_keys)
                        }
                        bucket_state.append(
                            {
                                **pad_tensors,
                                'gbuf_local_start': 0,
                                'gbuf_local_end': gbuf_local_numel,
                                'padding': True,
                            }
                        )

                    # Insert padding between parameter tensors to ensure full coverage as needed.
                    if bucket_state[0]['gbuf_local_start'] != 0:
                        pad_tensors = {
                            k: torch.empty(
                                bucket_state[0]['gbuf_local_start'],
                                dtype=v.dtype,
                                device=v.device,
                            )
                            for k, v in bucket_state[0].items()
                            if isinstance(v, torch.Tensor)
                        }
                        bucket_state.insert(
                            0,
                            {
                                **pad_tensors,
                                'gbuf_local_start': 0,
                                'gbuf_local_end': bucket_state[0]['gbuf_local_start'],
                                'padding': True,
                            },
                        )
                    all_pad_tensors = {}
                    for i in range(len(bucket_state) - 1):
                        next_param_start = bucket_state[i + 1]['gbuf_local_start']
                        cur_param_end = bucket_state[i]['gbuf_local_end']
                        if next_param_start != cur_param_end:
                            pad_tensors = {
                                k: torch.empty(
                                    next_param_start - cur_param_end, dtype=v.dtype, device=v.device
                                )
                                for k, v in bucket_state[i].items()
                                if isinstance(v, torch.Tensor)
                            }
                            all_pad_tensors[i + 1] = {
                                **pad_tensors,
                                'gbuf_local_start': cur_param_end,
                                'gbuf_local_end': next_param_start,
                                'padding': True,
                            }

                    # Insert from end so that insertion positions are still correct.
                    indices_to_insert = sorted(list(all_pad_tensors.keys()))
                    for index_to_insert in reversed(indices_to_insert):
                        bucket_state.insert(index_to_insert, all_pad_tensors[index_to_insert])

                    if bucket_state[-1]['gbuf_local_end'] != gbuf_local_numel:
                        pad_tensors = {
                            k: torch.empty(
                                gbuf_local_numel - bucket_state[-1]['gbuf_local_end'],
                                dtype=v.dtype,
                                device=v.device,
                            )
                            for k, v in bucket_state[-1].items()
                            if isinstance(v, torch.Tensor)
                        }
                        bucket_state.append(
                            {
                                **pad_tensors,
                                'gbuf_local_start': bucket_state[-1]['gbuf_local_end'],
                                'gbuf_local_end': gbuf_local_numel,
                                'padding': True,
                            }
                        )

                    # Each tensor is mapped to a slice (`flattened_range`)
                    # of a DP-local shard of size `gbuf_local_numel`.
                    for bucket_params_idx in range(len(bucket_state)):
                        tensors = bucket_state[bucket_params_idx]
                        gbuf_local_start = tensors.pop('gbuf_local_start')
                        gbuf_local_end = tensors.pop('gbuf_local_end')
                        if 'padding' not in tensors:
                            tensors['padding'] = False

                        for key in tensors:
                            if key == 'padding':
                                tensors[key] = LocalNonpersistentObject(tensors[key])
                                continue
                            assert tensors[key].shape == (gbuf_local_end - gbuf_local_start,), (
                                tensors[key].shape,
                                gbuf_local_start,
                                gbuf_local_end,
                            )

                            tensors[key] = ShardedTensor(
                                f'{sharded_bucket_key}.{key}',
                                tensors[key],
                                tensors[key].dtype,
                                (gbuf_local_numel,),
                                (data_parallel_world_size * gbuf_local_numel,),
                                (data_parallel_rank * gbuf_local_numel,),
                                axis_fragmentations=(data_parallel_world_size,),
                                flattened_range=slice(gbuf_local_start, gbuf_local_end),
                                allow_shape_mismatch=True,
                            )
        return state

    def sharded_param_state_fs_model_space(
        self, model_sharded_state_dict: ShardedStateDict, is_loading: bool = False
    ):
        """Sharded state dict where each buffer is mapped to corresponding model param.

        In this approach the optimizer state tensors are directly related to model parameters
        by linking them with metadata from `model_sharded_state_dict`.
        This will allow changing TP and PP while using DistOpt (as with other optimizers).
        """

        param_to_sharded_metadata = {}
        model_sharded_state_dict, _ = extract_sharded_tensors_and_factories(
            model_sharded_state_dict
        )
        for sh_base in nested_values(model_sharded_state_dict):
            param_to_sharded_metadata[sh_base.data] = sh_base

        prefix = 'optimizer.state'
        state = {}

        # Not stored in the checkpoint, used only to identify params in
        # `sharded_param_state_fs_model_space`.
        def _get_param_state_sharded_tensors(model_param, item_slice):
            # Main param & optimizer states.
            tensors = self._get_main_param_and_optimizer_states(model_param)
            tensors["fp32_param"] = tensors.pop("param")

            # Match optimizer parameter with model ShardedTensor (or
            # ShardedTensorFactory).
            if self.ddp_config.use_custom_fsdp:
                model_param = getattr(model_param, "fully_shard_param_local_shard", model_param)
            try:
                sharded_metadata = param_to_sharded_metadata[model_param]
            except KeyError as e:
                raise ValueError(
                    f'Model param {model_param} not in model_sharded_state_dict'
                ) from e

            # Set DP corresponding replica_id coordinate to 0.
            assert (
                len(sharded_metadata.replica_id) == 3
            ), f'Expected replica_id format (PP, TP, DP), got: {sharded_metadata}'
            replica_id = (*sharded_metadata.replica_id[:2], self.distributed_optimizer_instance_id)

            # Instantiate ShardedTensor (or ShardedTensorFactory) for optimizer
            # params.
            for state_key, state_ten in tensors.items():
                if state_key == 'step':
                    # Note that step is a 0-dim tensor, unlike other
                    # states have the same size as the parameter.
                    # The optimizer state of STEP is handled
                    # specifically and is read from param_groups.
                    continue
                replace_kwargs = dict(
                    key=f'{prefix}.{state_key}.{sharded_metadata.key}',
                    data=state_ten,
                    dtype=state_ten.dtype,
                    flattened_range=item_slice,
                    replica_id=replica_id,
                )
                if isinstance(sharded_metadata, ShardedTensorFactory):
                    replace_kwargs.pop('dtype')
                tensors[state_key] = replace(sharded_metadata, **replace_kwargs)
                tensors[state_key].validate_metadata_integrity()
            return tensors

        if self.ddp_config.use_custom_fsdp:
            for model_chunk in self.model_chunks:
                pg_buffer = model_chunk.param_and_grad_buffer
                for pg in pg_buffer.parameter_groups:
                    gbuf = pg.main_grad_buffer
                    if gbuf is None:
                        continue
                    for model_param in gbuf.params:
                        item_id = gbuf.param_idx[model_param]
                        param_name = pg_buffer.param_to_name[model_param]
                        item_slice = gbuf._get_item_slice_in_shard(item_id)
                        if item_slice[0] == item_slice[1]:
                            # This param is not in this shard.
                            continue

                        state[param_name] = _get_param_state_sharded_tensors(
                            model_param, slice(*item_slice)
                        )
            return state

        # Not stored in the checkpoint, used only to identify params in
        # `sharded_param_state_fs_model_space`.
        param_idx = 0
        for gbuf_range_maps in self.gbuf_ranges:
            for gbuf_range_map_for_all_buckets in gbuf_range_maps.values():
                for gbuf_range_map in gbuf_range_map_for_all_buckets:
                    for model_param, param_range_map in gbuf_range_map["param_map"].items():
                        if not self._param_in_optimizer(model_param):
                            continue
                        param_range = param_range_map['param']
                        tensors = _get_param_state_sharded_tensors(
                            model_param, slice(param_range.start, param_range.end)
                        )
                        state[param_idx] = tensors
                        param_idx += 1
        return state

    def load_parameter_state_from_fs_bucket_space(self, state_dict):
        """Loads the parameter state from an internal representation.

        Inverse of the `get_parameter_state_fs_bucket_space` method.
        """
        logger.warning(
            '`fully_sharded_bucket_space` sharding for DistributedOptimizer'
            'checkpoint is deprecated. Please switch to `full_sharded_model_space`'
        )

        if state_dict is not None and "per_bucket_numel_unpadded" in state_dict:
            per_bucket_numel_unpadded_in_checkpoint = state_dict["per_bucket_numel_unpadded"]
            assert self.per_bucket_numel_unpadded == per_bucket_numel_unpadded_in_checkpoint, (
                f"Number of unpadded elements in each bucket need to be the same in current run "
                f"({self.per_bucket_numel_unpadded}) and checkpoint "
                f"({per_bucket_numel_unpadded_in_checkpoint})"
            )

        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
            assert len(gbuf_range_maps) == 1, "single dtype supported, for now."
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_maps.items():
                for bucket_idx, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):
                    bucket_state = state_dict[gbuf_idx][dtype][bucket_idx]
                    bucket_state = [
                        bucket_state_elem
                        for bucket_state_elem in bucket_state
                        if not bucket_state_elem['padding']
                    ]

                    owned_params = [
                        item
                        for item in gbuf_range_map["param_map"].items()
                        if self._param_in_optimizer(item[0])
                    ]
                    assert len(bucket_state) == len(owned_params), (
                        len(bucket_state),
                        len(owned_params),
                    )
                    for src_tensors, (model_param, param_range_map) in zip(
                        bucket_state, owned_params
                    ):
                        # Main param & optimizer states.
                        self._set_main_param_and_optimizer_states(model_param, src_tensors)

    @torch.no_grad()
    def load_parameter_state_from_fs_model_space(self, state_dict):
        """Loads the parameter state from a "model space" representation.

        Inverse of the `sharded_param_state_fs_model_space` method.
        """
        if self.ddp_config.use_custom_fsdp:
            for model_chunk in self.model_chunks:
                pg_buffer = model_chunk.param_and_grad_buffer
                for model_param in pg_buffer.params:
                    param_name = pg_buffer.param_to_name[model_param]
                    if param_name not in state_dict:
                        continue

                    src_tensors = {}
                    for k, v in state_dict[param_name].items():
                        if k == "fp32_param":
                            src_tensors["param"] = v
                        else:
                            src_tensors[k] = v
                    self._set_main_param_and_optimizer_states(model_param, src_tensors)
            return

        param_idx = 0  # matching order with `sharded_param_state_fs_model_space`
        for gbuf_range_maps in self.gbuf_ranges:
            for gbuf_range_map_for_all_buckets in gbuf_range_maps.values():
                for gbuf_range_map in gbuf_range_map_for_all_buckets:
                    for model_param, param_range_map in gbuf_range_map["param_map"].items():
                        if not self._param_in_optimizer(model_param):
                            continue
                        src_tensors = {}
                        for k, v in state_dict[param_idx].items():
                            if k == "step":
                                # Handle torch Adam "step" state separately.
                                continue
                            if k == "fp32_param":
                                src_tensors["param"] = v
                            else:
                                src_tensors[k] = v
                        self._set_main_param_and_optimizer_states(model_param, src_tensors)
                        param_idx += 1
        if isinstance(self.optimizer, HybridDeviceOptimizer):
            self.optimizer._sync_hdo_state_to_sub_optimizers()

    @classmethod
    def _update_legacy_world_tensors(cls, old_tensors, new_numels):
        '''Reshard buckets (where each bucket is a tensor) to new target
        numels, where the total numel remains the same.'''

        old_total = sum([t.numel() for t in old_tensors])
        new_total = sum(new_numels)

        assert old_total == new_total

        unified_tensor = torch.cat(old_tensors, dim=0)

        new_tensors = []
        start_idx = 0
        for new_numel in new_numels:
            new_tensors.append(unified_tensor[start_idx : (start_idx + new_numel)])
            start_idx += new_numel

        return new_tensors

    def load_parameter_state_from_dp_zero_legacy(self, state_dict):
        """Load parameter state (i.e., parameter & optimizer tensors) from DP 0 rank,
        using the legacy checkpoint format as described below.

        The difference between this method and `load_parameter_state_from_dp_zero_modern()`
        is that this method is used for updating the format of checkpoints that
        were saved using code from before Feb 13, 2024. Starting on this date, a
        new format was used (i.e., different format for the parameter mapping and
        bucket sharding).

        Use arg `--ckpt-convert-update-legacy-dist-opt-format` to call this
        method, along with `--ckpt-convert-format` and `--ckpt-convert-save` to
        update a legacy-format checkpoint to the modern format.
        """

        # Data parallelism variables.
        assert self.data_parallel_group_gloo is not None
        data_parallel_world_size = self.data_parallel_group_gloo.size()
        data_parallel_rank = torch.distributed.get_rank(self.data_parallel_group_gloo)
        data_parallel_group_gloo = self.data_parallel_group_gloo
        data_parallel_global_ranks = torch.distributed.get_process_group_ranks(
            self.data_parallel_group_gloo
        )

        state_keys = self._get_optimizer_state_keys()
        # Scatter tensors to all DP ranks.
        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_maps.items():
                if data_parallel_rank == 0:
                    buffer_numel_unpadded = self.buffers[gbuf_idx].numel_unpadded
                    model_numels = [b.numel_unpadded for b in self.buffers[gbuf_idx].buckets]
                    checkpoint_numels = [
                        t.numel() for t in state_dict[gbuf_idx][torch.float32]["param"]
                    ]
                    assert sum(model_numels) == sum(checkpoint_numels)
                for key in (["param"] + state_keys):
                    legacy_world_tensors = self._update_legacy_world_tensors(
                        state_dict[gbuf_idx][torch.float32][key],
                        [
                            self.buffers[gbuf_idx].buckets[bi].numel_unpadded
                            for bi in range(len(gbuf_range_map_for_all_buckets))
                        ],
                    )
                    offset_in_world_tensors = 0
                    for bucket_idx, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):
                        # Compute local DP contiguous shard's size.
                        gbuf_world_numel = (
                            self.buffers[gbuf_idx].buckets[bucket_idx].grad_data.numel()
                        )
                        assert gbuf_world_numel % data_parallel_world_size == 0
                        gbuf_local_numel = gbuf_world_numel // data_parallel_world_size
                        gbuf_world_numel_unpadded = (
                            self.buffers[gbuf_idx].buckets[bucket_idx].numel_unpadded
                        )
                        assert gbuf_world_numel_unpadded <= gbuf_world_numel

                        # Contiguous local shards (received from DP rank 0).
                        recv_tensor = torch.empty(
                            (gbuf_local_numel,), dtype=torch.float32, device="cpu"
                        )

                        # Scatter tensor list.
                        if data_parallel_rank == 0:

                            start = offset_in_world_tensors
                            end = offset_in_world_tensors + gbuf_world_numel_unpadded

                            world_tensor = legacy_world_tensors[bucket_idx]
                            assert (
                                world_tensor.numel() == gbuf_world_numel_unpadded
                            ), "%d vs. %d." % (world_tensor.numel(), gbuf_world_numel_unpadded)
                            offset_in_world_tensors += gbuf_world_numel_unpadded

                            # Pad world_tensor to gbuf_world_numel. Don't pad at the front,
                            # pad at the back.
                            world_tensor = torch.nn.functional.pad(
                                world_tensor, (0, gbuf_world_numel - gbuf_world_numel_unpadded)
                            )
                            assert world_tensor.numel() == gbuf_world_numel
                            gbuf_start_idxs = list(range(0, gbuf_world_numel, gbuf_local_numel))
                            send_tensors = [
                                world_tensor[i : (i + gbuf_local_numel)] for i in gbuf_start_idxs
                            ]
                        else:
                            send_tensors = None

                        # Scatter.
                        torch.distributed.scatter(
                            recv_tensor,
                            send_tensors,
                            data_parallel_global_ranks[0],
                            data_parallel_group_gloo,
                        )

                        # Copy local contiguous shards to param/optim shards.
                        for model_param, param_range_map in gbuf_range_map["param_map"].items():
                            if not self._param_in_optimizer(model_param):
                                continue

                            # Main param & optimizer states.
                            group_index, group_order = self.model_param_group_index_map[model_param]
                            main_param = self.optimizer.param_groups[group_index]["params"][
                                group_order
                            ]
                            if key == "param":
                                tensor_to_copy_into = main_param
                            else:
                                optim_state = self.optimizer.state[main_param]
                                tensor_to_copy_into = optim_state[key]

                            # Copy states into contiguous shard.
                            gbuf_local_start = param_range_map["gbuf_local"].start
                            gbuf_local_end = param_range_map["gbuf_local"].end
                            tensor_to_copy_into.data.copy_(
                                recv_tensor[gbuf_local_start:gbuf_local_end]
                            )

    def load_parameter_state_from_dp_zero(self, state_dict, *, update_legacy_format=False):
        """Load parameter state (i.e., parameter & optimizer tensors) from DP 0 rank,
        using the new checkpoint format with coalesced state across buckets.

        This method performs the reverse of get_parameter_state_dp_zero():
        - Scatter contiguous buffers from DP rank 0 to each DP rank (each DP
          rank receives its relevant subset of the world buffers).
        - For each DP rank, copy param & optimizer shards from contiguous CPU
          buffers. (e.g., one buffer each for main_param, exp_avg, and
          exp_avg_sq).
        """

        # Selectively load from a legacy checkpoint. The legacy format was used
        # prior to Feb 13, 2024.
        if update_legacy_format:
            return self.load_parameter_state_from_dp_zero_legacy(state_dict)

        # Data parallelism variables.
        assert self.data_parallel_group_gloo is not None
        data_parallel_world_size = self.data_parallel_group_gloo.size()
        data_parallel_rank = torch.distributed.get_rank(self.data_parallel_group_gloo)
        data_parallel_group_gloo = self.data_parallel_group_gloo
        data_parallel_global_ranks = torch.distributed.get_process_group_ranks(
            self.data_parallel_group_gloo
        )

        if data_parallel_rank == 0:
            # Do nothing if "--fp8-param-gather" is not used.
            self.split_state_dict_if_needed(state_dict)

        state_keys = self._get_optimizer_state_keys()
        # Scatter tensors to all DP ranks.
        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
            for dtype, gbuf_range_map_for_all_buckets in gbuf_range_maps.items():
                if data_parallel_rank == 0:
                    buffer_numel_unpadded = self.buffers[gbuf_idx].numel_unpadded
                    checkpoint_numel_unpadded = state_dict[gbuf_idx][dtype]["numel_unpadded"]
                    assert buffer_numel_unpadded == checkpoint_numel_unpadded, (
                        f"Number of unpadded elements must be same in current run "
                        f"({buffer_numel_unpadded}) and checkpoint ({checkpoint_numel_unpadded})"
                    )
                recv_tensors = {}
                for key in (["param"] + state_keys):
                    offset_in_world_tensors = 0
                    for bucket_idx, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):
                        # Compute local DP contiguous shard's size.
                        gbuf_world_numel = (
                            self.buffers[gbuf_idx].buckets[bucket_idx].grad_data.numel()
                        )
                        assert gbuf_world_numel % data_parallel_world_size == 0
                        gbuf_local_numel = gbuf_world_numel // data_parallel_world_size
                        gbuf_world_numel_unpadded = (
                            self.buffers[gbuf_idx].buckets[bucket_idx].numel_unpadded
                        )
                        assert gbuf_world_numel_unpadded <= gbuf_world_numel

                        # Contiguous local shards (received from DP rank 0).
                        recv_tensor = torch.zeros(
                            (gbuf_local_numel,), dtype=torch.float32, device="cpu"
                        )

                        # Scatter tensor list.
                        if data_parallel_rank == 0:
                            world_tensors = state_dict[gbuf_idx][dtype][key]

                            start = offset_in_world_tensors
                            end = offset_in_world_tensors + gbuf_world_numel_unpadded
                            assert 0 <= start < end <= world_tensors.numel()
                            world_tensor = world_tensors[start:end]
                            offset_in_world_tensors += gbuf_world_numel_unpadded

                            # Pad world_tensor to gbuf_world_numel. Don't pad at the front,
                            # pad at the back.
                            world_tensor = torch.nn.functional.pad(
                                world_tensor, (0, gbuf_world_numel - gbuf_world_numel_unpadded)
                            )
                            assert world_tensor.numel() == gbuf_world_numel
                            gbuf_start_idxs = list(range(0, gbuf_world_numel, gbuf_local_numel))
                            send_tensors = [
                                world_tensor[i : (i + gbuf_local_numel)] for i in gbuf_start_idxs
                            ]
                        else:
                            send_tensors = None

                        # Scatter.
                        torch.distributed.scatter(
                            recv_tensor,
                            send_tensors,
                            data_parallel_global_ranks[0],
                            data_parallel_group_gloo,
                        )

                        for model_param, param_range_map in gbuf_range_map["param_map"].items():
                            if not self._param_in_optimizer(model_param):
                                continue
                            # Copy states into contiguous shard.
                            gbuf_local_start = param_range_map["gbuf_local"].start
                            gbuf_local_end = param_range_map["gbuf_local"].end
                            if model_param not in recv_tensors:
                                recv_tensors[model_param] = {}
                            recv_tensors[model_param][key] = recv_tensor[
                                gbuf_local_start:gbuf_local_end
                            ]

                for model_param, tensors in recv_tensors.items():
                    self._set_main_param_and_optimizer_states(model_param, tensors)

    def split_state_dict_if_needed(self, state_dict):
        """
        When "--fp8-param-gather" is disabled, weights and biases are stored in the same
        `_ParamAndGradBuffer`. So, when saving a checkpoint, the optimizer's main parameters are
        saved in a single continuous tensor (this also applies to "exp_avg" and "exp_avg_sq").

        However, when "--fp8-param-gather" is enabled, weights(in fp8 dtype) and biases(in bf16/fp16
        dtype) are stored in separate `_ParamAndGradBuffer`. Therefore, when we enabled
        "--fp8-param-gather", and want to load a checkpoint saved without "--fp8-param-gather", we
        need to split the weights(fp8) and biases(bf16/fp16) in the static_dict into two separate
        tensors.
        """
        state_keys = self._get_optimizer_state_keys()
        # Skip if there is no fp8 buffers.
        fp8_gbuf_indices = []
        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
            for dtype, _ in gbuf_range_maps.items():
                if is_float8tensor(self.buffers[gbuf_idx].params[0]):
                    fp8_gbuf_indices.append(gbuf_idx)
        if len(fp8_gbuf_indices) == 0:
            return

        dtype_to_gbuf_idx = {}
        for key in state_dict.keys():
            if key != 'buckets_coalesced':
                for dtype in state_dict[key].keys():
                    assert dtype not in dtype_to_gbuf_idx
                    if dtype[0] == torch.uint8:
                        # If the `state_dict`` already contains a torch.uint8 buffer, we assumed
                        # that the fp8 weights and fp16/bf16 biases in the checkpoint are already
                        # separated. In this case, no action is required, so we can return directly.
                        return
                    dtype_to_gbuf_idx[dtype] = key

        # 1. Replace the gbuf_idx in the checkpoint with the new gbuf_idx.
        # 2. Copy the non-tensor data (i.e., the "buckets_coalesced") to `new_state_dict`.
        new_state_dict = {'buckets_coalesced': state_dict['buckets_coalesced']}
        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
            for dtype, _ in gbuf_range_maps.items():
                if not is_float8tensor(self.buffers[gbuf_idx].params[0]):
                    new_state_dict[gbuf_idx] = state_dict[dtype_to_gbuf_idx[dtype]]

        for fp8_gbuf_idx in fp8_gbuf_indices:
            # Note that `self.buffers[fp8_gbuf_idx].params[0].dtype` is the dummy dtype of
            # `Float8Tensor`, not torch.uint8.
            non_fp8_param_and_grad_dtype = (
                self.buffers[fp8_gbuf_idx].params[0].dtype,
                self.buffers[fp8_gbuf_idx].grad_dtype,
            )

            # Iterate through all buffers to find the one that needs to be split.
            non_fp8_gbuf_idx = None
            for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
                for dtype, _ in gbuf_range_maps.items():
                    if dtype == non_fp8_param_and_grad_dtype:
                        non_fp8_gbuf_idx = gbuf_idx
            assert non_fp8_gbuf_idx is not None

            # We need the fp8_flags to determine the order of weight (fp8) and bias (fp16/bf16) in
            # the buffer.
            index_to_fp8_map = {}
            for index in self.buffers[fp8_gbuf_idx].param_indices:
                assert index not in index_to_fp8_map
                index_to_fp8_map[index] = True
            for index in self.buffers[non_fp8_gbuf_idx].param_indices:
                assert index not in index_to_fp8_map
                index_to_fp8_map[index] = False
            param_indices = (
                self.buffers[fp8_gbuf_idx].param_indices
                + self.buffers[non_fp8_gbuf_idx].param_indices
            )
            assert min(param_indices) == 0
            assert max(param_indices) == len(param_indices) - 1
            fp8_flags = []
            for i in range(len(param_indices)):
                fp8_flag.append(index_to_fp8_map[i])

            fp8_buffer = self.buffers[fp8_gbuf_idx]
            non_fp8_buffer = self.buffers[non_fp8_gbuf_idx]

            fp8_idx = len(fp8_buffer.params) - 1
            non_fp8_idx = len(non_fp8_buffer.params) - 1
            offsets, fp8_offsets, non_fp8_offsets = [0], [0], [0]

            # Because the parameters in `_ParamAndGradBuffer` are traversed in reverse order, the
            # flag here also needs to be traversed in reverse order.
            for fp8_flag in fp8_flags[::-1]:
                if fp8_flag:
                    numel = fp8_buffer.params[fp8_idx].nelement()
                    fp8_idx -= 1
                    offsets.append(offsets[-1] + numel)
                    fp8_offsets.append(fp8_offsets[-1] + numel)
                else:
                    numel = non_fp8_buffer.params[non_fp8_idx].nelement()
                    non_fp8_idx -= 1
                    offsets.append(offsets[-1] + numel)
                    non_fp8_offsets.append(non_fp8_offsets[-1] + numel)

            # Split the target buffer into two separate buffers.
            fp8_state_dict, non_fp8_state_dict = {}, {}
            for key in (["param"] + state_keys):
                tensor = state_dict[non_fp8_gbuf_idx][non_fp8_param_and_grad_dtype][key]
                fp8_tensor = torch.empty([fp8_offsets[-1]], dtype=tensor.dtype)
                non_fp8_tensor = torch.empty([non_fp8_offsets[-1]], dtype=tensor.dtype)

                fp8_idx, non_fp8_idx = 0, 0
                for i in range(len(offsets) - 1):
                    if fp8_flags[-(i + 1)]:
                        fp8_tensor[fp8_offsets[fp8_idx] : fp8_offsets[fp8_idx + 1]].copy_(
                            tensor[offsets[i] : offsets[i + 1]]
                        )
                        fp8_idx += 1
                    else:
                        non_fp8_tensor[
                            non_fp8_offsets[non_fp8_idx] : non_fp8_offsets[non_fp8_idx + 1]
                        ].copy_(tensor[offsets[i] : offsets[i + 1]])
                        non_fp8_idx += 1

                fp8_state_dict[key] = fp8_tensor
                non_fp8_state_dict[key] = non_fp8_tensor

            fp8_state_dict['numel_unpadded'] = fp8_offsets[-1]
            non_fp8_state_dict['numel_unpadded'] = non_fp8_offsets[-1]

            # Add the two separate buffers into `new_state_dict`.
            new_state_dict[fp8_gbuf_idx] = {}
            new_state_dict[fp8_gbuf_idx][(torch.uint8, fp8_buffer.grad_dtype)] = fp8_state_dict
            new_state_dict[non_fp8_gbuf_idx][non_fp8_param_and_grad_dtype] = non_fp8_state_dict

        # Inplace update state_dict
        state_dict.clear()
        for key, value in new_state_dict.items():
            state_dict[key] = value

    def load_parameter_state(self, filename: str, *, update_legacy_format=False):
        """Load the distributed parameter state from disk.

        Args:
            filename (str): path to load parameter state from.
        """
        if self.is_stub_optimizer:
            return
        state_dict = None
        if torch.distributed.get_rank(self.data_parallel_group) == 0:
            state_dict = torch.load(filename)

        self.load_parameter_state_from_dp_zero(
            state_dict, update_legacy_format=update_legacy_format
        )

    def zero_grad(self, set_to_none: bool = True):
        """
        Zeroes grads for the model related parameters, i.e., model_float16_groups
        and model_fp32_groups. We additionally zero the remaining groups as a
        memory optimization to reduce fragmentation; in the case of
        set_to_none==True, the space used by this field can be safely deallocated.

        Args:
            set_to_none (bool): if true, set grads to None.
        """
        if self.ddp_config.use_custom_fsdp:
            for model_chunk in self.model_chunks:
                model_chunk.zero_grad_buffer()
            return

        if self.is_stub_optimizer:
            return
        total_groups = [
            self.model_float16_groups,
            self.model_fp32_groups,
            self.shard_float16_groups,  # grad empty/unused here?
            self.shard_fp32_groups,  # throws grad-access warning
        ]
        if not self.config.use_precision_aware_optimizer:
            total_groups.append(self.shard_fp32_from_float16_groups)
        for groups in total_groups:
            for group in groups:
                _zero_grad_group_helper(
                    group, set_to_none, self.config.use_precision_aware_optimizer
                )

    def _collect_main_grad_data_for_unscaling(self):
        """
        Note: this should be equivalent to the float-16 optimizer's method,
        but written differently, so the two should be combined.
        """
        if self.config.use_precision_aware_optimizer:
            return [
                param.decoupled_grad.data
                for group in self.optimizer.param_groups
                for param in group["params"]
            ]
        else:
            return [
                param.grad.data
                for group in self.optimizer.param_groups
                for param in group["params"]
            ]

    def _get_model_and_main_params_data_float16(self):
        """
        Get aligned list of model and main params.
        """
        model_data = []
        main_data = []
        for model_group, main_group in zip(
            self.shard_float16_groups, self.shard_fp32_from_float16_groups
        ):
            for model_param, main_param in zip(model_group, main_group):
                model_data.append(model_param.data)
                if self.config.use_precision_aware_optimizer:
                    main_data.append(None)
                else:
                    main_data.append(main_param.data)
        return model_data, main_data

    def _get_fp8_params_and_shard_fp32_from_fp8(self):
        """
        Get lists of FP8 model params, corresponding shard main params, and the starting index of
        the shard main param in the FP8 param. Parameters in all three lists are in the same order.
        """
        fp8_params = []
        shard_fp32_from_fp8 = []
        shard_offsets_in_fp8 = []

        if self.ddp_config.use_custom_fsdp:
            buffers = []
            for m in self.model_chunks:
                for group in m.param_and_grad_buffer.parameter_groups:
                    mbuf = group.model_weight_buffer
                    buffers.append(mbuf)
        else:
            buffers = self.buffers

        # Iterate over all parameters inside this optimizer to find FP8 parameters.
        fp8_param_to_idx_map = {}
        idx = 0
        for buffer in buffers:
            for param in buffer.params:
                if is_float8tensor(param):
                    fp8_params.append(param)
                    shard_fp32_from_fp8.append(None)
                    shard_offsets_in_fp8.append(None)
                    fp8_param_to_idx_map[param] = idx
                    idx += 1

        def get_shard_fp32_from_fp8(shard_main_groups, model_groups):
            """
            Traverse the param groups and collect the fp8 params, their corresponding main params
            and the starting offsets of the main params in the model params. Store them into three
            different lists.
            """
            for shard_main_group, model_group in zip(shard_main_groups, model_groups):
                for shard_main_param, model_param in zip(shard_main_group, model_group):
                    if is_float8tensor(model_param):
                        param_range_map = self._get_model_param_range_map(model_param)
                        param_range = param_range_map["param"]
                        assert param_range.size == shard_main_param.nelement()
                        idx = fp8_param_to_idx_map[model_param]
                        shard_fp32_from_fp8[idx] = shard_main_param
                        shard_offsets_in_fp8[idx] = param_range.start

        get_shard_fp32_from_fp8(self.shard_fp32_from_float16_groups, self.model_float16_groups)
        get_shard_fp32_from_fp8(self.shard_fp32_groups, self.model_fp32_groups)

        return fp8_params, shard_fp32_from_fp8, shard_offsets_in_fp8

    def _copy_model_grads_to_main_grads(self):
        """
        Copy model grads to main grads.

        Since this step follows a reduce-scatter through the DDP's grad
        buffer, this method is responsible for copying the updated grads
        from the grad buffer to the main shard's grad field.
        """
        if self.is_stub_optimizer:
            return

        if self.ddp_config.use_custom_fsdp:
            return

        # Utility method for copying group grads.
        def copy_group_grads(model_groups, shard_main_groups):
            for model_group, shard_main_group in zip(model_groups, shard_main_groups):
                for model_param, shard_main_param in zip(model_group, shard_main_group):

                    param_range_map = self._get_model_param_range_map(model_param)
                    param_range = param_range_map["param"]
                    assert param_range.size == shard_main_param.nelement()

                    packed_model_grad = self._get_packed_model_grad_view(model_param)
                    shard_model_grad = packed_model_grad.reshape(-1)[
                        param_range.start : param_range.end
                    ]
                    if self.config.use_precision_aware_optimizer:
                        # Pytorch requires a param and its' grad to be the same dtype, but we want
                        # their types to be different in precision-aware optimizer. So we use
                        # ".decoupled_grad" to replace ".grad".
                        # Note that this requires corresponding modifications in the optimizer (Let
                        # the optimizer read gradients from ".decoupled_grad" instead of ".grad").
                        shard_main_param.decoupled_grad = shard_model_grad
                    else:
                        shard_main_param.grad = shard_model_grad.float()

        # Copy model groups to shard groups.
        if self.config.use_precision_aware_optimizer:
            copy_group_grads(self.model_float16_groups, self.shard_float16_groups)
            copy_group_grads(self.model_fp32_groups, self.shard_fp32_groups)
        else:
            copy_group_grads(self.model_float16_groups, self.shard_fp32_from_float16_groups)
            copy_group_grads(self.model_fp32_groups, self.shard_fp32_groups)

    def _copy_main_params_to_model_params(self):
        """
        Copy main params to model params.

        Since this step is followed by an all-gather through the DDP's grad
        buffer, this method is responsible for copying the updated params
        from the main shards into the correct position in the grad buffer.
        """
        if self.is_stub_optimizer:
            return

        if self.ddp_config.use_custom_fsdp:
            for model_chunk in self.model_chunks:
                model_chunk.param_and_grad_buffer.copy_main_weights_to_model_weights()
            return

        # When using precision-aware optimizer, main params are held by self.optimizer. It will also
        # do the work of copying data from main params to model params.
        if self.config.use_precision_aware_optimizer:
            return

        quantize_param_shard(
            *self._get_fp8_params_and_shard_fp32_from_fp8(), self.data_parallel_group
        )

        # Utility method for copying group params.
        def copy_group_params(shard_main_groups, model_groups):
            for shard_main_group, model_group in zip(shard_main_groups, model_groups):
                for shard_main_param, model_param in zip(shard_main_group, model_group):

                    param_range_map = self._get_model_param_range_map(model_param)
                    world_range = param_range_map["gbuf_world_in_bucket"]

                    assert world_range.size == shard_main_param.nelement()

                    gbuf_index, _, bucket_id = self.model_param_gbuf_map[model_param]
                    model_param_buffer = self.buffers[gbuf_index].buckets[bucket_id].param_data

                    shard_model_param = model_param_buffer.view(-1)[
                        world_range.start : world_range.end
                    ]

                    if is_float8tensor(model_param):
                        # FP8 params are quantized in the above "quantize_param_shard" function.
                        continue
                    else:
                        shard_model_param.data.copy_(shard_main_param)

        # Copy shard groups to model groups.
        copy_group_params(self.shard_fp32_from_float16_groups, self.model_float16_groups)
        copy_group_params(self.shard_fp32_groups, self.model_fp32_groups)

    def _copy_model_params_to_main_params(self):
        """
        Copy model params to main params.

        During finetuning, this method is used to reload the main params from
        the model params. This copy does not make use of the grad buffer as
        an intermediary.
        """
        if isinstance(self.optimizer, HybridDeviceOptimizer):
            return

        if self.ddp_config.use_custom_fsdp:
            for model_chunk in self.model_chunks:
                model_chunk.param_and_grad_buffer.copy_model_weights_to_main_weights()
            return

        # When using precision-aware optimizer, main params are held by self.optimizer. It will also
        # do the work of copying data from main params to model params.
        if self.config.use_precision_aware_optimizer:
            return

        # Utility method for copying group params.
        def copy_group_params(model_groups, shard_main_groups):
            for model_group, shard_main_group in zip(model_groups, shard_main_groups):
                for model_param, shard_main_param in zip(model_group, shard_main_group):

                    param_range_map = self._get_model_param_range_map(model_param)
                    param_range = param_range_map["param"]
                    assert param_range.size == shard_main_param.nelement()

                    packed_model_param = self._get_packed_model_param_view(model_param)
                    shard_model_param = packed_model_param.reshape(-1)[
                        param_range.start : param_range.end
                    ]
                    shard_main_param.data.copy_(shard_model_param)

        # Copy model groups to shard groups.
        copy_group_params(self.model_float16_groups, self.shard_fp32_from_float16_groups)
        copy_group_params(self.model_fp32_groups, self.shard_fp32_groups)

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        """Step the optimizer with ready gradients, return successful.
        Under the hood, either launch synchronous param all-gathers or get ready to launch
        asynchorous all-gathers that get overlapped with the next forward pass.
        """
        update_successful = super().step_with_ready_grads()

        timers = self.config.timers
        if timers is not None:
            timers('params-all-gather', log_level=1).start(barrier=self.config.barrier_with_L1_time)

        if self.ddp_config.use_custom_fsdp:
            for model_chunk in self.model_chunks:
                model_chunk.start_param_sync()
        else:
            # If not overlapping all-gather for parameters, launch synchronous all-gather
            # communication calls here. If overlapping all-gather for parameters, the following
            # the first all-gather is launched asynchronously in the next optimizer.zero_grad()
            # call and subsequent all-gathers are launched in the forward pre-hook.
            if not self.ddp_config.overlap_param_gather:
                for model_chunk in self.model_chunks:
                    model_chunk.start_param_sync()
        if timers is not None:
            timers('params-all-gather').stop()

        return update_successful


class LambDistributedOptimizer(DistributedOptimizer):
    """Distributed optimizer for Lamb with full-parameter trust ratios."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.ddp_config.use_custom_fsdp:
            raise NotImplementedError(
                "LambDistributedOptimizer does not support custom FSDP yet."
            )
        if self.config.use_precision_aware_optimizer:
            raise NotImplementedError(
                "LambDistributedOptimizer does not support precision-aware optimizer."
            )
        if isinstance(self.optimizer, HybridDeviceOptimizer):
            raise NotImplementedError(
                "LambDistributedOptimizer does not support HybridDeviceOptimizer."
            )
        log_single_rank(
            logger,
            WARNING,
            (
                f"Using {self.__class__.__name__} "
                f"(optimizer={self.config.optimizer}, dp_world_size={self.data_parallel_group.size()}, "
                f"use_distributed_optimizer={self.config.use_distributed_optimizer})"
            ),
        )

    def _get_main_param_and_group(self, model_param: torch.nn.Parameter):
        group_index, group_order = self.model_param_group_index_map[model_param]
        group = self.optimizer.param_groups[group_index]
        main_param = group["params"][group_order]
        return main_param, group

    def _get_or_create_lamb_state(self, main_param: torch.nn.Parameter) -> Dict:
        state = self.optimizer.state[main_param]
        if "step" not in state:
            state["step"] = torch.zeros((), dtype=torch.float32)
        elif not torch.is_tensor(state["step"]):
            state["step"] = torch.tensor(float(state["step"]), dtype=torch.float32)
        if "exp_avg" not in state:
            state["exp_avg"] = torch.zeros_like(
                main_param, memory_format=torch.preserve_format
            )
        if "exp_avg_sq" not in state:
            state["exp_avg_sq"] = torch.zeros_like(
                main_param, memory_format=torch.preserve_format
            )
        return state

    def _infer_common_lamb_step_idx(self) -> int:
        steps = []
        for state in self.optimizer.state.values():
            if not isinstance(state, dict) or "step" not in state:
                continue
            step = state["step"]
            if torch.is_tensor(step):
                step = step.item()
            steps.append(int(step))
        if not steps:
            return 0
        first_step = steps[0]
        assert all(step == first_step for step in steps), f"lamb steps: {steps}"
        return first_step

    def _compute_lamb_adam_step(
        self,
        param: torch.Tensor,
        grad: torch.Tensor,
        exp_avg: torch.Tensor,
        exp_avg_sq: torch.Tensor,
        group: Dict,
        step: int,
    ) -> torch.Tensor:
        beta1, beta2 = group["betas"]
        exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

        if self.config.lamb_debias:
            exp_avg_hat = exp_avg / (1.0 - beta1**step)
            exp_avg_sq_hat = exp_avg_sq / (1.0 - beta2**step)
            adam_step = exp_avg_hat / exp_avg_sq_hat.sqrt().add(group["eps"])
        else:
            adam_step = exp_avg / exp_avg_sq.sqrt().add(group["eps"])
        if group["weight_decay"] != 0.0:
            adam_step.add_(param, alpha=group["weight_decay"])
        return adam_step

    @torch.no_grad()
    def _lamb_step(self):
        dp_group = self.data_parallel_group
        dp_world_size = dp_group.size()
        dp_rank = torch.distributed.get_rank(dp_group)
        step_idx = self._infer_common_lamb_step_idx()
        next_step = step_idx + 1

        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
            for _, gbuf_range_map_for_all_buckets in gbuf_range_maps.items():
                for bucket_idx, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):
                    bucket = self.buffers[gbuf_idx].buckets[bucket_idx]
                    world_params = [
                        param
                        for param in bucket.params_list
                        if param in self.world_model_param_group_index_map
                    ]
                    if not world_params:
                        continue

                    local_params = [
                        param
                        for param in gbuf_range_map["param_map"]
                        if param in self.model_param_group_index_map
                    ]
                    gbuf_world_numel = bucket.grad_data.numel()
                    assert gbuf_world_numel % dp_world_size == 0
                    gbuf_local_numel = gbuf_world_numel // dp_world_size

                    local_param = torch.zeros(
                        (gbuf_local_numel,), dtype=torch.float32, device=bucket.grad_data.device
                    )
                    local_grad = torch.zeros_like(local_param)
                    local_exp_avg = torch.zeros_like(local_param)
                    local_exp_avg_sq = torch.zeros_like(local_param)

                    for model_param in local_params:
                        param_range_map = gbuf_range_map["param_map"][model_param]
                        local_range = param_range_map["gbuf_local"]
                        main_param, _ = self._get_main_param_and_group(model_param)
                        state = self._get_or_create_lamb_state(main_param)

                        local_param[local_range.start:local_range.end].copy_(
                            main_param.view(-1).float()
                        )
                        if main_param.grad is not None:
                            local_grad[local_range.start:local_range.end].copy_(
                                main_param.grad.view(-1).float()
                            )
                        local_exp_avg[local_range.start:local_range.end].copy_(
                            state["exp_avg"].view(-1)
                        )
                        local_exp_avg_sq[local_range.start:local_range.end].copy_(
                            state["exp_avg_sq"].view(-1)
                        )

                    full_param = torch.empty(
                        (gbuf_world_numel,), dtype=torch.float32, device=local_param.device
                    )
                    full_grad = torch.empty_like(full_param)
                    full_exp_avg = torch.empty_like(full_param)
                    full_exp_avg_sq = torch.empty_like(full_param)
                    dist_all_gather_func(full_param, local_param, group=dp_group)
                    dist_all_gather_func(full_grad, local_grad, group=dp_group)
                    dist_all_gather_func(full_exp_avg, local_exp_avg, group=dp_group)
                    dist_all_gather_func(full_exp_avg_sq, local_exp_avg_sq, group=dp_group)

                    for model_param in world_params:
                        param_start, param_end, _ = self.buffers[gbuf_idx].param_index_map[
                            model_param
                        ]
                        assert (param_end - param_start) == model_param.numel()
                        full_start = param_start - bucket.offset
                        full_end = param_end - bucket.offset

                        param_slice = full_param[full_start:full_end].view(model_param.shape)
                        grad_slice = full_grad[full_start:full_end].view(model_param.shape)
                        exp_avg_slice = full_exp_avg[full_start:full_end].view(model_param.shape)
                        exp_avg_sq_slice = full_exp_avg_sq[full_start:full_end].view(
                            model_param.shape
                        )
                        group = self._get_world_group_for_model_param(model_param)
                        adam_step = self._compute_lamb_adam_step(
                            param_slice,
                            grad_slice,
                            exp_avg_slice,
                            exp_avg_sq_slice,
                            group,
                            next_step,
                        )
                        trust_ratio = compute_lamb_trust_ratio(
                            param_slice,
                            adam_step,
                            metadata_param=model_param,
                            clamp_value=self.config.lamb_clamp_value,
                            adam=self.config.lamb_adam,
                            exclude_1d=self.config.lamb_exclude_1d,
                            one_d_lr_multiplier=self.config.lamb_1d_lr_multiplier,
                        )

                        if model_param in self.model_param_group_index_map:
                            param_range_map = gbuf_range_map["param_map"][model_param]
                            param_range = param_range_map["param"]
                            main_param, _ = self._get_main_param_and_group(model_param)
                            scaled_update = adam_step * trust_ratio
                            update_shard = scaled_update.reshape(-1)[
                                param_range.start : param_range.end
                            ]
                            main_param.add_(update_shard, alpha=-group["lr"])

                    local_exp_avg_updated = shard_buffer(full_exp_avg, dp_world_size)[dp_rank]
                    local_exp_avg_sq_updated = shard_buffer(full_exp_avg_sq, dp_world_size)[
                        dp_rank
                    ]
                    for model_param in local_params:
                        param_range_map = gbuf_range_map["param_map"][model_param]
                        local_range = param_range_map["gbuf_local"]
                        main_param, _ = self._get_main_param_and_group(model_param)
                        state = self._get_or_create_lamb_state(main_param)
                        state["exp_avg"].copy_(
                            local_exp_avg_updated[local_range.start:local_range.end]
                        )
                        state["exp_avg_sq"].copy_(
                            local_exp_avg_sq_updated[local_range.start:local_range.end]
                        )
                        state["step"] = torch.tensor(next_step, dtype=torch.float32)

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        timers = self.config.timers
        if timers is not None:
            timers('optimizer-inner-step', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        if not self.is_stub_optimizer:
            self._lamb_step()
        if timers is not None:
            timers('optimizer-inner-step').stop()

        if timers is not None:
            timers('optimizer-copy-main-to-model-params', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        if not self.is_stub_optimizer:
            self._copy_main_params_to_model_params()
        if timers is not None:
            timers('optimizer-copy-main-to-model-params').stop()

        if timers is not None:
            timers('params-all-gather', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )

        if self.ddp_config.use_custom_fsdp:
            for model_chunk in self.model_chunks:
                model_chunk.start_param_sync()
        else:
            if not self.ddp_config.overlap_param_gather:
                for model_chunk in self.model_chunks:
                    model_chunk.start_param_sync()
        if timers is not None:
            timers('params-all-gather').stop()

        return True


class MuonDistributedOptimizer(DistributedOptimizer):
    """Distributed optimizer for Muon with full all-gather baseline."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.ddp_config.use_custom_fsdp:
            raise NotImplementedError(
                "MuonDistributedOptimizer does not support custom FSDP yet."
            )
        if self.config.use_precision_aware_optimizer:
            raise NotImplementedError(
                "MuonDistributedOptimizer does not support precision-aware optimizer."
            )
        if isinstance(self.optimizer, HybridDeviceOptimizer):
            raise NotImplementedError(
                "MuonDistributedOptimizer does not support HybridDeviceOptimizer."
            )
        self._muon_ns_input_dump_states = {}
        log_single_rank(
            logger,
            WARNING,
            (
                f"Using {self.__class__.__name__} "
                f"(optimizer={self.config.optimizer}, dp_world_size={self.data_parallel_group.size()}, "
                f"use_distributed_optimizer={self.config.use_distributed_optimizer})"
            ),
        )

    def _get_main_param_and_group(self, model_param: torch.nn.Parameter):
        group_index, group_order = self.model_param_group_index_map[model_param]
        group = self.optimizer.param_groups[group_index]
        main_param = group["params"][group_order]
        return main_param, group

    def _get_or_create_momentum(self, main_param: torch.nn.Parameter) -> torch.Tensor:
        state = self.optimizer.state[main_param]
        return get_or_create_fp32_momentum_buffer(state, main_param)

    def _get_muon_ns_input_dump_state(self, model_param: torch.nn.Parameter):
        state = self._muon_ns_input_dump_states.setdefault(model_param, {})

        if "muon_ns_input_dump_name" not in state and model_param in self.model_param_gbuf_map:
            gbuf_index, _, _ = self.model_param_gbuf_map[model_param]
            param_to_name = getattr(self.buffers[gbuf_index], "param_to_name", {})
            name = param_to_name.get(model_param)
            if name:
                state["muon_ns_input_dump_name"] = name
        return state

    def _compute_update_and_lr(
        self,
        grad: torch.Tensor,
        momentum_buffer: torch.Tensor,
        model_param: torch.nn.Parameter,
        group: Dict,
    ) -> Tuple[torch.Tensor, float]:
        return compute_muon_update_and_lr(
            grad,
            momentum_buffer,
            model_param,
            momentum=group["momentum"],
            nesterov=group["nesterov"],
            ns_steps=group["ns_steps"],
            zeropower_mode=group.get("zeropower_mode", "ns"),
            ns_compute_dtype=group.get("ns_compute_dtype", "bf16"),
            ns_fused_qkv=group.get("ns_fused_qkv", True),
            tp_mode=group.get("tp_mode", "blockwise"),
            lr=group["lr"],
            use_global_tp_shape=group.get("use_global_tp_shape", False),
            param_state=self._get_muon_ns_input_dump_state(model_param),
            dump_ns_input_dir=group.get("dump_ns_input_dir", ""),
            dump_ns_input_steps=group.get("dump_ns_input_steps", None),
        )

    @torch.no_grad()
    def _muon_step(self):
        dp_group = self.data_parallel_group
        dp_world_size = dp_group.size()
        dp_rank = torch.distributed.get_rank(dp_group)

        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
            for _, gbuf_range_map_for_all_buckets in gbuf_range_maps.items():
                for bucket_idx, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):
                    bucket = self.buffers[gbuf_idx].buckets[bucket_idx]
                    world_params = [
                        param
                        for param in bucket.params_list
                        if param in self.world_model_param_group_index_map
                    ]
                    if not world_params:
                        continue

                    local_params = [
                        param
                        for param in gbuf_range_map["param_map"]
                        if param in self.model_param_group_index_map
                    ]
                    gbuf_world_numel = bucket.grad_data.numel()
                    assert gbuf_world_numel % dp_world_size == 0
                    gbuf_local_numel = gbuf_world_numel // dp_world_size

                    local_grad = torch.zeros(
                        (gbuf_local_numel,), dtype=torch.float32, device=bucket.grad_data.device
                    )
                    local_mom = torch.zeros_like(local_grad)

                    for model_param in local_params:
                        param_range_map = gbuf_range_map["param_map"][model_param]
                        local_range = param_range_map["gbuf_local"]
                        main_param, _ = self._get_main_param_and_group(model_param)

                        if main_param.grad is not None:
                            local_grad[local_range.start:local_range.end].copy_(
                                main_param.grad.view(-1).float()
                            )

                        mom = self._get_or_create_momentum(main_param)
                        local_mom[local_range.start:local_range.end].copy_(mom.view(-1))

                    full_grad = torch.empty_like(
                        bucket.grad_data, dtype=local_grad.dtype, device=local_grad.device
                    )
                    dist_all_gather_func(full_grad, local_grad, group=dp_group)

                    full_mom = torch.empty(
                        (gbuf_world_numel,), dtype=local_mom.dtype, device=local_mom.device
                    )
                    dist_all_gather_func(full_mom, local_mom, group=dp_group)

                    # Update each muon param.
                    for model_param in world_params:
                        param_start, param_end, _ = self.buffers[gbuf_idx].param_index_map[
                            model_param
                        ]
                        assert (param_end - param_start) == model_param.numel()
                        full_start = param_start - bucket.offset
                        full_end = param_end - bucket.offset

                        full_grad_slice = full_grad[full_start:full_end].view(model_param.shape)
                        full_mom_slice = full_mom[full_start:full_end].view(model_param.shape)

                        group = self._get_world_group_for_model_param(model_param)

                        lr = group["lr"]
                        weight_decay = group["weight_decay"]

                        u, adjusted_lr = self._compute_update_and_lr(
                            full_grad_slice,
                            full_mom_slice,
                            model_param,
                            group,
                        )

                        if model_param in self.model_param_group_index_map:
                            param_range_map = gbuf_range_map["param_map"][model_param]
                            param_range = param_range_map["param"]
                            main_param, _ = self._get_main_param_and_group(model_param)
                            u_shard = u.reshape(-1)[param_range.start : param_range.end]
                            apply_muon_update(
                                main_param,
                                u_shard,
                                lr=lr,
                                weight_decay=weight_decay,
                                adjusted_lr=adjusted_lr,
                            )

                    # Scatter updated momentum back to local shards.
                    local_mom_updated = shard_buffer(full_mom, dp_world_size)[dp_rank]
                    for model_param in local_params:
                        param_range_map = gbuf_range_map["param_map"][model_param]
                        local_range = param_range_map["gbuf_local"]
                        main_param, _ = self._get_main_param_and_group(model_param)
                        mom = self._get_or_create_momentum(main_param)
                        mom.copy_(local_mom_updated[local_range.start:local_range.end])

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        """Step the optimizer with ready gradients, return successful."""
        timers = self.config.timers
        if timers is not None:
            timers('optimizer-inner-step', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        if not self.is_stub_optimizer:
            self._muon_step()
        if timers is not None:
            timers('optimizer-inner-step').stop()

        if timers is not None:
            timers('optimizer-copy-main-to-model-params', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        if not self.is_stub_optimizer:
            self._copy_main_params_to_model_params()
        if timers is not None:
            timers('optimizer-copy-main-to-model-params').stop()

        # Param all-gather (same as DistributedOptimizer).
        if timers is not None:
            timers('params-all-gather', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )

        if self.ddp_config.use_custom_fsdp:
            for model_chunk in self.model_chunks:
                model_chunk.start_param_sync()
        else:
            if not self.ddp_config.overlap_param_gather:
                for model_chunk in self.model_chunks:
                    model_chunk.start_param_sync()
        if timers is not None:
            timers('params-all-gather').stop()

        return True


class ReMuonDistributedOptimizer(MuonDistributedOptimizer):
    """Distributed optimizer for ReMuon with the muon+distrib all-gather baseline."""

    def _compute_update_and_lr(
        self,
        grad: torch.Tensor,
        momentum_buffer: torch.Tensor,
        model_param: torch.nn.Parameter,
        group: Dict,
    ) -> Tuple[torch.Tensor, float]:
        return compute_remuon_update_and_lr(
            grad,
            momentum_buffer,
            model_param,
            momentum=group["momentum"],
            nesterov=group["nesterov"],
            ns_steps=group["ns_steps"],
            variant=group.get("variant", "reshape"),
            alpha=group.get("alpha", 1),
            reshape_mode=group.get("reshape_mode", "row"),
            square_threshold=group.get("square_threshold", 1.25),
            v2_shape=group.get("v2_shape", "square"),
            v2_skinny_size=group.get("v2_skinny_size", None),
            v2_scale_mode=group.get("v2_scale_mode", "original"),
            param_state=self._get_muon_ns_input_dump_state(model_param),
            zeropower_mode=group.get("zeropower_mode", "ns"),
            ns_compute_dtype=group.get("ns_compute_dtype", "bf16"),
            ns_fused_qkv=group.get("ns_fused_qkv", True),
            tp_mode=group.get("tp_mode", "blockwise"),
            lr=group["lr"],
            use_global_tp_shape=group.get("use_global_tp_shape", False),
            dump_ns_input_dir=group.get("dump_ns_input_dir", ""),
            dump_ns_input_steps=group.get("dump_ns_input_steps", None),
        )


class MuonEchoDistributedOptimizer(MuonDistributedOptimizer):
    """Distributed optimizer for MuonEcho with replicated DP q_cache sidecar."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._muonecho_q_cache_by_key: Dict[str, object] = {}
        self._muonecho_step_idx_by_key: Dict[str, int] = {}
        self._muonecho_param_key_by_param: Dict[torch.nn.Parameter, str] = {}
        self._muonecho_param_by_key: Dict[str, torch.nn.Parameter] = {}
        for gbuf_idx, buffer in enumerate(self.buffers):
            for bucket_idx, bucket in enumerate(buffer.buckets):
                for param_idx, model_param in enumerate(bucket.params_list):
                    if model_param not in self.world_model_param_group_index_map:
                        continue
                    key = f"{gbuf_idx}:{bucket_idx}:{param_idx}"
                    self._muonecho_param_key_by_param[model_param] = key
                    self._muonecho_param_by_key[key] = model_param

    def _get_muonecho_param_key(self, model_param: torch.nn.Parameter) -> str:
        return self._muonecho_param_key_by_param[model_param]

    def _infer_common_muonecho_step_idx(self) -> int:
        steps = []
        for state in self.optimizer.state.values():
            if not isinstance(state, dict) or "step" not in state:
                continue
            step = state["step"]
            if torch.is_tensor(step):
                step = step.item()
            steps.append(int(step))
        if not steps:
            return 0
        first_step = steps[0]
        assert all(step == first_step for step in steps), f"muonecho steps: {steps}"
        return first_step

    def _ensure_muonecho_step_indices(self) -> None:
        if self._muonecho_step_idx_by_key:
            return
        common_step = self._infer_common_muonecho_step_idx()
        for key in self._muonecho_param_by_key:
            self._muonecho_step_idx_by_key[key] = common_step

    def _get_muonecho_step_idx(self, model_param: torch.nn.Parameter) -> int:
        self._ensure_muonecho_step_indices()
        return int(self._muonecho_step_idx_by_key.get(self._get_muonecho_param_key(model_param), 0))

    def _set_muonecho_step_idx(self, model_param: torch.nn.Parameter, step_idx: int) -> None:
        self._muonecho_step_idx_by_key[self._get_muonecho_param_key(model_param)] = int(step_idx)

    @staticmethod
    def _clone_muonecho_q_cache_to_cpu(q_cache):
        if q_cache is None:
            return None
        if torch.is_tensor(q_cache):
            return q_cache.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if isinstance(q_cache, tuple):
            return tuple(MuonEchoDistributedOptimizer._clone_muonecho_q_cache_to_cpu(x) for x in q_cache)
        if isinstance(q_cache, list):
            return [MuonEchoDistributedOptimizer._clone_muonecho_q_cache_to_cpu(x) for x in q_cache]
        raise TypeError(f"Unsupported MuonEcho q_cache type: {type(q_cache)!r}")

    @staticmethod
    def _restore_muonecho_q_cache_to_device(q_cache, device):
        if q_cache is None:
            return None
        if torch.is_tensor(q_cache):
            return q_cache.to(device=device, dtype=torch.float32).contiguous()
        if isinstance(q_cache, tuple):
            return tuple(
                MuonEchoDistributedOptimizer._restore_muonecho_q_cache_to_device(x, device)
                for x in q_cache
            )
        if isinstance(q_cache, list):
            return [
                MuonEchoDistributedOptimizer._restore_muonecho_q_cache_to_device(x, device)
                for x in q_cache
            ]
        raise TypeError(f"Unsupported MuonEcho q_cache type: {type(q_cache)!r}")

    def _sync_muonecho_step_state_to_owned_shards(self) -> None:
        for model_param, key in self._muonecho_param_key_by_param.items():
            if model_param not in self.model_param_group_index_map:
                continue
            main_param, _ = self._get_main_param_and_group(model_param)
            self.optimizer.state[main_param]["step"] = int(
                self._muonecho_step_idx_by_key.get(key, 0)
            )

    def state_dict(self):
        state_dict = super().state_dict()
        self._ensure_muonecho_step_indices()
        state_dict["muonecho_extra_state"] = {
            "q_cache_version": MUONECHO_Q_CACHE_VERSION,
            "step_idx_by_key": dict(self._muonecho_step_idx_by_key),
            "q_cache_by_key": {
                key: self._clone_muonecho_q_cache_to_cpu(q_cache)
                for key, q_cache in self._muonecho_q_cache_by_key.items()
                if q_cache is not None
            },
        }
        return state_dict

    def load_state_dict(self, state_dict):
        extra_state = state_dict.get("muonecho_extra_state")
        super().load_state_dict(state_dict)
        self._muonecho_q_cache_by_key.clear()
        self._muonecho_step_idx_by_key.clear()
        if extra_state is None:
            return

        for key, step_idx in extra_state.get("step_idx_by_key", {}).items():
            if key in self._muonecho_param_by_key:
                self._muonecho_step_idx_by_key[key] = int(step_idx)
        if extra_state.get("q_cache_version") == MUONECHO_Q_CACHE_VERSION:
            for key, q_cache in extra_state.get("q_cache_by_key", {}).items():
                model_param = self._muonecho_param_by_key.get(key)
                if model_param is None:
                    continue
                self._muonecho_q_cache_by_key[key] = self._restore_muonecho_q_cache_to_device(
                    q_cache,
                    model_param.device,
                )
        self._sync_muonecho_step_state_to_owned_shards()

    @torch.no_grad()
    def _muonecho_step(self):
        dp_group = self.data_parallel_group
        dp_world_size = dp_group.size()
        dp_rank = torch.distributed.get_rank(dp_group)
        self._ensure_muonecho_step_indices()

        for gbuf_idx, gbuf_range_maps in enumerate(self.gbuf_ranges):
            for _, gbuf_range_map_for_all_buckets in gbuf_range_maps.items():
                for bucket_idx, gbuf_range_map in enumerate(gbuf_range_map_for_all_buckets):
                    bucket = self.buffers[gbuf_idx].buckets[bucket_idx]
                    world_params = [
                        param
                        for param in bucket.params_list
                        if param in self.world_model_param_group_index_map
                    ]
                    if not world_params:
                        continue

                    local_params = [
                        param
                        for param in gbuf_range_map["param_map"]
                        if param in self.model_param_group_index_map
                    ]
                    gbuf_world_numel = bucket.grad_data.numel()
                    assert gbuf_world_numel % dp_world_size == 0
                    gbuf_local_numel = gbuf_world_numel // dp_world_size

                    local_grad = torch.zeros(
                        (gbuf_local_numel,), dtype=torch.float32, device=bucket.grad_data.device
                    )
                    local_mom = torch.zeros_like(local_grad)

                    for model_param in local_params:
                        param_range_map = gbuf_range_map["param_map"][model_param]
                        local_range = param_range_map["gbuf_local"]
                        main_param, _ = self._get_main_param_and_group(model_param)

                        if main_param.grad is not None:
                            local_grad[local_range.start:local_range.end].copy_(
                                main_param.grad.view(-1).float()
                            )

                        mom = self._get_or_create_momentum(main_param)
                        local_mom[local_range.start:local_range.end].copy_(mom.view(-1))

                    full_grad = torch.empty_like(
                        bucket.grad_data, dtype=local_grad.dtype, device=local_grad.device
                    )
                    dist_all_gather_func(full_grad, local_grad, group=dp_group)

                    full_mom = torch.empty(
                        (gbuf_world_numel,), dtype=local_mom.dtype, device=local_mom.device
                    )
                    dist_all_gather_func(full_mom, local_mom, group=dp_group)

                    for model_param in world_params:
                        param_start, param_end, _ = self.buffers[gbuf_idx].param_index_map[
                            model_param
                        ]
                        assert (param_end - param_start) == model_param.numel()
                        full_start = param_start - bucket.offset
                        full_end = param_end - bucket.offset

                        full_grad_slice = full_grad[full_start:full_end].view(model_param.shape)
                        full_mom_slice = full_mom[full_start:full_end].view(model_param.shape)
                        group = self._get_world_group_for_model_param(model_param)
                        step_idx = self._get_muonecho_step_idx(model_param)
                        key = self._get_muonecho_param_key(model_param)
                        refresh_interval = int(group.get("echo_q_refresh_interval", 1))
                        refresh_q = _should_refresh_muonecho_q(step_idx, refresh_interval)
                        offstep_mode = group.get("offstep_mode", "echo")
                        muonecho_mode = "echo" if refresh_q else offstep_mode
                        offstep_ns_steps = group.get("offstep_ns_steps")
                        effective_ns_steps = (
                            offstep_ns_steps
                            if _muonecho_mode_uses_standard_ns(muonecho_mode)
                            and offstep_ns_steps is not None
                            else group["ns_steps"]
                        )

                        update, adjusted_lr, q_next = compute_muonecho_update_and_lr(
                            full_grad_slice,
                            full_mom_slice,
                            model_param,
                            momentum=group["momentum"],
                            nesterov=group["nesterov"],
                            ns_steps=effective_ns_steps,
                            q_cache=(
                                None
                                if refresh_q
                                else self._muonecho_q_cache_by_key.get(key)
                            ),
                            return_q_cache=refresh_q,
                            muonecho_mode=muonecho_mode,
                            ns_compute_dtype=group.get("ns_compute_dtype", "bf16"),
                            ns_fused_qkv=group.get("ns_fused_qkv", True),
                            tp_mode=group.get("tp_mode", "blockwise"),
                            lr=group["lr"],
                            use_global_tp_shape=group.get("use_global_tp_shape", False),
                        )
                        if refresh_q:
                            self._muonecho_q_cache_by_key[key] = q_next
                        self._set_muonecho_step_idx(model_param, step_idx + 1)

                        if model_param in self.model_param_group_index_map:
                            param_range_map = gbuf_range_map["param_map"][model_param]
                            param_range = param_range_map["param"]
                            main_param, _ = self._get_main_param_and_group(model_param)
                            update_shard = update.reshape(-1)[param_range.start : param_range.end]
                            apply_muon_update(
                                main_param,
                                update_shard,
                                lr=group["lr"],
                                weight_decay=group["weight_decay"],
                                adjusted_lr=adjusted_lr,
                            )
                            self.optimizer.state[main_param]["step"] = step_idx + 1

                    local_mom_updated = shard_buffer(full_mom, dp_world_size)[dp_rank]
                    for model_param in local_params:
                        param_range_map = gbuf_range_map["param_map"][model_param]
                        local_range = param_range_map["gbuf_local"]
                        main_param, _ = self._get_main_param_and_group(model_param)
                        mom = self._get_or_create_momentum(main_param)
                        mom.copy_(local_mom_updated[local_range.start:local_range.end])

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        timers = self.config.timers
        if timers is not None:
            timers('optimizer-inner-step', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        if not self.is_stub_optimizer:
            self._muonecho_step()
        if timers is not None:
            timers('optimizer-inner-step').stop()

        if timers is not None:
            timers('optimizer-copy-main-to-model-params', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        if not self.is_stub_optimizer:
            self._copy_main_params_to_model_params()
        if timers is not None:
            timers('optimizer-copy-main-to-model-params').stop()

        if timers is not None:
            timers('params-all-gather', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )

        if self.ddp_config.use_custom_fsdp:
            for model_chunk in self.model_chunks:
                model_chunk.start_param_sync()
        else:
            if not self.ddp_config.overlap_param_gather:
                for model_chunk in self.model_chunks:
                    model_chunk.start_param_sync()
        if timers is not None:
            timers('params-all-gather').stop()

        return True


class DistribMuonDistributedOptimizer(DistributedOptimizer):
    """Distributed optimizer for Muon with column-sharded Newton-Schulz."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.ddp_config.use_custom_fsdp:
            raise NotImplementedError(
                "DistribMuonDistributedOptimizer does not support custom FSDP yet."
            )
        if self.config.use_precision_aware_optimizer:
            raise NotImplementedError(
                "DistribMuonDistributedOptimizer does not support precision-aware optimizer."
            )
        if isinstance(self.optimizer, HybridDeviceOptimizer):
            raise NotImplementedError(
                "DistribMuonDistributedOptimizer does not support HybridDeviceOptimizer."
            )
        self._distrib_muon_param_meta: Dict[torch.nn.Parameter, Dict[str, List[int]]] = {}

    def _get_main_param_and_group(self, model_param: torch.nn.Parameter):
        group_index, group_order = self.model_param_group_index_map[model_param]
        group = self.optimizer.param_groups[group_index]
        main_param = group["params"][group_order]
        return main_param, group

    def _get_or_create_momentum(self, main_param: torch.nn.Parameter) -> torch.Tensor:
        state = self.optimizer.state[main_param]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(
                main_param, memory_format=torch.contiguous_format
            )
        return state["momentum_buffer"]

    @staticmethod
    def _even_split(total: int, parts: int) -> List[int]:
        base, rem = divmod(total, parts)
        return [base + (1 if i < rem else 0) for i in range(parts)]

    def _get_distrib_muon_meta(
        self,
        model_param: torch.nn.Parameter,
        buffer: _ParamAndGradBuffer,
        bucket,
    ) -> Dict[str, List[int]]:
        if model_param in self._distrib_muon_param_meta:
            return self._distrib_muon_param_meta[model_param]

        dp_group = self.data_parallel_group
        dp_world_size = dp_group.size()

        m, n = model_param.shape
        gbuf_world_numel = bucket.grad_data.numel()
        assert gbuf_world_numel % dp_world_size == 0
        gbuf_world_range_size = gbuf_world_numel // dp_world_size

        param_world_start, param_world_end, _ = buffer.param_index_map[model_param]
        row_splits: List[int] = []
        for r in range(dp_world_size):
            gbuf_world_start = bucket.offset + r * gbuf_world_range_size
            gbuf_world_end = gbuf_world_start + gbuf_world_range_size

            local_start = max(0, param_world_start - gbuf_world_start)
            local_end = min(gbuf_world_range_size, param_world_end - gbuf_world_start)
            local_numel = local_end - local_start if local_end > local_start else 0
            if local_numel % n != 0:
                raise RuntimeError(
                    "distrib_muon requires row-aligned shards; "
                    f"got local_numel={local_numel} and n={n}."
                )
            row_splits.append(local_numel // n)

        if sum(row_splits) != m:
            raise RuntimeError(
                "distrib_muon requires row-aligned shards; "
                f"got sum(row_splits)={sum(row_splits)} for m={m}."
            )

        col_splits = self._even_split(n, dp_world_size)
        meta = {
            "row_splits": row_splits,
            "col_splits": col_splits,
        }
        self._distrib_muon_param_meta[model_param] = meta
        return meta

    def _row_to_col_block(
        self,
        row_block: torch.Tensor,
        row_splits: List[int],
        col_splits: List[int],
    ) -> torch.Tensor:
        dp_group = self.data_parallel_group
        dp_world_size = dp_group.size()
        if dp_world_size == 1:
            return row_block

        dp_rank = torch.distributed.get_rank(dp_group)
        rows_local, _ = row_block.shape
        cols_local = col_splits[dp_rank]

        send_blocks = []
        col_offset = 0
        for cols in col_splits:
            if cols == 0 or rows_local == 0:
                send_blocks.append(row_block.new_empty((0,), dtype=row_block.dtype))
            else:
                block = row_block[:, col_offset : col_offset + cols]
                send_blocks.append(block.contiguous().view(-1))
            col_offset += cols
        send_buf = torch.cat(send_blocks) if send_blocks else row_block.new_empty((0,))
        input_splits = [rows_local * cols for cols in col_splits]
        output_splits = [rows * cols_local for rows in row_splits]

        recv_buf = row_block.new_empty((sum(output_splits),), dtype=row_block.dtype)
        torch.distributed.all_to_all_single(
            recv_buf,
            send_buf,
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=dp_group,
        )

        blocks = []
        offset = 0
        for rows in row_splits:
            block_numel = rows * cols_local
            if rows == 0 or cols_local == 0:
                block = row_block.new_empty((rows, cols_local), dtype=row_block.dtype)
            else:
                block = recv_buf[offset : offset + block_numel].view(rows, cols_local)
            blocks.append(block)
            offset += block_numel
        if blocks:
            return torch.cat(blocks, dim=0)
        return row_block.new_empty((0, cols_local), dtype=row_block.dtype)

    def _col_to_row_block(
        self,
        col_block: torch.Tensor,
        row_splits: List[int],
        col_splits: List[int],
    ) -> torch.Tensor:
        dp_group = self.data_parallel_group
        dp_world_size = dp_group.size()
        if dp_world_size == 1:
            return col_block

        dp_rank = torch.distributed.get_rank(dp_group)
        rows_local = row_splits[dp_rank]
        _, cols_local = col_block.shape

        send_blocks = []
        row_offset = 0
        for rows in row_splits:
            if rows == 0 or cols_local == 0:
                send_blocks.append(col_block.new_empty((0,), dtype=col_block.dtype))
            else:
                block = col_block[row_offset : row_offset + rows, :]
                send_blocks.append(block.contiguous().view(-1))
            row_offset += rows
        send_buf = torch.cat(send_blocks) if send_blocks else col_block.new_empty((0,))
        input_splits = [rows * cols_local for rows in row_splits]
        output_splits = [rows_local * cols for cols in col_splits]

        recv_buf = col_block.new_empty((sum(output_splits),), dtype=col_block.dtype)
        torch.distributed.all_to_all_single(
            recv_buf,
            send_buf,
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=dp_group,
        )

        blocks = []
        offset = 0
        for cols in col_splits:
            block_numel = rows_local * cols
            if rows_local == 0 or cols == 0:
                block = col_block.new_empty((rows_local, cols), dtype=col_block.dtype)
            else:
                block = recv_buf[offset : offset + block_numel].view(rows_local, cols)
            blocks.append(block)
            offset += block_numel
        if blocks:
            return torch.cat(blocks, dim=1)
        return col_block.new_empty((rows_local, 0), dtype=col_block.dtype)

    def _distributed_zeropower_via_newtonschulz5(
        self,
        g2_row_block: torch.Tensor,
        model_param: torch.nn.Parameter,
        meta: Dict[str, List[int]],
        steps: int,
        ns_compute_dtype: str = "bf16",
    ) -> torch.Tensor:
        m, n = model_param.shape
        row_splits = meta["row_splits"]
        col_splits = meta["col_splits"]
        compute_dtype = _get_muon_ns_compute_dtype(ns_compute_dtype)

        # Follow the same orientation as zeropower_via_newtonschulz5: transpose if m > n.
        if m > n:
            # X = G^T, columns are rows of G.
            x_local = g2_row_block.T.to(compute_dtype)
        else:
            # X = G, redistribute from row-shard to column-shard.
            g2_row_compute = g2_row_block.to(compute_dtype)
            x_local = self._row_to_col_block(g2_row_compute, row_splits, col_splits)

        # Normalize by global Frobenius norm.
        local_norm_sq = (x_local.float().pow(2)).sum()
        torch.distributed.all_reduce(local_norm_sq, group=self.data_parallel_group)
        norm = local_norm_sq.sqrt() + 1e-7
        x_local = (x_local.float() / norm).to(compute_dtype)

        a, b, c = (3.4445, -4.7750, 2.0315)
        for _ in range(steps):
            a_local = x_local @ x_local.T
            a_full = a_local.float()
            torch.distributed.all_reduce(a_full, group=self.data_parallel_group)
            b_full = b * a_full + c * (a_full @ a_full)
            x_local = (a * x_local.float() + b_full @ x_local.float()).to(compute_dtype)

        if m > n:
            return x_local.T
        return self._col_to_row_block(x_local, row_splits, col_splits)

    def _allgather_batched_ns(
        self,
        g2_row_block: torch.Tensor,
        model_param: torch.nn.Parameter,
        meta: Dict[str, List[int]],
        steps: int,
        ns_compute_dtype: str = "bf16",
    ) -> torch.Tensor:
        """All-gather g2 and apply per-expert batched NS for grouped expert params.

        For GroupedMLP expert weights, the 2D parameter layout interleaves expert
        data in memory, making row-sharded distributed NS incorrect (it would mix
        experts during orthogonalization).  Instead, we all-gather the full g2
        matrix, apply per-expert Newton-Schulz locally via the batched routine,
        then extract each rank's row shard from the result.
        """
        dp_group = self.data_parallel_group
        dp_rank = torch.distributed.get_rank(dp_group)
        dp_world_size = dp_group.size()

        m, n = model_param.shape
        row_splits = meta["row_splits"]
        rows_local = row_splits[dp_rank]

        num_local_experts = getattr(model_param, 'num_local_experts')
        expert_inner_shape = getattr(model_param, 'expert_inner_shape')

        # All-gather g2_row across DP ranks.
        # Pad to max_rows so every rank sends the same number of elements.
        max_rows = max(row_splits)
        padded = g2_row_block.new_zeros((max_rows, n))
        if rows_local > 0:
            padded[:rows_local] = g2_row_block
        padded_flat = padded.reshape(-1)

        gathered_flat = g2_row_block.new_empty(dp_world_size * max_rows * n)
        torch.distributed.all_gather_into_tensor(
            gathered_flat, padded_flat, group=dp_group
        )

        # Reassemble full g2 from padded chunks.
        gathered = gathered_flat.view(dp_world_size, max_rows, n)
        parts = []
        for r, rs in enumerate(row_splits):
            if rs > 0:
                parts.append(gathered[r, :rs, :])
        full_g2 = torch.cat(parts, dim=0)  # (m, n)

        # Per-expert batched Newton-Schulz.
        g2_3d = full_g2.reshape(num_local_experts, *expert_inner_shape)
        u_3d = zeropower_via_newtonschulz5_batched(
            g2_3d, steps=steps, compute_dtype=ns_compute_dtype
        )
        u_full = u_3d.reshape(m, n)

        # Extract this rank's row shard.
        row_offset = sum(row_splits[:dp_rank])
        return u_full[row_offset : row_offset + rows_local].contiguous()

    @torch.no_grad()
    def _distrib_muon_step(self):
        dp_group = self.data_parallel_group
        dp_rank = torch.distributed.get_rank(dp_group)

        for buffer in self.buffers:
            for bucket in buffer.buckets:
                for model_param in bucket.params_list:
                    if getattr(model_param, 'is_embedding_or_output_parameter', False):
                        continue
                    if model_param.ndim != 2:
                        continue

                    m, n = model_param.shape
                    meta = self._get_distrib_muon_meta(model_param, buffer, bucket)
                    row_splits = meta["row_splits"]
                    rows_local = row_splits[dp_rank]
                    shard_numel = rows_local * n
                    has_shard = shard_numel > 0

                    if has_shard:
                        if model_param not in self.model_param_group_index_map:
                            raise RuntimeError(
                                "distrib_muon param shard missing from local optimizer state."
                            )
                        main_param, group = self._get_main_param_and_group(model_param)
                        if main_param.numel() != shard_numel:
                            raise RuntimeError(
                                "distrib_muon shard size mismatch; "
                                f"expected {shard_numel}, got {main_param.numel()}."
                            )
                    else:
                        main_param = None
                        group = None

                    # Broadcast hyperparams from the first rank that owns a shard.
                    try:
                        root_rank = row_splits.index(next(r for r in row_splits if r > 0))
                    except StopIteration:
                        raise RuntimeError("distrib_muon requires non-empty row_splits.")

                    hparams = torch.zeros((6,), device=bucket.grad_data.device, dtype=torch.float32)
                    if has_shard:
                        hparams[0] = float(group["lr"])
                        hparams[1] = float(group["weight_decay"])
                        hparams[2] = float(group["momentum"])
                        hparams[3] = 1.0 if group["nesterov"] else 0.0
                        hparams[4] = float(group["ns_steps"])
                        hparams[5] = (
                            1.0 if group.get("ns_compute_dtype", "bf16") == "fp16" else 0.0
                        )
                    root_rank_global = torch.distributed.get_global_rank(dp_group, root_rank)
                    torch.distributed.broadcast(
                        hparams, src=root_rank_global, group=dp_group
                    )

                    lr = float(hparams[0].item())
                    weight_decay = float(hparams[1].item())
                    momentum = float(hparams[2].item())
                    nesterov = bool(hparams[3].item() > 0.5)
                    ns_steps = int(hparams[4].item())
                    ns_compute_dtype = "fp16" if hparams[5].item() > 0.5 else "bf16"
                    use_global_tp_shape = bool(
                        group.get("use_global_tp_shape", False) if has_shard else False
                    )

                    if has_shard:
                        if main_param.grad is None:
                            grad_flat = main_param.new_zeros((shard_numel,), dtype=torch.float32)
                        else:
                            grad_view = main_param.grad.view(-1)
                            grad_flat = (
                                grad_view if grad_view.dtype == torch.float32 else grad_view.float()
                            )
                        mom = self._get_or_create_momentum(main_param)
                        mom_flat = mom.view(-1)

                        mom_flat.mul_(momentum).add_(grad_flat)
                        if nesterov:
                            g2_flat = grad_flat.add(mom_flat, alpha=momentum)
                        else:
                            g2_flat = mom_flat
                        g2_row = g2_flat.view(rows_local, n)
                    else:
                        g2_row = bucket.grad_data.new_zeros(
                            (0, n), dtype=torch.float32, device=bucket.grad_data.device
                        )

                    # For grouped expert params, use all-gather + per-expert
                    # batched NS to avoid cross-expert mixing during
                    # orthogonalization.
                    num_local_experts = getattr(model_param, 'num_local_experts', 0)
                    if num_local_experts > 1:
                        u_row = self._allgather_batched_ns(
                            g2_row, model_param, meta, ns_steps, ns_compute_dtype
                        )
                    else:
                        u_row = self._distributed_zeropower_via_newtonschulz5(
                            g2_row, model_param, meta, ns_steps, ns_compute_dtype
                        )

                    if has_shard:
                        adjusted_lr = adjust_lr_for_muon(
                            lr, model_param, use_global_tp_shape=use_global_tp_shape
                        )
                        if weight_decay != 0.0:
                            main_param.mul_(1 - lr * weight_decay)
                        main_param.add_(u_row.reshape(-1), alpha=-adjusted_lr)

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        """Step the optimizer with ready gradients, return successful."""
        timers = self.config.timers
        if timers is not None:
            timers('optimizer-inner-step', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        if not self.is_stub_optimizer:
            self._distrib_muon_step()
        if timers is not None:
            timers('optimizer-inner-step').stop()

        if timers is not None:
            timers('optimizer-copy-main-to-model-params', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        if not self.is_stub_optimizer:
            self._copy_main_params_to_model_params()
        if timers is not None:
            timers('optimizer-copy-main-to-model-params').stop()

        # Param all-gather (same as DistributedOptimizer).
        if timers is not None:
            timers('params-all-gather', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )

        if self.ddp_config.use_custom_fsdp:
            for model_chunk in self.model_chunks:
                model_chunk.start_param_sync()
        else:
            if not self.ddp_config.overlap_param_gather:
                for model_chunk in self.model_chunks:
                    model_chunk.start_param_sync()
        if timers is not None:
            timers('params-all-gather').stop()

        return True


class MuonPLDistributedOptimizer(DistribMuonDistributedOptimizer):
    """Distributed optimizer for MuonPL with packed dense-only layout."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._muonpl_q_cache: Dict[torch.nn.Parameter, torch.Tensor] = {}
        self._muonpl_q_meta: Dict[torch.nn.Parameter, Dict[str, object]] = {}
        self._muonpl_param_meta: Dict[torch.nn.Parameter, Dict[str, object]] = {}
        self._muonpl_step_idx_by_key: Dict[str, int] = {}
        self._muonpl_param_key_by_param: Dict[torch.nn.Parameter, str] = {}
        self._muonpl_param_by_key: Dict[str, torch.nn.Parameter] = {}
        for gbuf_idx, buffer in enumerate(self.buffers):
            for bucket_idx, bucket in enumerate(buffer.buckets):
                for param_idx, model_param in enumerate(bucket.params_list):
                    if model_param not in self.world_model_param_group_index_map:
                        continue
                    key = f"{gbuf_idx}:{bucket_idx}:{param_idx}"
                    self._muonpl_param_key_by_param[model_param] = key
                    self._muonpl_param_by_key[key] = model_param
        log_single_rank(
            logger,
            WARNING,
            (
                "Using MuonPLDistributedOptimizer "
                f"(optimizer={self.config.optimizer}, dp_world_size={self.data_parallel_group.size()}, "
                f"use_distributed_optimizer={self.config.use_distributed_optimizer})"
            ),
        )
        try:
            self._log_muonpl_path_diagnostics()
        except Exception as exc:
            log_single_rank(
                logger,
                WARNING,
                f"Failed to collect MuonPL path diagnostics: {exc}",
            )

    def _get_muonpl_param_key(self, model_param: torch.nn.Parameter) -> str:
        return self._muonpl_param_key_by_param[model_param]

    def _start_optional_timer(
        self,
        name: str,
        *,
        log_level: int = 1,
    ):
        timers = self.config.timers
        if timers is None:
            return None
        timer = timers(name, log_level=log_level)
        timer.start()
        return timer

    @staticmethod
    def _stop_optional_timer(timer) -> None:
        if timer is not None:
            timer.stop()

    @staticmethod
    def _format_muonpl_shape_counter(shape_counter: Counter) -> str:
        if not shape_counter:
            return "none"
        items = sorted(shape_counter.items(), key=lambda item: (-item[1], item[0]))
        return ", ".join(
            f"{rows}x{cols} x{count}"
            for (rows, cols), count in items
        )

    def _log_muonpl_path_diagnostics(self) -> None:
        direct_shapes: Counter = Counter()
        deferred_shapes: Counter = Counter()
        direct_params = 0
        deferred_params = 0
        direct_numel = 0
        deferred_numel = 0

        for buffer in self.buffers:
            for bucket in buffer.buckets:
                for model_param in bucket.params_list:
                    if model_param not in self._muonpl_param_key_by_param:
                        continue

                    meta = self._get_muonpl_meta(model_param, buffer, bucket)
                    logical_shape = tuple(int(dim) for dim in meta["logical_local_shape"])
                    packed_rows, packed_cols = meta["packed_shape"]
                    local_numel = int(packed_rows) * int(packed_cols)
                    if muonpl_offstep_uses_deferred_apply(logical_shape):
                        deferred_params += 1
                        deferred_numel += local_numel
                        deferred_shapes[logical_shape] += 1
                    else:
                        direct_params += 1
                        direct_numel += local_numel
                        direct_shapes[logical_shape] += 1

        log_single_rank(
            logger,
            INFO,
            (
                "muonpl path diagnostics - "
                f"direct(params={direct_params}, local_numel={direct_numel}, "
                f"logical_shapes={self._format_muonpl_shape_counter(direct_shapes)}), "
                f"deferred(params={deferred_params}, local_numel={deferred_numel}, "
                f"logical_shapes={self._format_muonpl_shape_counter(deferred_shapes)})"
            ),
        )

    def _infer_common_muonpl_step_idx(self) -> int:
        steps = []
        for state in self.optimizer.state.values():
            if not isinstance(state, dict) or "step" not in state:
                continue
            step = state["step"]
            if torch.is_tensor(step):
                step = step.item()
            steps.append(int(step))
        if not steps:
            return 0
        first_step = steps[0]
        assert all(step == first_step for step in steps), f"muonpl steps: {steps}"
        return first_step

    def _ensure_muonpl_step_indices(self):
        if self._muonpl_step_idx_by_key:
            return
        common_step = self._infer_common_muonpl_step_idx()
        for key in self._muonpl_param_by_key:
            self._muonpl_step_idx_by_key[key] = common_step

    def _get_muonpl_step_idx(self, model_param: torch.nn.Parameter) -> int:
        self._ensure_muonpl_step_indices()
        return int(self._muonpl_step_idx_by_key.get(self._get_muonpl_param_key(model_param), 0))

    def _set_muonpl_step_idx(self, model_param: torch.nn.Parameter, step_idx: int):
        self._muonpl_step_idx_by_key[self._get_muonpl_param_key(model_param)] = int(step_idx)

    @staticmethod
    def _get_muonpl_packed_shape(model_param: torch.nn.Parameter) -> Tuple[int, int]:
        packed_shape = getattr(model_param, "muonpl_packed_shape", None)
        if packed_shape is not None:
            return tuple(int(dim) for dim in packed_shape)
        return tuple(int(dim) for dim in model_param.shape)

    def _get_muonpl_tp_info(
        self, model_param: torch.nn.Parameter
    ) -> Tuple[bool, int, Optional[torch.distributed.ProcessGroup]]:
        if not getattr(model_param, "tensor_model_parallel", False):
            return False, 1, None
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return False, 1, None
        try:
            tp_world_size = int(parallel_state.get_tensor_model_parallel_world_size())
        except Exception:
            return False, 1, None
        if tp_world_size <= 1:
            return False, 1, None

        partition_dim = int(getattr(model_param, "partition_dim", -1))
        if not (0 <= partition_dim < 2):
            return False, 1, None

        global_shape = [int(model_param.shape[0]), int(model_param.shape[1])]
        global_shape[partition_dim] *= tp_world_size
        canonical_second_dim = 1 if global_shape[0] <= global_shape[1] else 0
        if partition_dim != canonical_second_dim:
            return False, 1, None
        return True, tp_world_size, parallel_state.get_tensor_model_parallel_group()

    def _get_muonpl_meta(
        self,
        model_param: torch.nn.Parameter,
        buffer: _ParamAndGradBuffer,
        bucket,
    ) -> Dict[str, object]:
        if model_param in self._muonpl_param_meta:
            return self._muonpl_param_meta[model_param]

        dp_group = self.data_parallel_group
        dp_world_size = dp_group.size()
        packed_rows, packed_cols = self._get_muonpl_packed_shape(model_param)
        gbuf_world_numel = bucket.grad_data.numel()
        assert gbuf_world_numel % dp_world_size == 0
        gbuf_world_range_size = gbuf_world_numel // dp_world_size

        param_world_start, param_world_end, _ = buffer.param_index_map[model_param]
        row_splits: List[int] = []
        for rank in range(dp_world_size):
            gbuf_world_start = bucket.offset + rank * gbuf_world_range_size
            gbuf_world_end = gbuf_world_start + gbuf_world_range_size
            local_start = max(0, param_world_start - gbuf_world_start)
            local_end = min(gbuf_world_range_size, param_world_end - gbuf_world_start)
            local_numel = local_end - local_start if local_end > local_start else 0
            if local_numel % packed_cols != 0:
                raise RuntimeError(
                    "muonpl requires packed row-aligned shards; "
                    f"got local_numel={local_numel} and packed_cols={packed_cols}."
                )
            row_splits.append(local_numel // packed_cols)

        if sum(row_splits) != packed_rows:
            raise RuntimeError(
                "muonpl packed row splits do not cover the full parameter; "
                f"got sum(row_splits)={sum(row_splits)} for packed_rows={packed_rows}."
            )

        tp_sharded, tp_world_size, tp_group = self._get_muonpl_tp_info(model_param)
        logical_rows = packed_cols
        logical_cols = packed_rows
        meta = {
            "row_splits": row_splits,
            "packed_shape": (packed_rows, packed_cols),
            "logical_local_shape": (logical_rows, logical_cols),
            "transposed_packed": bool(getattr(model_param, "muonpl_transposed_packed", False)),
            "tp_sharded": tp_sharded,
            "tp_world_size": tp_world_size,
            "tp_group": tp_group,
        }
        self._muonpl_param_meta[model_param] = meta
        return meta

    def _expected_q_meta(
        self,
        model_param: torch.nn.Parameter,
        *,
        use_distributed_q: bool,
    ) -> Dict[str, object]:
        packed_cols = self._get_muonpl_packed_shape(model_param)[1]
        meta = {
            "shape": (packed_cols, packed_cols),
            "distributed_q": bool(use_distributed_q),
        }
        if use_distributed_q:
            meta["row_splits"] = self._even_split(
                packed_cols, self.data_parallel_group.size()
            )
        return meta

    def _has_valid_q_cache(
        self,
        model_param: torch.nn.Parameter,
        *,
        use_distributed_q: bool,
    ) -> bool:
        q_cache = self._muonpl_q_cache.get(model_param)
        q_meta = self._muonpl_q_meta.get(model_param)
        if q_cache is None or q_meta is None:
            return False

        expected = self._expected_q_meta(
            model_param,
            use_distributed_q=use_distributed_q,
        )
        if q_meta.get("shape") != expected["shape"]:
            return False
        if q_meta.get("distributed_q") != expected["distributed_q"]:
            return False

        packed_cols = expected["shape"][1]
        if use_distributed_q:
            row_splits = expected["row_splits"]
            dp_rank = torch.distributed.get_rank(self.data_parallel_group)
            return tuple(q_cache.shape) == (row_splits[dp_rank], packed_cols)
        return tuple(q_cache.shape) == (packed_cols, packed_cols)

    def _store_q_cache(
        self,
        model_param: torch.nn.Parameter,
        q_full: torch.Tensor,
        *,
        use_distributed_q: bool,
    ) -> None:
        q_full = q_full.to(dtype=torch.float32)
        expected = self._expected_q_meta(model_param, use_distributed_q=use_distributed_q)
        if use_distributed_q:
            row_splits = expected["row_splits"]
            dp_rank = torch.distributed.get_rank(self.data_parallel_group)
            row_offset = sum(row_splits[:dp_rank])
            rows_local = row_splits[dp_rank]
            q_store = q_full[row_offset : row_offset + rows_local].contiguous()
        else:
            q_store = q_full.contiguous()
        self._muonpl_q_cache[model_param] = q_store
        self._muonpl_q_meta[model_param] = expected

    def _get_full_q_cache(
        self,
        model_param: torch.nn.Parameter,
        *,
        use_distributed_q: bool,
    ) -> torch.Tensor:
        if not self._has_valid_q_cache(model_param, use_distributed_q=use_distributed_q):
            raise RuntimeError("MuonPL q_cache is invalid or missing.")

        q_cache = self._muonpl_q_cache[model_param]
        if not use_distributed_q:
            return q_cache.float()

        timer = self._start_optional_timer("muonpl-q-cache-allgather")
        row_splits = self._muonpl_q_meta[model_param]["row_splits"]
        dp_group = self.data_parallel_group
        dp_rank = torch.distributed.get_rank(dp_group)
        dp_world_size = dp_group.size()
        max_rows = max(row_splits)
        _, packed_cols = self._muonpl_q_meta[model_param]["shape"]

        padded = q_cache.new_zeros((max_rows, packed_cols))
        rows_local = row_splits[dp_rank]
        if rows_local > 0:
            padded[:rows_local].copy_(q_cache)
        padded_flat = padded.reshape(-1)
        gathered_flat = q_cache.new_empty(dp_world_size * max_rows * packed_cols)
        dist_all_gather_func(gathered_flat, padded_flat, group=dp_group)

        gathered = gathered_flat.view(dp_world_size, max_rows, packed_cols)
        parts = []
        for rank, rows in enumerate(row_splits):
            if rows > 0:
                parts.append(gathered[rank, :rows, :])
        if parts:
            full_q = torch.cat(parts, dim=0).float()
        else:
            full_q = q_cache.new_empty((0, packed_cols), dtype=torch.float32)
        self._stop_optional_timer(timer)
        return full_q

    def _allgather_full_row_block(
        self,
        row_block: torch.Tensor,
        row_splits: List[int],
        packed_cols: int,
    ) -> torch.Tensor:
        dp_group = self.data_parallel_group
        dp_rank = torch.distributed.get_rank(dp_group)
        dp_world_size = dp_group.size()
        max_rows = max(row_splits)
        rows_local = row_splits[dp_rank]

        padded = row_block.new_zeros((max_rows, packed_cols))
        if rows_local > 0:
            padded[:rows_local].copy_(row_block)
        padded_flat = padded.reshape(-1)
        gathered_flat = row_block.new_empty(dp_world_size * max_rows * packed_cols)
        dist_all_gather_func(gathered_flat, padded_flat, group=dp_group)

        gathered = gathered_flat.view(dp_world_size, max_rows, packed_cols)
        parts = []
        for rank, rows in enumerate(row_splits):
            if rows > 0:
                parts.append(gathered[rank, :rows, :])
        if parts:
            return torch.cat(parts, dim=0)
        return row_block.new_empty((0, packed_cols))

    def _row_block_to_canonical_local_block(
        self,
        row_block: torch.Tensor,
        model_param: torch.nn.Parameter,
        meta: Dict[str, object],
    ) -> torch.Tensor:
        del model_param, meta
        return row_block.transpose(0, 1).contiguous()

    def _canonical_local_block_to_row_block(
        self,
        canonical_block: torch.Tensor,
        model_param: torch.nn.Parameter,
        meta: Dict[str, object],
    ) -> torch.Tensor:
        del model_param, meta
        return canonical_block.transpose(0, 1).contiguous()

    def _get_muonpl_hparams(self, model_param: torch.nn.Parameter) -> Dict[str, object]:
        group = self._get_world_group_for_model_param(model_param)
        offstep_schedule = str(group.get("offstep_schedule", "345"))
        if offstep_schedule not in MUONPL_OFFSTEP_SCHEDULES:
            raise ValueError(
                "MuonPL off-step schedule must be one of: "
                f"{', '.join(sorted(MUONPL_OFFSTEP_SCHEDULES))}"
            )
        return {
            "lr": float(group["lr"]),
            "weight_decay": float(group["weight_decay"]),
            "momentum": float(group["momentum"]),
            "nesterov": bool(group["nesterov"]),
            "refresh_period": int(group["refresh_period"]),
            "c2": float(group.get("c2", DEFAULT_MUONPL_C2)),
            "stage_indices": MUONPL_OFFSTEP_SCHEDULES[offstep_schedule],
            "use_distributed_q": bool(group.get("use_distributed_q", False)),
            "use_global_tp_shape": bool(group.get("use_global_tp_shape", False)),
        }

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._muonpl_q_cache.clear()
        self._muonpl_q_meta.clear()
        self._muonpl_step_idx_by_key.clear()

    @torch.no_grad()
    def _apply_muonpl_right_factor(
        self,
        row_block: torch.Tensor,
        right_factor: torch.Tensor,
    ) -> torch.Tensor:
        if row_block.numel() == 0:
            return row_block.new_empty((row_block.size(0), right_factor.size(1)), dtype=torch.float32)
        compute_dtype = _get_low_precision_compute_dtype(row_block)
        left_compute = row_block if row_block.dtype == compute_dtype else row_block.to(compute_dtype)
        right_compute = (
            right_factor if right_factor.dtype == compute_dtype else right_factor.to(compute_dtype)
        )
        return (left_compute @ right_compute).to(torch.float32)

    @torch.no_grad()
    def _get_muonpl_batched_gram_chunk_size(self, matrix_dim: int) -> int:
        per_record_numel = max(int(matrix_dim) * int(matrix_dim), 1)
        return max(1, MUONPL_BATCHED_GRAM_MAX_NUMEL // per_record_numel)

    @torch.no_grad()
    def _prepare_muonpl_step_records(self) -> List[Dict[str, object]]:
        dp_group = self.data_parallel_group
        dp_rank = torch.distributed.get_rank(dp_group)
        self._ensure_muonpl_step_indices()
        records: List[Dict[str, object]] = []

        for buffer in self.buffers:
            for bucket in buffer.buckets:
                for model_param in bucket.params_list:
                    if model_param not in self.world_model_param_group_index_map:
                        continue
                    if model_param not in self._muonpl_param_key_by_param:
                        continue

                    meta = self._get_muonpl_meta(model_param, buffer, bucket)
                    row_splits = meta["row_splits"]
                    _, packed_cols = meta["packed_shape"]
                    rows_local = row_splits[dp_rank]
                    shard_numel = rows_local * packed_cols
                    has_shard = shard_numel > 0 and model_param in self.model_param_group_index_map
                    hparams = self._get_muonpl_hparams(model_param)
                    step_idx = self._get_muonpl_step_idx(model_param)

                    if has_shard:
                        main_param, _ = self._get_main_param_and_group(model_param)
                        if main_param.numel() != shard_numel:
                            raise RuntimeError(
                                "muonpl shard size mismatch; "
                                f"expected {shard_numel}, got {main_param.numel()}."
                            )
                        grad_flat = (
                            main_param.grad.view(-1).float()
                            if main_param.grad is not None
                            else main_param.new_zeros((shard_numel,), dtype=torch.float32)
                        )
                        mom = self._get_or_create_momentum(main_param)
                        mom_flat = mom.view(-1)
                        mom_flat.mul_(hparams["momentum"]).add_(grad_flat)
                        if hparams["nesterov"]:
                            update_source_row = grad_flat.add(mom_flat, alpha=hparams["momentum"])
                        else:
                            update_source_row = mom_flat
                        update_source_row = update_source_row.view(rows_local, packed_cols)
                    else:
                        main_param = None
                        update_source_row = bucket.grad_data.new_zeros(
                            (0, packed_cols), dtype=torch.float32, device=bucket.grad_data.device
                        )

                    # Keep the hot path in row-block layout and only rebuild canonical
                    # orientation when the direct suffix path needs a full logical X.
                    records.append(
                        {
                            "model_param": model_param,
                            "main_param": main_param,
                            "has_shard": has_shard,
                            "meta": meta,
                            "hparams": hparams,
                            "step_idx": step_idx,
                            "row_block": update_source_row,
                        }
                    )

        return records

    @torch.no_grad()
    def _run_muonpl_refresh(self, records: List[Dict[str, object]]) -> None:
        if not records:
            return

        refresh_timer = self._start_optional_timer("muonpl-refresh")
        grouped_records: Dict[Tuple[int, float, int, int], List[Dict[str, object]]] = {}
        for record in records:
            meta = record["meta"]
            hparams = record["hparams"]
            tp_group = meta["tp_group"]
            key = (
                int(meta["logical_local_shape"][0]),
                float(hparams["c2"]),
                int(meta["tp_world_size"]),
                0 if tp_group is None else id(tp_group),
            )
            grouped_records.setdefault(key, []).append(record)

        for grouped in grouped_records.values():
            matrix_dim = int(grouped[0]["meta"]["logical_local_shape"][0])
            chunk_size = self._get_muonpl_batched_gram_chunk_size(matrix_dim)
            for chunk_start in range(0, len(grouped), chunk_size):
                chunk = grouped[chunk_start : chunk_start + chunk_size]
                gram_timer = self._start_optional_timer("muonpl-refresh-gram")
                gram0_batch = torch.stack(
                    [
                        record["row_block"].transpose(0, 1) @ record["row_block"]
                        for record in chunk
                    ],
                    dim=0,
                )
                torch.distributed.all_reduce(gram0_batch, group=self.data_parallel_group)
                if chunk[0]["meta"]["tp_sharded"]:
                    torch.distributed.all_reduce(gram0_batch, group=chunk[0]["meta"]["tp_group"])
                self._stop_optional_timer(gram_timer)

                ns_apply_timer = self._start_optional_timer("muonpl-refresh-ns-apply")
                q_batch, rho_batch = refresh_shared_left_factor_from_gram0_batched(
                    gram0_batch,
                    c2=chunk[0]["hparams"]["c2"],
                )
                for idx, record in enumerate(chunk):
                    q_full = q_batch[idx]
                    rho = rho_batch[idx]
                    self._store_q_cache(
                        record["model_param"],
                        q_full,
                        use_distributed_q=record["hparams"]["use_distributed_q"],
                    )
                    record["update_row"] = self._apply_muonpl_right_factor(
                        record["row_block"],
                        q_full.transpose(0, 1) / rho,
                    )
                self._stop_optional_timer(ns_apply_timer)
        self._stop_optional_timer(refresh_timer)

    @torch.no_grad()
    def _compute_muonpl_direct_offstep_update(
        self,
        record: Dict[str, object],
    ) -> torch.Tensor:
        meta = record["meta"]
        hparams = record["hparams"]
        dp_rank = torch.distributed.get_rank(self.data_parallel_group)

        qm_timer = self._start_optional_timer("muonpl-offstep-direct-qm")
        x_local_row = self._apply_muonpl_right_factor(
            record["row_block"], record["q_full"].transpose(0, 1)
        )
        self._stop_optional_timer(qm_timer)
        allgather_timer = self._start_optional_timer("muonpl-offstep-direct-fullx-allgather")
        full_row_block = self._allgather_full_row_block(
            x_local_row,
            meta["row_splits"],
            int(meta["logical_local_shape"][0]),
        )
        self._stop_optional_timer(allgather_timer)
        full_x = full_row_block.transpose(0, 1).contiguous()
        suffix_timer = self._start_optional_timer("muonpl-offstep-direct-suffix")
        full_update = offstep_tp_suffix_from_x(
            full_x,
            # MuonPL off-step normalization already uses the TP-local logical block.
            # Keep the suffix scaling neutral in distributed MuonPL.
            tp_world_size=1,
            c2=hparams["c2"],
            stage_indices=hparams["stage_indices"],
        )
        self._stop_optional_timer(suffix_timer)
        col_offset = sum(meta["row_splits"][:dp_rank])
        cols_local = meta["row_splits"][dp_rank]
        return full_update[:, col_offset : col_offset + cols_local].transpose(0, 1).contiguous()

    @torch.no_grad()
    def _run_muonpl_offstep(self, records: List[Dict[str, object]]) -> None:
        if not records:
            return

        offstep_timer = self._start_optional_timer("muonpl-offstep")
        deferred_records: List[Dict[str, object]] = []
        direct_records: List[Dict[str, object]] = []
        for record in records:
            record["q_full"] = self._get_full_q_cache(
                record["model_param"],
                use_distributed_q=record["hparams"]["use_distributed_q"],
            )
            if muonpl_offstep_uses_deferred_apply(record["meta"]["logical_local_shape"]):
                deferred_records.append(record)
            else:
                direct_records.append(record)

        grouped_records: Dict[Tuple[int, float, Tuple[int, ...], int], List[Dict[str, object]]] = {}
        for record in deferred_records:
            meta = record["meta"]
            hparams = record["hparams"]
            key = (
                int(meta["logical_local_shape"][0]),
                float(hparams["c2"]),
                tuple(int(stage) for stage in hparams["stage_indices"]),
                int(meta["tp_world_size"]),
            )
            grouped_records.setdefault(key, []).append(record)

        deferred_timer = self._start_optional_timer("muonpl-offstep-deferred")
        for grouped in grouped_records.values():
            matrix_dim = int(grouped[0]["meta"]["logical_local_shape"][0])
            chunk_size = self._get_muonpl_batched_gram_chunk_size(matrix_dim)
            for chunk_start in range(0, len(grouped), chunk_size):
                chunk = grouped[chunk_start : chunk_start + chunk_size]
                gram_timer = self._start_optional_timer("muonpl-offstep-deferred-gram")
                gram_m_batch = torch.stack(
                    [
                        record["row_block"].transpose(0, 1) @ record["row_block"]
                        for record in chunk
                    ],
                    dim=0,
                )
                q_batch = torch.stack([record["q_full"] for record in chunk], dim=0)
                torch.distributed.all_reduce(gram_m_batch, group=self.data_parallel_group)
                self._stop_optional_timer(gram_timer)
                factor_apply_timer = self._start_optional_timer(
                    "muonpl-offstep-deferred-factor-apply"
                )
                left_factor_batch = offstep_tp_suffix_deferred_factor_from_gram_batched(
                    gram_m_batch,
                    q_cache=q_batch,
                    # MuonPL off-step normalization already uses the TP-local logical block.
                    # Keep the suffix scaling neutral in distributed MuonPL.
                    tp_world_size=1,
                    c2=chunk[0]["hparams"]["c2"],
                    stage_indices=chunk[0]["hparams"]["stage_indices"],
                )
                for idx, record in enumerate(chunk):
                    record["update_row"] = self._apply_muonpl_right_factor(
                        record["row_block"],
                        left_factor_batch[idx].transpose(0, 1),
                    )
                self._stop_optional_timer(factor_apply_timer)
        self._stop_optional_timer(deferred_timer)

        direct_timer = self._start_optional_timer("muonpl-offstep-direct")
        for record in direct_records:
            record["update_row"] = self._compute_muonpl_direct_offstep_update(record)
        self._stop_optional_timer(direct_timer)
        self._stop_optional_timer(offstep_timer)

    @torch.no_grad()
    def _apply_muonpl_step_records(self, records: List[Dict[str, object]]) -> None:
        writeback_timer = self._start_optional_timer("muonpl-writeback")
        for record in records:
            model_param = record["model_param"]
            hparams = record["hparams"]
            step_idx = int(record["step_idx"])
            update_row = record["update_row"]

            if record["has_shard"]:
                main_param = record["main_param"]
                adjusted_lr = adjust_lr_for_muon(
                    hparams["lr"],
                    model_param,
                    use_global_tp_shape=muonpl_lr_scaling_uses_global_tp_shape(
                        bool(record.get("refresh_now", False))
                    ),
                )
                if hparams["weight_decay"] != 0.0:
                    main_param.mul_(1 - hparams["lr"] * hparams["weight_decay"])
                main_param.add_(update_row.reshape(-1), alpha=-adjusted_lr)
                self.optimizer.state[main_param]["step"] = step_idx + 1

            self._set_muonpl_step_idx(model_param, step_idx + 1)
        self._stop_optional_timer(writeback_timer)

    @torch.no_grad()
    def _muonpl_step(self):
        records = self._prepare_muonpl_step_records()
        refresh_records: List[Dict[str, object]] = []
        offstep_records: List[Dict[str, object]] = []

        for record in records:
            refresh_now = (
                not self._has_valid_q_cache(
                    record["model_param"],
                    use_distributed_q=record["hparams"]["use_distributed_q"],
                )
            ) or (record["step_idx"] % record["hparams"]["refresh_period"] == 0)
            record["refresh_now"] = refresh_now
            if refresh_now:
                refresh_records.append(record)
            else:
                offstep_records.append(record)

        self._run_muonpl_refresh(refresh_records)
        self._run_muonpl_offstep(offstep_records)
        self._apply_muonpl_step_records(records)

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        timers = self.config.timers
        if timers is not None:
            timers('optimizer-inner-step', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        if not self.is_stub_optimizer:
            self._muonpl_step()
        if timers is not None:
            timers('optimizer-inner-step').stop()

        if timers is not None:
            timers('optimizer-copy-main-to-model-params', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        if not self.is_stub_optimizer:
            self._copy_main_params_to_model_params()
        if timers is not None:
            timers('optimizer-copy-main-to-model-params').stop()

        if timers is not None:
            timers('params-all-gather', log_level=1).start(
                barrier=self.config.barrier_with_L1_time
            )
        if self.ddp_config.use_custom_fsdp:
            for model_chunk in self.model_chunks:
                model_chunk.start_param_sync()
        else:
            if not self.ddp_config.overlap_param_gather:
                for model_chunk in self.model_chunks:
                    model_chunk.start_param_sync()
        if timers is not None:
            timers('params-all-gather').stop()

        return True
