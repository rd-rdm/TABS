# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Megatron distributed optimizer."""


import itertools
import math
from collections import Counter
from dataclasses import dataclass, replace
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
from .optimizer import MixedPrecisionOptimizer, _zero_grad_group_helper
from .optimizer_config import OptimizerConfig
from .muon import (
    _get_muon_ns_compute_dtype,
    _get_tp_group_and_rank,
    adjust_lr_for_muon,
    apply_muon_update,
    compute_muon_update_and_lr,
    get_or_create_fp32_momentum_buffer,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
)
from .muon_owner_route import (
    _batch_route_full_from_owners,
    _batch_route_shards_to_owners,
    _build_param_shard_ranges,
    _estimate_ns_cost,
    _owner_plan_digest,
    _route_full_from_owner,
    _route_shard_to_owner,
)
from .muon_layer_wise import (
    _compute_muon_layer_wise_layout,
    _get_muon_layer_wise_owner_map,
)

logger = getLogger(__name__)
MUON_OWNER_ROUTE_STATE_VERSION = 1


@dataclass(frozen=True)
class _MuonOwnerRouteEntry:
    """One complete TP-local Muon parameter's muon_zero_v2 routing plan."""

    key: str
    name: str
    model_param: torch.nn.Parameter
    gbuf_idx: int
    bucket_idx: int
    owner_rank: int
    shard_ranges: Tuple[Tuple[int, int], ...]
    local_shape: Tuple[int, int]
    global_shape: Tuple[int, int]
    tensor_parallel: bool
    partition_dim: int
    tp_world_size: int
    estimated_ns_cost: int
    max_single_matrix_cost: int
    logical_matrix_count: int


@dataclass(frozen=True)
class _MuonLayerWiseEntry:
    """One complete TP-local Muon parameter in a muon_zero_v3 aligned buffer."""

    key: str
    name: str
    model_param: torch.nn.Parameter
    gbuf_idx: int
    bucket_idx: int
    owner_rank: int
    param_start: int
    param_end: int
    local_shape: Tuple[int, int]
    global_shape: Tuple[int, int]
    tensor_parallel: bool
    partition_dim: int
    tp_world_size: int
    estimated_ns_cost: int
    max_single_matrix_cost: int
    logical_matrix_count: int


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
        return model_param.detach()

    @classmethod
    def _get_packed_model_grad_view(cls, model_param: torch.nn.Parameter) -> torch.Tensor:
        return model_param.main_grad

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

        state_keys = self._get_optimizer_state_keys()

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


class MuonDistributedOptimizer(DistributedOptimizer):
    """Distributed Muon with baseline and opt-in muon_zero_v2 owner routing."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._muon_ns_input_dump_states = {}
        self._muon_orthogonalization_stats: Dict[str, Dict[str, object]] = {}
        self._muon_diagnostics_logged = False
        self._muon_owner_route_enabled = False
        self._muon_owner_route_entries: List[_MuonOwnerRouteEntry] = []
        self._muon_owner_momentum_by_key: Dict[str, torch.Tensor] = {}
        self._muon_owner_momentum_initialized = set()
        self._muon_owner_route_plan_digest = ""
        self._muon_owner_route_transport_stats = Counter()
        self._muon_owner_route_dp_global_ranks = ()
        self._muon_layer_wise_enabled = False
        self._muon_layer_wise_entries: List[_MuonLayerWiseEntry] = []
        self._muon_layer_wise_plan_digest = ""
        if self.is_stub_optimizer:
            return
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
        self._muon_owner_route_enabled = bool(self.config.muon_owner_route)
        self._muon_layer_wise_enabled = bool(
            self.config.use_layer_wise_distributed_optimizer
        )
        if self._muon_layer_wise_enabled:
            self._build_muon_layer_wise_plan()
        elif self._muon_owner_route_enabled:
            self._muon_owner_route_dp_global_ranks = tuple(
                int(rank)
                for rank in torch.distributed.get_process_group_ranks(
                    self.data_parallel_group
                )
            )
            self._build_muon_owner_route_plan()
        log_single_rank(
            logger,
            WARNING,
            (
                f"Using {self.__class__.__name__} "
                f"(optimizer={self.config.optimizer}, "
                f"dp_world_size={self.data_parallel_group.size()}, "
                f"use_distributed_optimizer={self.config.use_distributed_optimizer}, "
                f"muon_owner_route={self._muon_owner_route_enabled}, "
                f"muon_layer_wise={self._muon_layer_wise_enabled})"
            ),
        )

    @staticmethod
    def _start_optional_muon_timer(timers, name: str):
        if timers is None:
            return None
        timer = timers(name, log_level=1)
        timer.start()
        return timer

    @staticmethod
    def _stop_optional_muon_timer(timer) -> None:
        if timer is not None:
            timer.stop()

    def _get_muon_param_identity(self, model_param: torch.nn.Parameter) -> str:
        # ``model_param_gbuf_map`` contains only params intersecting this DP
        # rank's elementwise shard. Owner-aligned layout deliberately leaves a
        # whole parameter absent on every non-owner, so identity must come from
        # world-visible DDP metadata instead of the local optimizer range map.
        matches = [
            (gbuf_idx, buffer)
            for gbuf_idx, buffer in enumerate(self.buffers)
            if model_param in buffer.param_index_map
        ]
        if len(matches) != 1:
            raise RuntimeError(
                "Muon parameter must occur in exactly one distributed buffer; "
                f"found={len(matches)}, shape={tuple(model_param.shape)}."
            )
        gbuf_idx, buffer = matches[0]
        _, _, bucket_idx = buffer.param_index_map[model_param]
        name = buffer.param_to_name.get(model_param)
        if not name:
            raise RuntimeError(
                "Muon owner routing requires a stable model parameter name; "
                f"missing for gbuf={gbuf_idx}, bucket={bucket_idx}, "
                f"shape={tuple(model_param.shape)}."
            )
        return f"{gbuf_idx}:{bucket_idx}:{name}"

    @staticmethod
    def _get_muon_logical_shapes(
        model_param: torch.nn.Parameter, group: Dict, *, global_tp_shape: bool
    ) -> List[Tuple[str, Tuple[int, int]]]:
        local_shape = tuple(int(dim) for dim in model_param.shape)
        if len(local_shape) != 2:
            raise RuntimeError(
                f"Muon owner routing only supports 2D parameters, got {local_shape}."
            )

        tp_world_size = 1
        partition_dim = int(getattr(model_param, "partition_dim", -1))
        if global_tp_shape and getattr(model_param, "tensor_model_parallel", False):
            _, tp_world_size, _ = _get_tp_group_and_rank(model_param)
            if tp_world_size > 1 and not 0 <= partition_dim < 2:
                raise RuntimeError(
                    "Tensor-parallel Muon parameter has invalid partition metadata: "
                    f"shape={local_shape}, partition_dim={partition_dim}, tp_size={tp_world_size}."
                )

        def make_global(shape):
            shape = [int(shape[0]), int(shape[1])]
            if tp_world_size > 1:
                shape[partition_dim] *= tp_world_size
            return tuple(shape)

        if getattr(model_param, "is_qkv", False) and not group.get("ns_fused_qkv", True):
            split_shapes = getattr(model_param, "qkv_split_shapes", None)
            if split_shapes is None or len(split_shapes) != 3:
                raise RuntimeError(
                    "Split-QKV Muon owner routing requires exactly three qkv_split_shapes."
                )
            split_shapes = tuple(int(dim) for dim in split_shapes)
            fused_width = sum(split_shapes)
            if fused_width <= 0 or local_shape[0] % fused_width != 0:
                raise RuntimeError(
                    "Invalid split-QKV metadata for Muon owner routing: "
                    f"shape={local_shape}, qkv_split_shapes={split_shapes}."
                )
            query_groups = local_shape[0] // fused_width
            tags = ("q", "k", "v")
            return [
                (tag, make_global((query_groups * split, local_shape[1])))
                for tag, split in zip(tags, split_shapes)
            ]

        num_local_experts = int(getattr(model_param, "num_local_experts", 0))
        if num_local_experts > 1:
            expert_shape = getattr(model_param, "expert_inner_shape", None)
            if expert_shape is None or len(expert_shape) != 2:
                raise RuntimeError(
                    "Grouped-expert Muon owner routing requires a 2D expert_inner_shape."
                )
            return [
                (f"expert_{idx}", make_global(tuple(int(dim) for dim in expert_shape)))
                for idx in range(num_local_experts)
            ]

        return [("matrix", make_global(local_shape))]

    def _validate_muon_owner_route_plan_digest(
        self,
        digest: str,
        group: Optional[torch.distributed.ProcessGroup],
        group_name: str,
        device: torch.device,
    ) -> None:
        if group is None or torch.distributed.get_world_size(group) <= 1:
            return
        digest_tensor = torch.tensor(
            list(bytes.fromhex(digest)), dtype=torch.int64, device=device
        )
        gathered = [torch.empty_like(digest_tensor) for _ in range(group.size())]
        torch.distributed.all_gather(gathered, digest_tensor, group=group)
        if any(not torch.equal(peer, digest_tensor) for peer in gathered):
            raise RuntimeError(
                "Muon owner-route plan or TP metadata differs across "
                f"{group_name} ranks (local digest={digest})."
            )

    def _build_muon_owner_route_plan(self) -> None:
        """Build muon_zero_v2 routes with the exact muon_zero_v3 NVIDIA-LPT owner map.

        muon_zero_v2 keeps the ordinary elementwise DDP layout and explicit P2P
        routing, but its owner choice is computed from the prospective muon_zero_v3
        layout. This keeps the two muon_zero versions as a clean transport/layout ablation:
        every complete TP-local matrix is assigned to the same DP rank.
        """
        dp_world_size = self.data_parallel_group.size()
        dp_rank = torch.distributed.get_rank(self.data_parallel_group)
        entries = []
        digest_entries = []
        tp_group = None
        tp_group_world_size = None

        for gbuf_idx, buffer in enumerate(self.buffers):
            canonical_params = [
                param
                for param in buffer.params
                if param in self.world_model_param_group_index_map
            ]
            if not canonical_params:
                continue
            canonical_layout = _compute_muon_layer_wise_layout(
                canonical_params,
                getattr(buffer, "requested_bucket_size", None),
                dp_world_size,
                pad_for_high_nccl_busbw=(
                    buffer.ddp_config.pad_buckets_for_high_nccl_busbw
                ),
            )
            canonical_owner_map = _get_muon_layer_wise_owner_map(canonical_layout)

            for bucket_idx, bucket in enumerate(buffer.buckets):
                world_params = [
                    param
                    for param in bucket.params_list
                    if param in self.world_model_param_group_index_map
                ]
                if not world_params:
                    continue

                for model_param in world_params:
                    key = self._get_muon_param_identity(model_param)
                    name = buffer.param_to_name[model_param]
                    param_start, param_end, mapped_bucket_idx = buffer.param_index_map[model_param]
                    if (
                        mapped_bucket_idx != bucket_idx
                        or param_end - param_start != model_param.numel()
                    ):
                        raise RuntimeError(
                            "Muon owner-route buffer metadata mismatch for "
                            f"{name}: mapped_bucket={mapped_bucket_idx}, "
                            f"expected_bucket={bucket_idx}, "
                            f"range_numel={param_end - param_start}, "
                            f"param_numel={model_param.numel()}."
                        )
                    shard_ranges = _build_param_shard_ranges(
                        param_start=param_start,
                        param_end=param_end,
                        bucket_offset=bucket.offset,
                        bucket_numel=bucket.grad_data.numel(),
                        dp_world_size=dp_world_size,
                    )

                    local_start, local_end = shard_ranges[dp_rank]
                    locally_mapped = model_param in self.model_param_group_index_map
                    if (local_end > local_start) != locally_mapped:
                        raise RuntimeError(
                            "Muon owner-route ZeRO ownership mismatch for "
                            f"{name}: planned_local_range=[{local_start}, {local_end}), "
                            f"locally_mapped={locally_mapped}."
                        )
                    if locally_mapped:
                        actual_range = self._get_model_param_range_map(model_param)["param"]
                        if (actual_range.start, actual_range.end) != (local_start, local_end):
                            raise RuntimeError(
                                "Muon owner-route parameter offset mismatch for "
                                f"{name}: planned=[{local_start}, {local_end}), "
                                f"actual=[{actual_range.start}, {actual_range.end})."
                            )

                    local_shape = tuple(int(dim) for dim in model_param.shape)
                    tensor_parallel = bool(
                        getattr(model_param, "tensor_model_parallel", False)
                    )
                    current_tp_group, current_tp_size, _ = _get_tp_group_and_rank(model_param)
                    partition_dim = int(getattr(model_param, "partition_dim", -1))
                    if tensor_parallel and current_tp_size > 1 and not 0 <= partition_dim < 2:
                        raise RuntimeError(
                            "Muon owner-route TP metadata is incomplete for "
                            f"{name}: shape={local_shape}, partition_dim={partition_dim}, "
                            f"tp_size={current_tp_size}."
                        )
                    if tp_group_world_size is None:
                        tp_group = current_tp_group
                        tp_group_world_size = current_tp_size
                    elif current_tp_size != tp_group_world_size or current_tp_group != tp_group:
                        raise RuntimeError(
                            "One Muon owner-route optimizer instance cannot mix "
                            "different TP groups."
                        )

                    global_shape = list(local_shape)
                    if tensor_parallel and current_tp_size > 1:
                        global_shape[partition_dim] *= current_tp_size
                    group = self._get_world_group_for_model_param(model_param)
                    logical_shapes = self._get_muon_logical_shapes(
                        model_param,
                        group,
                        global_tp_shape=group.get("tp_mode", "blockwise") == "duplicated",
                    )
                    logical_costs = [
                        _estimate_ns_cost(shape, int(group["ns_steps"]))
                        for _, shape in logical_shapes
                    ]
                    estimated_ns_cost = sum(logical_costs)
                    entry = _MuonOwnerRouteEntry(
                        key=key,
                        name=name,
                        model_param=model_param,
                        gbuf_idx=gbuf_idx,
                        bucket_idx=bucket_idx,
                        owner_rank=canonical_owner_map[model_param],
                        shard_ranges=shard_ranges,
                        local_shape=local_shape,
                        global_shape=tuple(global_shape),
                        tensor_parallel=tensor_parallel,
                        partition_dim=partition_dim,
                        tp_world_size=current_tp_size,
                        estimated_ns_cost=estimated_ns_cost,
                        max_single_matrix_cost=max(logical_costs),
                        logical_matrix_count=len(logical_shapes),
                    )
                    entries.append(entry)
                    digest_entries.append(
                        {
                            "key": key,
                            "owner_rank": entry.owner_rank,
                            "param_range": (param_start, param_end),
                            "bucket_offset": int(bucket.offset),
                            "bucket_numel": int(bucket.grad_data.numel()),
                            "shard_ranges": entry.shard_ranges,
                            "local_shape": entry.local_shape,
                            "global_shape": entry.global_shape,
                            "tensor_parallel": entry.tensor_parallel,
                            "partition_dim": entry.partition_dim,
                            "tp_world_size": entry.tp_world_size,
                            "logical_shapes": logical_shapes,
                        }
                    )

        if not entries:
            raise RuntimeError("muon_owner_route was enabled but no Muon matrices were planned.")

        self._muon_owner_route_entries = entries
        digest = _owner_plan_digest(digest_entries)
        self._muon_owner_route_plan_digest = digest
        device = entries[0].model_param.device
        self._validate_muon_owner_route_plan_digest(
            digest, self.data_parallel_group, "DP", device
        )
        self._validate_muon_owner_route_plan_digest(digest, tp_group, "TP", device)
        self._log_muon_owner_route_plan()

    def _build_muon_layer_wise_plan(self) -> None:
        """Validate NVIDIA-style whole-parameter ownership and TP consistency."""
        dp_world_size = self.data_parallel_group.size()
        dp_rank = torch.distributed.get_rank(self.data_parallel_group)
        entries = []
        digest_entries = []
        tp_group = None
        tp_group_world_size = None

        for gbuf_idx, buffer in enumerate(self.buffers):
            if not getattr(buffer, "is_muon_layer_wise", False):
                raise RuntimeError(
                    "muon_zero_v3 Muon optimizer received a non-layer-wise DDP buffer."
                )
            for bucket_idx, bucket in enumerate(buffer.buckets):
                bucket_numel = int(bucket.grad_data.numel())
                if bucket_numel % dp_world_size != 0:
                    raise RuntimeError(
                        f"Muon layer-wise bucket {bucket_idx} is not DP divisible."
                    )
                shard_size = bucket_numel // dp_world_size
                for model_param in bucket.params_list:
                    if model_param not in self.world_model_param_group_index_map:
                        continue
                    key = self._get_muon_param_identity(model_param)
                    name = buffer.param_to_name[model_param]
                    param_start, param_end, mapped_bucket_idx = buffer.param_index_map[
                        model_param
                    ]
                    if mapped_bucket_idx != bucket_idx:
                        raise RuntimeError(
                            f"Muon layer-wise bucket metadata mismatch for {name}."
                        )
                    relative_start = param_start - int(bucket.offset)
                    relative_end = param_end - int(bucket.offset)
                    owner_rank = relative_start // shard_size
                    owner_start = owner_rank * shard_size
                    owner_end = owner_start + shard_size
                    if not (
                        0 <= owner_rank < dp_world_size
                        and owner_start <= relative_start < relative_end <= owner_end
                    ):
                        raise RuntimeError(
                            "Muon layer-wise parameter crosses a DP owner shard: "
                            f"name={name}, range=[{relative_start}, {relative_end}), "
                            f"owner={owner_rank}, owner_range=[{owner_start}, {owner_end})."
                        )
                    if param_end - param_start != model_param.numel():
                        raise RuntimeError(
                            f"Muon layer-wise parameter length mismatch for {name}."
                        )

                    locally_mapped = model_param in self.model_param_group_index_map
                    if locally_mapped != (dp_rank == owner_rank):
                        raise RuntimeError(
                            "Muon layer-wise optimizer ownership mismatch for "
                            f"{name}: owner={owner_rank}, local_dp_rank={dp_rank}, "
                            f"locally_mapped={locally_mapped}."
                        )
                    if locally_mapped:
                        actual_range = self._get_model_param_range_map(model_param)["param"]
                        if (actual_range.start, actual_range.end) != (
                            0,
                            model_param.numel(),
                        ):
                            raise RuntimeError(
                                "Muon layer-wise owner did not receive the full parameter: "
                                f"name={name}, actual=[{actual_range.start}, "
                                f"{actual_range.end}), expected=[0, {model_param.numel()})."
                            )

                    local_shape = tuple(int(dim) for dim in model_param.shape)
                    if len(local_shape) != 2:
                        raise RuntimeError(
                            f"Muon layer-wise only supports 2D params, got {local_shape}."
                        )
                    tensor_parallel = bool(
                        getattr(model_param, "tensor_model_parallel", False)
                    )
                    current_tp_group, current_tp_size, _ = _get_tp_group_and_rank(
                        model_param
                    )
                    partition_dim = int(getattr(model_param, "partition_dim", -1))
                    if tensor_parallel and current_tp_size > 1 and not 0 <= partition_dim < 2:
                        raise RuntimeError(
                            "Muon layer-wise TP metadata is incomplete for "
                            f"{name}: partition_dim={partition_dim}, tp_size={current_tp_size}."
                        )
                    if tp_group_world_size is None:
                        tp_group = current_tp_group
                        tp_group_world_size = current_tp_size
                    elif current_tp_size != tp_group_world_size or current_tp_group != tp_group:
                        raise RuntimeError(
                            "One Muon layer-wise optimizer cannot mix different TP groups."
                        )

                    global_shape = list(local_shape)
                    if tensor_parallel and current_tp_size > 1:
                        global_shape[partition_dim] *= current_tp_size
                    group = self._get_world_group_for_model_param(model_param)
                    logical_shapes = self._get_muon_logical_shapes(
                        model_param,
                        group,
                        global_tp_shape=(
                            group.get("tp_mode", "blockwise") == "duplicated"
                        ),
                    )
                    logical_costs = [
                        _estimate_ns_cost(shape, int(group["ns_steps"]))
                        for _, shape in logical_shapes
                    ]
                    entry = _MuonLayerWiseEntry(
                        key=key,
                        name=name,
                        model_param=model_param,
                        gbuf_idx=gbuf_idx,
                        bucket_idx=bucket_idx,
                        owner_rank=owner_rank,
                        param_start=param_start,
                        param_end=param_end,
                        local_shape=local_shape,
                        global_shape=tuple(global_shape),
                        tensor_parallel=tensor_parallel,
                        partition_dim=partition_dim,
                        tp_world_size=current_tp_size,
                        estimated_ns_cost=sum(logical_costs),
                        max_single_matrix_cost=max(logical_costs),
                        logical_matrix_count=len(logical_shapes),
                    )
                    entries.append(entry)
                    digest_entries.append(
                        {
                            "key": key,
                            "owner_rank": owner_rank,
                            "param_range": (param_start, param_end),
                            "bucket_offset": int(bucket.offset),
                            "bucket_numel": bucket_numel,
                            "local_shape": local_shape,
                            "global_shape": tuple(global_shape),
                            "tensor_parallel": tensor_parallel,
                            "partition_dim": partition_dim,
                            "tp_world_size": current_tp_size,
                            "logical_shapes": logical_shapes,
                        }
                    )

        if not entries:
            raise RuntimeError(
                "use_layer_wise_distributed_optimizer was enabled but no Muon matrices "
                "were planned."
            )
        self._muon_layer_wise_entries = entries
        digest = _owner_plan_digest(digest_entries)
        self._muon_layer_wise_plan_digest = digest
        device = entries[0].model_param.device
        self._validate_muon_owner_route_plan_digest(
            digest, self.data_parallel_group, "DP layer-wise", device
        )
        self._validate_muon_owner_route_plan_digest(
            digest, tp_group, "TP layer-wise", device
        )
        self._log_muon_layer_wise_plan()

    def _log_muon_layer_wise_plan(self) -> None:
        if torch.distributed.get_rank(self.data_parallel_group) != 0:
            return
        owner_summaries = [Counter() for _ in range(self.data_parallel_group.size())]
        for entry in self._muon_layer_wise_entries:
            summary = owner_summaries[entry.owner_rank]
            summary["matrix_count"] += entry.logical_matrix_count
            summary["parameter_count"] += 1
            summary["numel"] += entry.model_param.numel()
            summary["estimated_ns_cost"] += entry.estimated_ns_cost
            summary["max_matrix_cost"] = max(
                summary["max_matrix_cost"], entry.max_single_matrix_cost
            )
        formatted = "; ".join(
            f"owner={rank}:params={summary['parameter_count']},"
            f"matrices={summary['matrix_count']},numel={summary['numel']},"
            f"estimated_ns_cost={summary['estimated_ns_cost']},"
            f"max_matrix_cost={summary['max_matrix_cost']}"
            for rank, summary in enumerate(owner_summaries)
        )
        logger.info(
            "Muon muon_zero_v3 NVIDIA-LPT layer-wise plan "
            f"(global_rank={torch.distributed.get_rank()}, "
            f"digest={self._muon_layer_wise_plan_digest}): {formatted}"
        )

    def _log_muon_owner_route_plan(self) -> None:
        if torch.distributed.get_rank(self.data_parallel_group) != 0:
            return
        owner_summaries = [Counter() for _ in range(self.data_parallel_group.size())]
        for entry in self._muon_owner_route_entries:
            summary = owner_summaries[entry.owner_rank]
            summary["matrix_count"] += entry.logical_matrix_count
            summary["parameter_count"] += 1
            summary["numel"] += entry.model_param.numel()
            summary["estimated_ns_cost"] += entry.estimated_ns_cost
            summary["max_matrix_cost"] = max(
                summary["max_matrix_cost"], entry.max_single_matrix_cost
            )
        formatted = "; ".join(
            f"owner={rank}:params={summary['parameter_count']},"
            f"matrices={summary['matrix_count']},numel={summary['numel']},"
            f"estimated_ns_cost={summary['estimated_ns_cost']},"
            f"max_matrix_cost={summary['max_matrix_cost']}"
            for rank, summary in enumerate(owner_summaries)
        )
        logger.info(
            "Muon owner-route NVIDIA-LPT plan "
            f"(global_rank={torch.distributed.get_rank()}, "
            f"digest={self._muon_owner_route_plan_digest}): "
            f"{formatted}"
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
        identity = self._get_muon_param_identity(model_param)
        local_shape = "x".join(str(int(dim)) for dim in model_param.shape)
        tp_mode = group.get("tp_mode", "blockwise")
        timer = self._start_optional_muon_timer(
            self.config.timers, "muon-orthogonalization"
        )
        try:
            with torch.autograd.profiler.record_function(
                f"muon_orthogonalization:{identity}:shape={local_shape}:tp={tp_mode}"
            ):
                result = compute_muon_update_and_lr(
                    grad,
                    momentum_buffer,
                    model_param,
                    momentum=group["momentum"],
                    nesterov=group["nesterov"],
                    ns_steps=group["ns_steps"],
                    zeropower_mode=group.get("zeropower_mode", "ns"),
                    ns_compute_dtype=group.get("ns_compute_dtype", "bf16"),
                    ns_fused_qkv=group.get("ns_fused_qkv", True),
                    tp_mode=tp_mode,
                    lr=group["lr"],
                    use_global_tp_shape=group.get("use_global_tp_shape", False),
                    param_state=self._get_muon_ns_input_dump_state(model_param),
                    dump_ns_input_dir=group.get("dump_ns_input_dir", ""),
                    dump_ns_input_steps=group.get("dump_ns_input_steps", None),
                )
        finally:
            self._stop_optional_muon_timer(timer)

        for logical_tag, logical_shape in self._get_muon_logical_shapes(
            model_param,
            group,
            global_tp_shape=tp_mode == "duplicated",
        ):
            stats_key = f"{identity}:{logical_tag}"
            stats = self._muon_orthogonalization_stats.setdefault(
                stats_key,
                {
                    "parameter": identity,
                    "logical_matrix": logical_tag,
                    "shape": logical_shape,
                    "tp_mode": tp_mode,
                    "orthogonalization_invocations_per_logical_matrix": 0,
                    "ns_inner_iterations_per_invocation": int(group["ns_steps"]),
                    "total_ns_inner_iterations_per_logical_matrix": 0,
                },
            )
            if stats["ns_inner_iterations_per_invocation"] != int(group["ns_steps"]):
                raise RuntimeError(
                    "Muon NS steps changed for one logical matrix during training: "
                    f"parameter={identity}, logical_matrix={logical_tag}, "
                    f"previous={stats['ns_inner_iterations_per_invocation']}, "
                    f"current={group['ns_steps']}."
                )
            stats["orthogonalization_invocations_per_logical_matrix"] += 1
            stats["total_ns_inner_iterations_per_logical_matrix"] += int(
                group["ns_steps"]
            )
        return result

    def get_muon_orthogonalization_stats(self, reset: bool = False) -> Dict[str, Dict]:
        """Return local invocation/inner-iteration counters for profiling and tests."""
        stats = {key: dict(value) for key, value in self._muon_orthogonalization_stats.items()}
        if reset:
            self._muon_orthogonalization_stats.clear()
        return stats

    def get_muon_owner_route_transport_stats(self, reset: bool = False) -> Dict[str, int]:
        """Return local payload-byte/message counters for muon_zero_v2 transport."""
        stats = dict(self._muon_owner_route_transport_stats)
        if reset:
            self._muon_owner_route_transport_stats.clear()
        return stats

    def _maybe_log_muon_step_diagnostics(self) -> None:
        if self.config.optimizer != "muon":
            self._muon_diagnostics_logged = True
            return
        if self._muon_diagnostics_logged or not self.config.muon_log_shape_stats:
            return
        invocations = sum(
            int(stats["orthogonalization_invocations_per_logical_matrix"])
            for stats in self._muon_orthogonalization_stats.values()
        )
        inner_iterations = sum(
            int(stats["total_ns_inner_iterations_per_logical_matrix"])
            for stats in self._muon_orthogonalization_stats.values()
        )
        steps_per_invocation = sorted(
            {
                int(stats["ns_inner_iterations_per_invocation"])
                for stats in self._muon_orthogonalization_stats.values()
            }
        )
        logger.info(
            "Muon orthogonalization counters after first optimizer step "
            f"(global_rank={torch.distributed.get_rank()}, "
            f"owner_route={self._muon_owner_route_enabled}, "
            f"layer_wise={self._muon_layer_wise_enabled}): "
            f"orthogonalization_invocations_total={invocations}, "
            f"ns_inner_iterations_per_invocation={steps_per_invocation}, "
            f"total_ns_inner_iterations={inner_iterations}, "
            f"per_logical_matrix={self.get_muon_orthogonalization_stats()}, "
            f"transport={dict(self._muon_owner_route_transport_stats)}"
        )
        self._muon_diagnostics_logged = True

    def _get_ownerroute_local_main_param(
        self, entry: _MuonOwnerRouteEntry
    ) -> Optional[torch.nn.Parameter]:
        dp_rank = torch.distributed.get_rank(self.data_parallel_group)
        start, end = entry.shard_ranges[dp_rank]
        if end == start:
            if entry.model_param in self.model_param_group_index_map:
                raise RuntimeError(
                    f"Muon owner-route found an unexpected empty local shard for {entry.name}."
                )
            return None
        if entry.model_param not in self.model_param_group_index_map:
            raise RuntimeError(
                f"Muon owner-route local shard for {entry.name} is absent from the optimizer."
            )
        main_param, _ = self._get_main_param_and_group(entry.model_param)
        if main_param.numel() != end - start:
            raise RuntimeError(
                "Muon owner-route main parameter shard length mismatch for "
                f"{entry.name}: expected={end - start}, got={main_param.numel()}."
            )
        return main_param

    @staticmethod
    def _empty_fp32_on_model_param(model_param: torch.nn.Parameter, numel: int) -> torch.Tensor:
        return torch.empty((numel,), dtype=torch.float32, device=model_param.device)

    def _get_ownerroute_local_grad(self, entry: _MuonOwnerRouteEntry) -> torch.Tensor:
        dp_rank = torch.distributed.get_rank(self.data_parallel_group)
        start, end = entry.shard_ranges[dp_rank]
        local_grad = self._empty_fp32_on_model_param(entry.model_param, end - start)
        main_param = self._get_ownerroute_local_main_param(entry)
        if main_param is None or main_param.grad is None:
            local_grad.zero_()
        else:
            local_grad.copy_(main_param.grad.reshape(-1).float())
        return local_grad

    def _get_ownerroute_local_checkpoint_momentum(
        self, entry: _MuonOwnerRouteEntry
    ) -> torch.Tensor:
        dp_rank = torch.distributed.get_rank(self.data_parallel_group)
        start, end = entry.shard_ranges[dp_rank]
        main_param = self._get_ownerroute_local_main_param(entry)
        if main_param is None:
            return self._empty_fp32_on_model_param(entry.model_param, end - start)
        state = self.optimizer.state[main_param]
        momentum = state.get("momentum_buffer")
        if momentum is None:
            return torch.zeros_like(main_param, dtype=torch.float32).reshape(-1)
        if momentum.numel() != end - start:
            raise RuntimeError(
                "Muon checkpoint momentum shard length mismatch for "
                f"{entry.name}: expected={end - start}, got={momentum.numel()}."
            )
        return momentum.reshape(-1).float().contiguous()

    def _clear_ownerroute_sharded_momentum(self) -> None:
        for entry in self._muon_owner_route_entries:
            main_param = self._get_ownerroute_local_main_param(entry)
            if main_param is not None:
                self.optimizer.state[main_param].pop("momentum_buffer", None)

    def _reset_ownerroute_runtime_state(self) -> None:
        self._muon_owner_momentum_by_key.clear()
        self._muon_owner_momentum_initialized.clear()
        self._muon_orthogonalization_stats.clear()
        self._muon_owner_route_transport_stats.clear()
        self._muon_diagnostics_logged = False

    def _initialize_ownerroute_momentum(self, entry: _MuonOwnerRouteEntry) -> None:
        """Move legacy/new checkpoint shards once, then keep full momentum only on owner."""
        if entry.key in self._muon_owner_momentum_initialized:
            return
        local_momentum = self._get_ownerroute_local_checkpoint_momentum(entry)
        with torch.autograd.profiler.record_function(
            f"muon_ownerroute_momentum_init:{entry.key}"
        ):
            full_momentum = _route_shard_to_owner(
                local_momentum,
                shard_ranges=entry.shard_ranges,
                owner_rank=entry.owner_rank,
                dp_group=self.data_parallel_group,
                dp_global_ranks=self._muon_owner_route_dp_global_ranks,
            )

        dp_rank = torch.distributed.get_rank(self.data_parallel_group)
        if dp_rank == entry.owner_rank:
            if full_momentum is None or full_momentum.numel() != entry.model_param.numel():
                raise RuntimeError(
                    f"Muon owner failed to reconstruct complete momentum for {entry.name}."
                )
            self._muon_owner_momentum_by_key[entry.key] = full_momentum.view(
                entry.local_shape
            ).contiguous()
        elif full_momentum is not None:
            raise RuntimeError(f"Non-owner unexpectedly received full momentum for {entry.name}.")

        local_start, local_end = entry.shard_ranges[dp_rank]
        if dp_rank != entry.owner_rank:
            self._muon_owner_route_transport_stats["momentum_init_bytes"] += (
                (local_end - local_start) * local_momentum.element_size()
            )
            if local_end > local_start:
                self._muon_owner_route_transport_stats["momentum_init_messages"] += 1
        self._muon_owner_momentum_initialized.add(entry.key)
        main_param = self._get_ownerroute_local_main_param(entry)
        if main_param is not None:
            self.optimizer.state[main_param].pop("momentum_buffer", None)

    def _ownerroute_expected_adjusted_lr(
        self, model_param: torch.nn.Parameter, group: Dict
    ) -> float:
        if getattr(model_param, "is_qkv", False) and not group.get("ns_fused_qkv", True):
            return 1.0
        return adjust_lr_for_muon(
            group["lr"],
            model_param,
            use_global_tp_shape=group.get("tp_mode", "blockwise") == "duplicated",
        )

    @torch.no_grad()
    def _muon_ownerroute_step(self) -> None:
        dp_rank = torch.distributed.get_rank(self.data_parallel_group)
        entries = self._muon_owner_route_entries
        for entry in entries:
            self._initialize_ownerroute_momentum(entry)

        local_grads = [self._get_ownerroute_local_grad(entry) for entry in entries]
        route_timer = self._start_optional_muon_timer(
            self.config.timers, "muon-ownerroute-gradient"
        )
        try:
            with torch.autograd.profiler.record_function(
                "muon_ownerroute_gradient_batch"
            ):
                full_grads = _batch_route_shards_to_owners(
                    local_grads,
                    shard_ranges=[entry.shard_ranges for entry in entries],
                    owner_ranks=[entry.owner_rank for entry in entries],
                    dp_group=self.data_parallel_group,
                    dp_global_ranks=self._muon_owner_route_dp_global_ranks,
                )
        finally:
            self._stop_optional_muon_timer(route_timer)

        full_updates = []
        groups = []
        expected_adjusted_lrs = []
        for entry, local_grad, full_grad in zip(entries, local_grads, full_grads):
            local_start, local_end = entry.shard_ranges[dp_rank]
            if dp_rank != entry.owner_rank:
                self._muon_owner_route_transport_stats["gradient_bytes"] += (
                    (local_end - local_start) * local_grad.element_size()
                )
                if local_end > local_start:
                    self._muon_owner_route_transport_stats["gradient_messages"] += 1

            group = self._get_world_group_for_model_param(entry.model_param)
            groups.append(group)
            expected_adjusted_lr = self._ownerroute_expected_adjusted_lr(
                entry.model_param, group
            )
            expected_adjusted_lrs.append(expected_adjusted_lr)
            full_update = None
            if dp_rank == entry.owner_rank:
                if full_grad is None:
                    raise RuntimeError(f"Muon owner did not receive gradient for {entry.name}.")
                momentum_buffer = self._muon_owner_momentum_by_key.get(entry.key)
                if momentum_buffer is None or tuple(momentum_buffer.shape) != entry.local_shape:
                    got = None if momentum_buffer is None else tuple(momentum_buffer.shape)
                    raise RuntimeError(
                        "Muon owner-local momentum metadata mismatch for "
                        f"{entry.name}: expected={entry.local_shape}, got={got}."
                    )
                update, adjusted_lr = self._compute_update_and_lr(
                    full_grad.view(entry.local_shape),
                    momentum_buffer,
                    entry.model_param,
                    group,
                )
                if not math.isclose(
                    float(adjusted_lr),
                    float(expected_adjusted_lr),
                    rel_tol=1e-12,
                    abs_tol=0.0,
                ):
                    raise RuntimeError(
                        "Muon adjusted LR differs between compute and shard owners for "
                        f"{entry.name}: compute={adjusted_lr}, expected={expected_adjusted_lr}."
                    )
                # All batched peers allocate FP32 receive slices.
                full_update = update.reshape(-1).to(
                    dtype=local_grad.dtype
                ).contiguous()
            full_updates.append(full_update)

        update_timer = self._start_optional_muon_timer(
            self.config.timers, "muon-ownerroute-update"
        )
        try:
            with torch.autograd.profiler.record_function(
                "muon_ownerroute_update_batch"
            ):
                local_updates = _batch_route_full_from_owners(
                    full_updates,
                    references=local_grads,
                    shard_ranges=[entry.shard_ranges for entry in entries],
                    owner_ranks=[entry.owner_rank for entry in entries],
                    dp_group=self.data_parallel_group,
                    dp_global_ranks=self._muon_owner_route_dp_global_ranks,
                )
        finally:
            self._stop_optional_muon_timer(update_timer)

        for entry, local_update, group, expected_adjusted_lr in zip(
            entries, local_updates, groups, expected_adjusted_lrs
        ):
            local_start, local_end = entry.shard_ranges[dp_rank]
            if dp_rank == entry.owner_rank:
                remote_numel = entry.model_param.numel() - (local_end - local_start)
                self._muon_owner_route_transport_stats["update_bytes"] += (
                    remote_numel * local_update.element_size()
                )
                self._muon_owner_route_transport_stats["update_messages"] += sum(
                    int(end > start)
                    for rank, (start, end) in enumerate(entry.shard_ranges)
                    if rank != entry.owner_rank
                )
            main_param = self._get_ownerroute_local_main_param(entry)
            if main_param is not None:
                apply_muon_update(
                    main_param,
                    local_update,
                    lr=group["lr"],
                    weight_decay=group["weight_decay"],
                    adjusted_lr=expected_adjusted_lr,
                )

        # Checkpoint-created element-wise shadows never participate in training.
        self._clear_ownerroute_sharded_momentum()

    @torch.no_grad()
    def _muon_layer_wise_step(self) -> None:
        """Run Muon only on complete parameters delivered by DDP ReduceScatter."""
        dp_rank = torch.distributed.get_rank(self.data_parallel_group)
        for entry in self._muon_layer_wise_entries:
            if dp_rank != entry.owner_rank:
                if entry.model_param in self.model_param_group_index_map:
                    raise RuntimeError(
                        f"Non-owner unexpectedly maps {entry.name} in layer-wise mode."
                    )
                continue

            main_param, group = self._get_main_param_and_group(entry.model_param)
            if main_param.numel() != entry.model_param.numel():
                raise RuntimeError(
                    "Muon layer-wise main parameter is not complete: "
                    f"name={entry.name}, expected={entry.model_param.numel()}, "
                    f"got={main_param.numel()}."
                )
            if main_param.grad is None:
                grad = torch.zeros_like(main_param, dtype=torch.float32).view(
                    entry.local_shape
                )
            else:
                if main_param.grad.numel() != entry.model_param.numel():
                    raise RuntimeError(
                        f"Muon layer-wise gradient length mismatch for {entry.name}."
                    )
                grad = main_param.grad.reshape(entry.local_shape).float()
            momentum = self._get_or_create_momentum(main_param)
            if momentum.numel() != entry.model_param.numel():
                raise RuntimeError(
                    f"Muon layer-wise momentum length mismatch for {entry.name}."
                )
            update, adjusted_lr = self._compute_update_and_lr(
                grad,
                momentum.view(entry.local_shape),
                entry.model_param,
                group,
            )
            apply_muon_update(
                main_param,
                update.reshape(-1),
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                adjusted_lr=adjusted_lr,
            )

    @torch.no_grad()
    def _muon_step(self):
        if self._muon_layer_wise_enabled:
            self._muon_layer_wise_step()
            return
        if self._muon_owner_route_enabled:
            self._muon_ownerroute_step()
            return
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
                    grad_gather_timer = self._start_optional_muon_timer(
                        self.config.timers, "muon-full-gradient-all-gather"
                    )
                    try:
                        dist_all_gather_func(full_grad, local_grad, group=dp_group)
                    finally:
                        self._stop_optional_muon_timer(grad_gather_timer)
                    self._muon_owner_route_transport_stats[
                        "full_gradient_allgather_calls"
                    ] += 1
                    self._muon_owner_route_transport_stats[
                        "full_gradient_allgather_bytes"
                    ] += local_grad.numel() * local_grad.element_size() * (dp_world_size - 1)

                    full_mom = torch.empty(
                        (gbuf_world_numel,), dtype=local_mom.dtype, device=local_mom.device
                    )
                    momentum_gather_timer = self._start_optional_muon_timer(
                        self.config.timers, "muon-full-momentum-all-gather"
                    )
                    try:
                        dist_all_gather_func(full_mom, local_mom, group=dp_group)
                    finally:
                        self._stop_optional_muon_timer(momentum_gather_timer)
                    self._muon_owner_route_transport_stats[
                        "full_momentum_allgather_calls"
                    ] += 1
                    self._muon_owner_route_transport_stats[
                        "full_momentum_allgather_bytes"
                    ] += local_mom.numel() * local_mom.element_size() * (dp_world_size - 1)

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
    def _materialize_ownerroute_momentum_shards_for_checkpoint(self) -> None:
        """Create element-wise checkpoint shadows without changing runtime ownership."""
        if not self._muon_owner_route_enabled:
            return
        dp_rank = torch.distributed.get_rank(self.data_parallel_group)
        for entry in self._muon_owner_route_entries:
            self._initialize_ownerroute_momentum(entry)
            owner_momentum = self._muon_owner_momentum_by_key.get(entry.key)
            full_momentum = (
                owner_momentum.reshape(-1)
                if dp_rank == entry.owner_rank and owner_momentum is not None
                else None
            )
            start, end = entry.shard_ranges[dp_rank]
            reference = self._empty_fp32_on_model_param(entry.model_param, end - start)
            with torch.autograd.profiler.record_function(
                f"muon_ownerroute_checkpoint_shard:{entry.key}"
            ):
                local_momentum = _route_full_from_owner(
                    full_momentum,
                    reference=reference,
                    shard_ranges=entry.shard_ranges,
                    owner_rank=entry.owner_rank,
                    dp_group=self.data_parallel_group,
                    dp_global_ranks=self._muon_owner_route_dp_global_ranks,
                )
            main_param = self._get_ownerroute_local_main_param(entry)
            if main_param is not None:
                self.optimizer.state[main_param]["momentum_buffer"] = local_momentum.view_as(
                    main_param
                )

    def state_dict(self):
        state_dict = super().state_dict()
        if self._muon_owner_route_enabled:
            state_dict["muon_owner_route_extra_state"] = {
                "version": MUON_OWNER_ROUTE_STATE_VERSION,
                "enabled": True,
                "plan_digest": self._muon_owner_route_plan_digest,
                "dp_world_size": self.data_parallel_group.size(),
                "momentum_checkpoint_format": "elementwise_zero_shards_v1",
            }
        if self._muon_layer_wise_enabled:
            state_dict["muon_layer_wise_extra_state"] = {
                "version": 1,
                "enabled": True,
                "plan_digest": self._muon_layer_wise_plan_digest,
                "dp_world_size": self.data_parallel_group.size(),
                "parameter_state_format": "owner_aligned_full_param_v1",
            }
        return state_dict

    def load_state_dict(self, state_dict):
        extra_state = state_dict.get("muon_owner_route_extra_state")
        layer_wise_extra_state = state_dict.get("muon_layer_wise_extra_state")
        if self._muon_layer_wise_enabled and layer_wise_extra_state is not None:
            version = int(layer_wise_extra_state.get("version", 0))
            if version != 1:
                raise RuntimeError(
                    "Unsupported Muon layer-wise checkpoint version: "
                    f"expected=1, got={version}."
                )
            checkpoint_format = layer_wise_extra_state.get("parameter_state_format")
            if checkpoint_format != "owner_aligned_full_param_v1":
                raise RuntimeError(
                    "Unsupported Muon layer-wise checkpoint parameter format: "
                    f"{checkpoint_format!r}."
                )
            checkpoint_digest = layer_wise_extra_state.get("plan_digest")
            if checkpoint_digest != self._muon_layer_wise_plan_digest:
                log_single_rank(
                    logger,
                    WARNING,
                    "Muon layer-wise checkpoint plan differs from the current plan; "
                    "torch-dist model-space checkpointing must reshard by parameter.",
                )
        if self._muon_owner_route_enabled:
            self._reset_ownerroute_runtime_state()
            self._clear_ownerroute_sharded_momentum()
            if extra_state is not None:
                version = int(extra_state.get("version", 0))
                if version != MUON_OWNER_ROUTE_STATE_VERSION:
                    raise RuntimeError(
                        "Unsupported Muon owner-route checkpoint version: "
                        f"expected={MUON_OWNER_ROUTE_STATE_VERSION}, got={version}."
                    )
                checkpoint_format = extra_state.get("momentum_checkpoint_format")
                if checkpoint_format != "elementwise_zero_shards_v1":
                    raise RuntimeError(
                        "Unsupported Muon owner-route momentum checkpoint format: "
                        f"{checkpoint_format!r}."
                    )
                checkpoint_digest = extra_state.get("plan_digest")
                if checkpoint_digest != self._muon_owner_route_plan_digest:
                    log_single_rank(
                        logger,
                        WARNING,
                        "Muon owner-route checkpoint owner plan differs from the current plan; "
                        "element-wise momentum shards will be remapped lazily to current owners.",
                    )
        super().load_state_dict(state_dict)

    def get_parameter_state_dp_zero(self):
        if not self._muon_owner_route_enabled:
            return super().get_parameter_state_dp_zero()
        self._materialize_ownerroute_momentum_shards_for_checkpoint()
        try:
            return super().get_parameter_state_dp_zero()
        finally:
            self._clear_ownerroute_sharded_momentum()

    def get_parameter_state_fs_bucket_space(self):
        if not self._muon_owner_route_enabled:
            return super().get_parameter_state_fs_bucket_space()
        self._materialize_ownerroute_momentum_shards_for_checkpoint()
        try:
            return super().get_parameter_state_fs_bucket_space()
        finally:
            self._clear_ownerroute_sharded_momentum()

    def sharded_param_state_fs_model_space(
        self, model_sharded_state_dict: ShardedStateDict, is_loading: bool = False
    ):
        if not self._muon_owner_route_enabled or is_loading:
            return super().sharded_param_state_fs_model_space(
                model_sharded_state_dict, is_loading
            )
        self._materialize_ownerroute_momentum_shards_for_checkpoint()
        try:
            return super().sharded_param_state_fs_model_space(
                model_sharded_state_dict, is_loading
            )
        finally:
            self._clear_ownerroute_sharded_momentum()

    def load_parameter_state_from_fs_bucket_space(self, state_dict):
        if self._muon_owner_route_enabled:
            self._reset_ownerroute_runtime_state()
        return super().load_parameter_state_from_fs_bucket_space(state_dict)

    def load_parameter_state_from_fs_model_space(self, state_dict):
        if self._muon_owner_route_enabled:
            self._reset_ownerroute_runtime_state()
        return super().load_parameter_state_from_fs_model_space(state_dict)

    def load_parameter_state_from_dp_zero(self, state_dict, *, update_legacy_format=False):
        if self._muon_owner_route_enabled:
            self._reset_ownerroute_runtime_state()
        return super().load_parameter_state_from_dp_zero(
            state_dict, update_legacy_format=update_legacy_format
        )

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
        if not self.is_stub_optimizer:
            self._maybe_log_muon_step_diagnostics()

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
