# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
import logging
import warnings
from dataclasses import replace
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch.optim import SGD as CPUSGD
from torch.optim import AdamW as CPUAdam

try:
    from transformer_engine.pytorch.optimizers import FusedAdam as Adam
    from transformer_engine.pytorch.optimizers import FusedSGD as SGD
except ImportError:
    try:
        from apex.optimizers import FusedAdam as Adam
        from apex.optimizers import FusedSGD as SGD
    except ImportError:
        # 核心：如果 TE / Apex 不可用，退化到 PyTorch 原生优化器
        warnings.warn(
            f'Transformer Engine and Apex are not installed. Falling back to Torch optimizers.'
        )

        # Apex's FusedAdam is a drop-in replacement for torch's AdamW.
        # pylint: disable-next=line-too-long.
        # See https://github.com/NVIDIA/apex/blob/7b73b12361068a10b0f44844534613f252a5ea75/apex/optimizers/fused_adam.py#L16.
        from torch.optim import AdamW as Adam, SGD

from megatron.core import mpu
from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer

from ..distributed.param_and_grad_buffer import _ParamAndGradBuffer
from ..transformer.module import MegatronModule
from ..utils import is_te_min_version, log_single_rank
from .distrib_optimizer import (
    DistributedOptimizer,
    LambDistributedOptimizer,
    MuonDistributedOptimizer,
    ReMuonDistributedOptimizer,
    MuonEchoDistributedOptimizer,
    DistribMuonDistributedOptimizer,
    MuonPLDistributedOptimizer,
)
from .grad_scaler import ConstantGradScaler, DynamicGradScaler
from .lamb import Lamb
from .muon import Muon, adjust_lr_for_muon
from .muonecho import MuonEcho
from .muoneq import MuonEq
from .muonpl import MuonPL
from .normuon import NormMuon
from .remuon import MegatronReMuon, MegatronSquareReMuon, MegatronSquareReMuonV2
from .optimizer import (
    ChainedOptimizer,
    Float16OptimizerWithFloat16Params,
    FP32Optimizer,
    MegatronOptimizer,
    MuonEchoOptimizer,
    MuonOptimizer,
    NormMuonOptimizer,
    ReMuonOptimizer,
)
from .optimizer_config import OptimizerConfig
from .signsgd import SignSGD

logger = logging.getLogger(__name__)


def _get_muon_qkv_split_shapes(model_chunk: MegatronModule) -> Optional[Tuple[int, int, int]]:
    config = getattr(model_chunk, "config", None)
    if config is None:
        return None

    num_attention_heads = getattr(config, "num_attention_heads", None)
    num_query_groups = getattr(config, "num_query_groups", None)
    kv_channels = getattr(config, "kv_channels", None)
    if num_attention_heads is None or num_query_groups is None or kv_channels is None:
        return None
    if num_query_groups <= 0 or num_attention_heads % num_query_groups != 0:
        return None

    q_width = num_attention_heads // num_query_groups * kv_channels
    return int(q_width), int(kv_channels), int(kv_channels)


def _annotate_muon_param_metadata(
    param: torch.nn.Parameter, name: str, qkv_split_shapes: Optional[Tuple[int, int, int]]
) -> None:
    if qkv_split_shapes is None:
        return
    if "linear_qkv.weight" not in name or param.ndim != 2:
        return
    if param.shape[0] % sum(qkv_split_shapes) != 0:
        return

    # Tag fused attention QKV weights once so Muon can choose between
    # legacy fused NS and official-style split-QKV NS at step time.
    param.is_qkv = True
    param.qkv_split_shapes = qkv_split_shapes


def _get_param_groups(
    model_chunks: List[MegatronModule],
    no_weight_decay_cond: Optional[Callable],
    scale_lr_cond: Optional[Callable],
    lr_mult: float,
    lr: float,
    min_lr: float,
    decoupled_lr: Optional[float],
    decoupled_min_lr: Optional[float],
) -> List[Dict]:
    """Create parameter groups for optimizer.

    Creates parameter groups based on weight decay condition (regularized vs
    non regularized), learning rate scale condition (lr vs lr_mult * lr),
    and whether it is expert parameters. scale_lr_cond is used during finetuning
    where head of the network requires a scaled version of the base learning rate.

    Args:
        model_chunks (List[MegatronModule]): model chunks to create parameter
            groups for.
        no_weight_decay_cond (func, optional): function to determine whether a
            parameter should not perform weight decay.
        scale_lr_cond (func, optional): function to determine whether a parameter
            should have a scaled learning rate.
        lr_mult (float): learning rate multiplier for parameters that
            satisfy scale_lr_cond.
        lr (float): learning rate.
        min_lr (float): minimum learning rate.
        decoupled_lr (Optional[float]): optional decoupled learning rate.
        decoupled_min_lr (Optional[float]): optional decoupled minimum learning rate.

    Returns:
        List of parameter groups.
    """

    # 核心：是否使用解耦学习率（如输入/输出层单独 lr）
    use_decoupled_learning_rate = decoupled_lr is not None

    # Map (wd_mult, lr_mult, is_expert_parallel, is_decoupled_lr) to params.
    params_map = {}
    for model_chunk in model_chunks:
        ddp_config = model_chunk.ddp_config
        qkv_split_shapes = _get_muon_qkv_split_shapes(model_chunk)
        if ddp_config.use_custom_fsdp:
            named_parameters = model_chunk.optimizer_named_parameters()
        else:
            named_parameters = model_chunk.named_parameters()

        for name, param in named_parameters:
            target_param = param
            if (
                ddp_config.use_custom_fsdp
                and ddp_config.data_parallel_sharding_strategy == "optim_grads_params"
            ):
                # 核心：FSDP 特殊路径下需要拿到真实参数
                param_shard = param
                param = param.orig_param
                target_param = param_shard

            if not param.requires_grad:
                continue

            _annotate_muon_param_metadata(param, name, qkv_split_shapes)
            if target_param is not param:
                _annotate_muon_param_metadata(target_param, name, qkv_split_shapes)

            is_expert_parallel = not getattr(param, 'allreduce', True)

            if no_weight_decay_cond is not None:
                no_wd = no_weight_decay_cond(name, param)
            else:
                # Do not regularize biases and norm parameters.
                no_wd = name.endswith(".bias") or len(param.shape) == 1

            if scale_lr_cond is not None:
                scale_lr = scale_lr_cond(name, param)
            else:
                scale_lr = False

            if not no_wd and not scale_lr:
                wd_mult, _lr_mult = 1.0, 1.0
            elif not no_wd and scale_lr:
                wd_mult, _lr_mult = 1.0, lr_mult
            elif no_wd and not scale_lr:
                wd_mult, _lr_mult = 0.0, 1.0
            else:
                wd_mult, _lr_mult = 0.0, lr_mult

            is_decoupled_lr = False
            # For input/embedding and output layer: embedding.word_embeddings.weight /
            # output_layer.weight.
            if use_decoupled_learning_rate and getattr(
                param, 'is_embedding_or_output_parameter', False
            ):
                is_decoupled_lr = True

            # 核心：按 (权重衰减, 学习率倍数, 是否专家并行, 是否解耦 lr) 分组
            key = (wd_mult, _lr_mult, is_expert_parallel, is_decoupled_lr)
            if key not in params_map:
                params_map[key] = []
            if (
                ddp_config.use_custom_fsdp
                and ddp_config.data_parallel_sharding_strategy == "optim_grads_params"
            ):
                params_map[key].append(param_shard)
            else:
                params_map[key].append(param)

    param_groups = []
    for (wd_mult, _lr_mult, is_expert_parallel, is_decoupled_lr), params in params_map.items():
        assert len(params) > 0
        param_group = {
            'params': params,
            'wd_mult': wd_mult,
            'lr_mult': _lr_mult,
            'is_expert_parallel': is_expert_parallel,
            'is_decoupled_lr': is_decoupled_lr,
        }
        param_groups.append(param_group)

    param_groups = _update_min_and_max_lr_in_param_groups(
        param_groups,
        lr=lr,
        min_lr=min_lr,
        decoupled_lr=decoupled_lr,
        decoupled_min_lr=decoupled_min_lr,
    )

    return param_groups


def _update_min_and_max_lr_in_param_groups(
    param_groups: List[Dict],
    lr: float,
    min_lr: float,
    decoupled_lr: Optional[float],
    decoupled_min_lr: Optional[float],
) -> List[Dict]:
    """
    Updates `max_lr` and `min_lr` values in each parameter group, and returns new list.
    By default, each group will use `lr` / `min_lr` as `max_lr` / `min_lr`.
    If `decoupled_lr` is provided, then `decoupled_lr` / `decoupled_min_lr` will be used
    as `max_lr` / `min_lr` for the input and output layer.

    Args:
        param_groups (List): parameter groups whose 'max_lr' and `min_lr` fields need to
            be adjusted.
        lr (float): learning rate.
        min_lr (float): minimum learning rate.
        decoupled_lr (Optional[float]): optional decoupled learning rate.
        decoupled_min_lr (Optional[float]): optional decoupled minimum learning rate.

    Returns:
        List of adjusted parameter groups.
    """

    # 核心：为每个 param_group 填充 max_lr / min_lr
    if decoupled_min_lr is None:
        decoupled_min_lr = min_lr

    for param_group in param_groups:
        if param_group['is_decoupled_lr']:
            assert decoupled_lr is not None
            param_group['max_lr'] = decoupled_lr
            param_group['min_lr'] = decoupled_min_lr
        else:
            param_group['max_lr'] = lr
            param_group['min_lr'] = min_lr
    return param_groups


def _is_muon_param(
    param: torch.nn.Parameter, apply_to_expert_parallel: bool = False
) -> bool:
    """Return True if param should be optimized by Muon."""
    # 核心：Muon 仅处理二维权重（排除 embedding/output），
    # 默认也排除 expert-parallel 参数（allreduce=False）。
    if getattr(param, 'is_embedding_or_output_parameter', False):
        return False
    if not apply_to_expert_parallel and getattr(param, 'allreduce', True) is False:
        return False
    return param.ndim == 2


def _get_muonpl_tp_world_size(param: torch.nn.Parameter) -> int:
    if not getattr(param, 'tensor_model_parallel', False):
        return 1
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return 1
    try:
        return int(mpu.get_tensor_model_parallel_world_size())
    except Exception:
        return 1


def _get_muonpl_global_shape(param: torch.nn.Parameter) -> Tuple[int, int]:
    shape = [int(param.shape[0]), int(param.shape[1])]
    if getattr(param, 'tensor_model_parallel', False):
        partition_dim = int(getattr(param, 'partition_dim', -1))
        tp_world_size = _get_muonpl_tp_world_size(param)
        if tp_world_size > 1 and 0 <= partition_dim < 2:
            shape[partition_dim] *= tp_world_size
    return int(shape[0]), int(shape[1])


def _is_muonpl_param(param: torch.nn.Parameter) -> bool:
    if getattr(param, 'is_embedding_or_output_parameter', False):
        return False
    if getattr(param, 'allreduce', True) is False:
        return False
    if getattr(param, 'num_local_experts', 0) > 1:
        return False
    if param.ndim != 2:
        return False

    if getattr(param, 'tensor_model_parallel', False):
        tp_world_size = _get_muonpl_tp_world_size(param)
        if tp_world_size > 1:
            partition_dim = int(getattr(param, 'partition_dim', -1))
            m_global, n_global = _get_muonpl_global_shape(param)
            canonical_second_dim = 1 if m_global <= n_global else 0
            if partition_dim != canonical_second_dim:
                return False
    return True


def _split_param_groups_for_muon(
    param_groups: List[Dict],
    apply_to_expert_parallel: bool = False,
) -> Tuple[List[Dict], List[Dict]]:
    """Split param groups into Muon and non-Muon groups."""
    # 核心：将参数按 Muon 可处理/不可处理拆成两份
    muon_groups = []
    other_groups = []
    for group in param_groups:
        muon_params = []
        other_params = []
        for p in group['params']:
            if _is_muon_param(p, apply_to_expert_parallel=apply_to_expert_parallel):
                muon_params.append(p)
            else:
                other_params.append(p)
        if muon_params:
            muon_group = dict(group)
            muon_group['params'] = muon_params
            muon_groups.append(muon_group)
        if other_params:
            other_group = dict(group)
            other_group['params'] = other_params
            other_groups.append(other_group)
    return muon_groups, other_groups


def _split_param_groups_for_muonpl(param_groups: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    muonpl_groups = []
    other_groups = []
    for group in param_groups:
        muonpl_params = []
        other_params = []
        for p in group['params']:
            if _is_muonpl_param(p):
                muonpl_params.append(p)
            else:
                other_params.append(p)
        if muonpl_params:
            muonpl_group = dict(group)
            muonpl_group['params'] = muonpl_params
            muonpl_groups.append(muonpl_group)
        if other_params:
            other_group = dict(group)
            other_group['params'] = other_params
            other_groups.append(other_group)
    return muonpl_groups, other_groups


def _summarize_param_groups(param_groups: List[Dict]) -> Tuple[int, int, int, int, int, int]:
    """Return simple stats for logging/debugging Muon split behavior."""
    num_params = 0
    numel = 0
    num_embedding_params = 0
    embedding_numel = 0
    num_expert_params = 0
    expert_numel = 0
    for group in param_groups:
        for p in group['params']:
            num_params += 1
            p_numel = p.numel()
            numel += p_numel
            if getattr(p, 'is_embedding_or_output_parameter', False):
                num_embedding_params += 1
                embedding_numel += p_numel
            if getattr(p, 'allreduce', True) is False:
                num_expert_params += 1
                expert_numel += p_numel
    return num_params, numel, num_embedding_params, embedding_numel, num_expert_params, expert_numel


def _summarize_muon_shape_and_lr_scaling(param_groups: List[Dict]) -> str:
    """Return one-line diagnostics for Muon LR shape scaling."""
    ratios = []
    tp_params = 0
    tp_invalid_partition_dim = 0
    tp_effectively_scaled = 0
    tp_expert_params = 0
    grouped_expert_params = 0

    for group in param_groups:
        for p in group['params']:
            if p.ndim != 2:
                continue

            local_lr = adjust_lr_for_muon(1.0, p, use_global_tp_shape=False)
            global_lr = adjust_lr_for_muon(1.0, p, use_global_tp_shape=True)
            ratio = float(global_lr / max(local_lr, 1e-12))
            ratios.append(ratio)

            if getattr(p, 'num_local_experts', 0) > 1:
                grouped_expert_params += 1

            if getattr(p, 'tensor_model_parallel', False):
                tp_params += 1
                partition_dim = int(getattr(p, 'partition_dim', -1))
                if not (0 <= partition_dim < 2):
                    tp_invalid_partition_dim += 1
                if ratio > 1.000001:
                    tp_effectively_scaled += 1
                if getattr(p, 'allreduce', True) is False:
                    tp_expert_params += 1

    if not ratios:
        return "no_2d_muon_params"

    ratios.sort()

    def _pct(sorted_vals, q):
        idx = int(round((len(sorted_vals) - 1) * q))
        idx = max(0, min(idx, len(sorted_vals) - 1))
        return sorted_vals[idx]

    return (
        f"ratio[min/p50/p90/max]={ratios[0]:.3f}/{_pct(ratios, 0.5):.3f}/"
        f"{_pct(ratios, 0.9):.3f}/{ratios[-1]:.3f}, "
        f"tp_params={tp_params}, tp_effectively_scaled={tp_effectively_scaled}, "
        f"tp_invalid_partition_dim={tp_invalid_partition_dim}, tp_expert_params={tp_expert_params}, "
        f"grouped_expert_params={grouped_expert_params}"
    )


def _build_optimizers_for_param_groups(
    config: OptimizerConfig,
    model_chunks: List[MegatronModule],
    param_groups: List[Dict],
    per_model_buffers: Optional[Dict[int, List[_ParamAndGradBuffer]]] = None,
    model_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
    data_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
    data_parallel_group_gloo: Optional[torch.distributed.ProcessGroup] = None,
    data_parallel_group_idx: Optional[int] = None,
    distributed_optimizer_instance_id: Optional[int] = 0,
) -> List[MegatronOptimizer]:
    """Build one or more optimizers, splitting Muon-family vs fallback params if needed."""
    # 核心：若启用 Muon 家族，需要拆分参数并分别构建优化器
    if config.optimizer not in (
        'muon',
        'remuon',
        'squareremuon',
        'squareremuonv2',
        'muonecho',
        'distrib_muon',
        'muoneq',
        'normuon',
        'muonpl',
    ):
        return [
            _get_megatron_optimizer_based_on_param_groups(
                config=config,
                model_chunks=model_chunks,
                param_groups=param_groups,
                per_model_buffers=per_model_buffers,
                model_parallel_group=model_parallel_group,
                data_parallel_group=data_parallel_group,
                data_parallel_group_gloo=data_parallel_group_gloo,
                data_parallel_group_idx=data_parallel_group_idx,
                distributed_optimizer_instance_id=distributed_optimizer_instance_id,
            )
        ]

    if config.optimizer == 'muonpl':
        muon_groups, other_groups = _split_param_groups_for_muonpl(param_groups)
    else:
        muon_groups, other_groups = _split_param_groups_for_muon(
            param_groups,
            apply_to_expert_parallel=config.muon_apply_to_expert_parallel,
        )
    muon_stats = _summarize_param_groups(muon_groups)
    other_stats = _summarize_param_groups(other_groups)
    optimizer_name = config.optimizer
    log_single_rank(
        logger,
        logging.INFO,
        f"{optimizer_name} split stats - "
        f"primary(params={muon_stats[0]}, numel={muon_stats[1]}, emb_params={muon_stats[2]}, emb_numel={muon_stats[3]}, "
        f"expert_params={muon_stats[4]}, expert_numel={muon_stats[5]}), "
        f"adam_fallback(params={other_stats[0]}, numel={other_stats[1]}, emb_params={other_stats[2]}, emb_numel={other_stats[3]}, "
        f"expert_params={other_stats[4]}, expert_numel={other_stats[5]})",
    )
    if muon_stats[4] > 0:
        log_single_rank(
            logger,
            logging.WARNING,
            f"{optimizer_name} is currently applied to expert-parallel parameters (allreduce=False). "
            "For sparse MoE workloads this can cause instability/loss spikes.",
        )
    elif other_stats[4] > 0 and config.optimizer in (
        'muon',
        'remuon',
        'squareremuon',
        'squareremuonv2',
        'muonecho',
        'distrib_muon',
        'muoneq',
        'normuon',
        'muonpl',
    ):
        log_single_rank(
            logger,
            logging.INFO,
            f"Expert-parallel parameters are excluded from {optimizer_name} and routed to Adam fallback "
            "(--no-muon-apply-to-expert-parallel is active).",
        )
    if config.muon_log_shape_stats and muon_groups:
        log_single_rank(
            logger,
            logging.INFO,
            f"{optimizer_name} shape/lr diagnostics - "
            f"{_summarize_muon_shape_and_lr_scaling(muon_groups)}",
        )

    optimizers = []
    if muon_groups:
        optimizers.append(
            _get_megatron_optimizer_based_on_param_groups(
                config=config,
                model_chunks=model_chunks,
                param_groups=muon_groups,
                per_model_buffers=per_model_buffers,
                model_parallel_group=model_parallel_group,
                data_parallel_group=data_parallel_group,
                data_parallel_group_gloo=data_parallel_group_gloo,
                data_parallel_group_idx=data_parallel_group_idx,
                distributed_optimizer_instance_id=distributed_optimizer_instance_id,
            )
        )
    if other_groups:
        # 核心：主优化器不处理的参数退回 Adam
        adam_config = replace(config, optimizer='adam')
        optimizers.append(
            _get_megatron_optimizer_based_on_param_groups(
                config=adam_config,
                model_chunks=model_chunks,
                param_groups=other_groups,
                per_model_buffers=per_model_buffers,
                model_parallel_group=model_parallel_group,
                data_parallel_group=data_parallel_group,
                data_parallel_group_gloo=data_parallel_group_gloo,
                data_parallel_group_idx=data_parallel_group_idx,
                distributed_optimizer_instance_id=distributed_optimizer_instance_id,
            )
        )
    # Ensure ChainedOptimizer sees a shared config across optimizers.
    for opt in optimizers:
        opt.config = config
    return optimizers


def _get_param_groups_and_buffers(
    model_chunks: List[MegatronModule],
    model_chunk_offset: int,
    config: OptimizerConfig,
    no_weight_decay_cond: Optional[Callable],
    scale_lr_cond: Optional[Callable],
    lr_mult: float,
    filter_fn: Callable,
    buffer_name: str,
) -> Tuple[List[Dict], Dict[int, List[_ParamAndGradBuffer]]]:
    """Returns parameter groups and buffer for optimizer.

    Args:
        model_chunks (List[MegatronModule]): model chunks to create parameter
            groups for.
        model_chunk_offset (int): offset of model_chunks in global model_chunks list.
        config (OptimizerConfig): optimizer configuration object.
        no_weight_decay_cond (func, optional): function to determine whether a
            parameter should not perform weight decay.
        scale_lr_cond (func, optional): function to determine whether a parameter
            should have a scaled learning rate.
        lr_mult (float): learning rate multiplier for parameters that
            satisfy scale_lr_cond.
        lr (float): learning rate.
        min_lr (float): minimum learning rate.
        filter_fn (callable): filtering function for param_groups.
        buffer_name (str): name of buffer.

    Returns:
        List of parameter groups and dictionary of model chunk IDs to buffers.
    """
    # 核心：先按规则分组参数，再根据 buffer_name 收集对应缓冲区
    param_groups = _get_param_groups(
        model_chunks,
        no_weight_decay_cond,
        scale_lr_cond,
        lr_mult,
        lr=config.lr,
        min_lr=config.min_lr,
        decoupled_lr=config.decoupled_lr,
        decoupled_min_lr=config.decoupled_min_lr,
    )
    param_groups = list(filter(filter_fn, param_groups))
    buffers = {}
    for model_chunk_idx, model_chunk in enumerate(model_chunks):
        if hasattr(model_chunk, buffer_name):
            buffers[model_chunk_idx + model_chunk_offset] = getattr(model_chunk, buffer_name)

    return param_groups, buffers


def _get_megatron_optimizer_based_on_param_groups(
    config: OptimizerConfig,
    model_chunks: List[MegatronModule],
    param_groups: List,
    per_model_buffers: Optional[Dict[int, List[_ParamAndGradBuffer]]] = None,
    model_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
    data_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
    data_parallel_group_gloo: Optional[torch.distributed.ProcessGroup] = None,
    data_parallel_group_idx: Optional[int] = None,
    distributed_optimizer_instance_id: Optional[int] = 0,
) -> MegatronOptimizer:
    """Get Megatron optimizer based on parameter groups.

    Args:
        config (OptimizerConfig): optimizer configuration object.
        model_chunks (list): list of model chunks.
        param_groups (list): list of parameter groups.
        per_model_buffers (dict, optional): buffers for distributed optimizer. Defaults to None.
        data_parallel_group (torch.distributed.ProcessGroup, optional): data-parallel group for
            distributed optimizer. Defaults to None.
        data_parallel_group_gloo (torch.distributed.ProcessGroup, optional): gloo data-parallel
            group for distributed optimizer. Defaults to None.
        data_parallel_group_idx (int, optional): data-parallel group index for distributed
            optimizer. Defaults to None.
        distributed_optimizer_instance_id (int, optional): Distributed optimizer instance. Defaults
            0.

    Returns:
        Instance of MegatronOptimizer.
    """
    # when freezing sub-models we may have no trainable parameters on a rank and
    # hence an empty param_groups. However, we still need to create an optimizer
    # for the purposes of grad stats reductions
    if param_groups:
        # 核心：选择具体优化器实现（CPU offload / Adam / SGD / Muon）
        if config.optimizer_cpu_offload:
            if config.optimizer in (
                'muon',
                'remuon',
                'squareremuon',
                'squareremuonv2',
                'muonecho',
                'distrib_muon',
                'muoneq',
                'normuon',
                'muonpl',
            ):
                raise NotImplementedError(
                    f'{config.optimizer} optimizer is not supported with optimizer CPU offload.'
                )
            if config.optimizer == 'lamb':
                raise NotImplementedError(
                    'Lamb optimizer is not supported with optimizer CPU offload.'
                )
            if config.optimizer == 'signsgd':
                raise NotImplementedError(
                    'SignSGD optimizer is not supported with optimizer CPU offload.'
                )
            if torch.__version__ < '2.3.0':
                warnings.warn(
                    "CPU offload is recommended for PyTorch >= 2.3.0, "
                    "untested versions below this may have convergence issues."
                )
            gpu_optimizer_cls = Adam if config.optimizer == 'adam' else SGD
            cpu_optimizer_cls = CPUAdam if config.optimizer == 'adam' else CPUSGD
            if config.use_torch_optimizer_for_cpu_offload:
                gpu_optimizer_cls = cpu_optimizer_cls
            if config.optimizer == 'adam':
                gpu_optimizer_cls = Adam
                cpu_optimizer_cls = CPUAdam
                optimizer_defaults = dict(
                    lr=config.lr,
                    weight_decay=config.weight_decay,
                    betas=(config.adam_beta1, config.adam_beta2),
                    eps=config.adam_eps,
                    bias_correction=True,
                    fused=True,  # this flag is used to improve the performance of the cpu optimizer
                )
            else:
                gpu_optimizer_cls = SGD
                cpu_optimizer_cls = CPUSGD
                optimizer_defaults = dict(
                    lr=config.lr, weight_decay=config.weight_decay, momentum=config.sgd_momentum
                )
            optimizer = HybridDeviceOptimizer(
                param_groups,
                offload_fraction=config.optimizer_offload_fraction,
                cpu_optimizer_cls=cpu_optimizer_cls,
                gpu_optimizer_cls=gpu_optimizer_cls,
                overlap_cpu_optimizer_d2h_h2d=config.overlap_cpu_optimizer_d2h_h2d,
                pin_cpu_grads=config.pin_cpu_grads,
                pin_cpu_params=config.pin_cpu_params,
                param_update_in_fp32=True,
                **optimizer_defaults,
            )
            init_state_fn = None
        elif config.optimizer == 'adam':
            # 核心：Adam 配置（可选 precision-aware / TE 特性）
            kwargs = {
                "params": param_groups,
                "lr": config.lr,
                "weight_decay": config.weight_decay,
                "betas": (config.adam_beta1, config.adam_beta2),
                "eps": config.adam_eps,
            }

            if config.use_precision_aware_optimizer:
                kwargs.update(
                    {
                        "master_weights": True,
                        "use_decoupled_grad": True,
                        "master_weight_dtype": config.main_params_dtype,
                        "exp_avg_dtype": config.exp_avg_dtype,
                        "exp_avg_sq_dtype": config.exp_avg_sq_dtype,
                    }
                )

                if is_te_min_version("2.1.0.dev0"):
                    kwargs.update({"store_param_remainders": True})

            optimizer = Adam(**kwargs)

            def init_state_fn(opt, config=None):
                # 核心：显式初始化 Adam 的动量/方差状态
                for group in opt.param_groups:
                    for p in group['params']:
                        if len(opt.state[p]) == 0:
                            if config is None or not config.use_precision_aware_optimizer:
                                opt.state[p]['exp_avg'] = torch.zeros_like(p.data)
                                opt.state[p]['exp_avg_sq'] = torch.zeros_like(p.data)
                            else:
                                opt.initialize_state(p)

        elif config.optimizer == 'sgd':
            # 核心：SGD 配置
            optimizer = SGD(
                param_groups,
                lr=config.lr,
                weight_decay=config.weight_decay,
                momentum=config.sgd_momentum,
            )
            init_state_fn = None
        elif config.optimizer == 'lamb':
            optimizer = Lamb(
                param_groups,
                lr=config.lr,
                weight_decay=config.weight_decay,
                betas=(config.adam_beta1, config.adam_beta2),
                eps=config.adam_eps,
                clamp_value=config.lamb_clamp_value,
                adam=config.lamb_adam,
                debias=config.lamb_debias,
                exclude_1d=config.lamb_exclude_1d,
                one_d_lr_multiplier=config.lamb_1d_lr_multiplier,
            )

            def init_state_fn(opt, config=None):
                for group in opt.param_groups:
                    for p in group['params']:
                        if len(opt.state[p]) == 0:
                            opt.state[p]['step'] = torch.zeros((), dtype=torch.float32)
                            opt.state[p]['exp_avg'] = torch.zeros_like(
                                p.data, memory_format=torch.preserve_format
                            )
                            opt.state[p]['exp_avg_sq'] = torch.zeros_like(
                                p.data, memory_format=torch.preserve_format
                            )

        elif config.optimizer == 'signsgd':
            optimizer = SignSGD(
                param_groups,
                lr=config.lr,
                weight_decay=config.weight_decay,
                momentum=config.sgd_momentum,
                momentum_type=config.signsgd_momentum_type,
            )

            def init_state_fn(opt, config=None):
                for group in opt.param_groups:
                    for p in group['params']:
                        if len(opt.state[p]) == 0:
                            opt.state[p]['step'] = torch.zeros((), dtype=torch.float32)
                            opt.state[p]['momentum_buffer'] = torch.zeros_like(
                                p.data, memory_format=torch.preserve_format
                            )
        elif config.optimizer in ('muon', 'distrib_muon'):
            # 核心：Muon 优化器配置
            if config.use_precision_aware_optimizer:
                raise NotImplementedError(
                    'Muon optimizer is not supported with precision-aware optimizer.'
                )
            optimizer = Muon(
                param_groups,
                lr=config.lr,
                weight_decay=config.weight_decay,
                momentum=config.muon_momentum,
                nesterov=config.muon_nesterov,
                ns_steps=config.muon_ns_steps,
                zeropower_mode=config.muon_zeropower_mode,
                ns_compute_dtype=config.muon_ns_compute_dtype,
                ns_fused_qkv=config.muon_ns_fused_qkv,
                tp_mode=config.muon_tp_mode,
                use_global_tp_shape=config.muon_use_global_tp_shape,
                dump_ns_input_dir=config.muon_dump_ns_input_dir,
                dump_ns_input_steps=config.muon_dump_ns_input_steps,
            )
            init_state_fn = None
        elif config.optimizer in ('remuon', 'squareremuon', 'squareremuonv2'):
            if config.use_precision_aware_optimizer:
                raise NotImplementedError(
                    f'{config.optimizer} optimizer is not supported with precision-aware optimizer.'
                )
            remuon_optimizer_cls = {
                'remuon': MegatronReMuon,
                'squareremuon': MegatronSquareReMuon,
                'squareremuonv2': MegatronSquareReMuonV2,
            }[config.optimizer]
            remuon_kwargs = {}
            if config.optimizer == 'remuon':
                remuon_kwargs['variant'] = config.remuon_variant
            optimizer = remuon_optimizer_cls(
                param_groups,
                lr=config.lr,
                weight_decay=config.weight_decay,
                momentum=config.muon_momentum,
                nesterov=config.muon_nesterov,
                ns_steps=config.muon_ns_steps,
                alpha=config.remuon_alpha,
                reshape_mode=config.remuon_reshape_mode,
                square_threshold=config.remuon_square_threshold,
                v2_shape=config.remuon_v2_shape,
                v2_skinny_size=config.remuon_v2_skinny_size,
                v2_scale_mode=config.remuon_v2_scale_mode,
                zeropower_mode=config.muon_zeropower_mode,
                ns_compute_dtype=config.muon_ns_compute_dtype,
                ns_fused_qkv=config.muon_ns_fused_qkv,
                tp_mode=config.muon_tp_mode,
                use_global_tp_shape=config.muon_use_global_tp_shape,
                dump_ns_input_dir=config.muon_dump_ns_input_dir,
                dump_ns_input_steps=config.muon_dump_ns_input_steps,
                **remuon_kwargs,
            )
            init_state_fn = None
        elif config.optimizer == 'muonecho':
            if config.use_precision_aware_optimizer:
                raise NotImplementedError(
                    'MuonEcho optimizer is not supported with precision-aware optimizer.'
                )
            optimizer = MuonEcho(
                param_groups,
                lr=config.lr,
                weight_decay=config.weight_decay,
                momentum=config.muon_momentum,
                nesterov=config.muon_nesterov,
                ns_steps=config.muon_ns_steps,
                echo_q_refresh_interval=config.muonecho_q_refresh_interval,
                offstep_mode=config.muonecho_offstep_mode,
                offstep_ns_steps=config.muonecho_offstep_ns_steps,
                ns_compute_dtype=config.muon_ns_compute_dtype,
                ns_fused_qkv=config.muon_ns_fused_qkv,
                tp_mode=config.muon_tp_mode,
                use_global_tp_shape=config.muon_use_global_tp_shape,
            )
            init_state_fn = None
        elif config.optimizer == 'muoneq':
            if config.use_precision_aware_optimizer:
                raise NotImplementedError(
                    'MuonEq optimizer is not supported with precision-aware optimizer.'
                )
            if config.use_distributed_optimizer:
                raise NotImplementedError(
                    'MuonEq optimizer currently only supports non-distributed optimizer mode.'
                )
            optimizer = MuonEq(
                param_groups,
                lr=config.lr,
                weight_decay=config.weight_decay,
                momentum=config.muon_momentum,
                nesterov=config.muon_nesterov,
                ns_steps=config.muon_ns_steps,
                use_global_tp_shape=config.muon_use_global_tp_shape,
                normalize_mode=config.muoneq_normalize_mode,
                zeropower_mode=config.muoneq_zeropower_mode,
                rowcol_scale_exponent=config.muoneq_rowcol_scale_exponent,
                rowcol_eps=config.muoneq_rowcol_eps,
                rowcol_clip=config.muoneq_rowcol_clip,
                phase=config.muoneq_phase,
            )
            init_state_fn = None
        elif config.optimizer == 'normuon':
            if config.use_precision_aware_optimizer:
                raise NotImplementedError(
                    'NorMuon optimizer is not supported with precision-aware optimizer.'
                )
            if config.use_distributed_optimizer:
                raise NotImplementedError(
                    'NorMuon optimizer currently only supports non-distributed optimizer mode.'
                )
            optimizer = NormMuon(
                param_groups,
                lr=config.lr,
                weight_decay=config.weight_decay,
                momentum=config.muon_momentum,
                nesterov=config.muon_nesterov,
                ns_steps=config.muon_ns_steps,
                beta2=config.normuon_beta2,
                eps=config.normuon_eps,
                zeropower_mode=config.muon_zeropower_mode,
                ns_compute_dtype=config.muon_ns_compute_dtype,
                ns_fused_qkv=config.muon_ns_fused_qkv,
                tp_mode=config.muon_tp_mode,
                use_global_tp_shape=config.muon_use_global_tp_shape,
                dump_ns_input_dir=config.muon_dump_ns_input_dir,
                dump_ns_input_steps=config.muon_dump_ns_input_steps,
            )
            init_state_fn = None
        elif config.optimizer == 'muonpl':
            if config.use_precision_aware_optimizer:
                raise NotImplementedError(
                    'MuonPL optimizer is not supported with precision-aware optimizer.'
                )
            optimizer = MuonPL(
                param_groups,
                lr=config.lr,
                wd=config.weight_decay,
                momentum=config.muon_momentum,
                nesterov=config.muon_nesterov,
                refresh_period=config.muonpl_refresh_period,
                c2=config.muonpl_c2,
                offstep_schedule=config.muonpl_offstep_schedule,
                use_distributed_q=config.muonpl_use_distributed_q,
                use_global_tp_shape=config.muon_use_global_tp_shape,
            )
            init_state_fn = None
        else:
            raise Exception('{} optimizer is not supported.'.format(config.optimizer))
    else:
        optimizer = None
        init_state_fn = None

    # Mixed precision optimizer.
    # - Note: both the Float16Optimizer and the DistributedOptimizer inherit
    #   from the MixedPrecisionOptimizer, which manages any optimizer where
    #   the model params and main params are distinct.
    if config.fp16 or config.bf16 or config.use_distributed_optimizer:

        # 核心：混合精度场景下需要 Grad Scaler
        # Grad scaler:
        #    if loss-scale is provided, instantiate the constant scaler.
        #    if we are using fp16 and loss-scale is not present, use a
        #       dynamic scaler.
        #    otherwise we are running in bf16 with no loss-scale so
        #       leave it as None.
        grad_scaler = None

        # Constant loss scale.
        if config.loss_scale:
            grad_scaler = ConstantGradScaler(config.loss_scale)

        # Dynamic loss scale.
        else:
            if config.fp16:
                grad_scaler = DynamicGradScaler(
                    initial_scale=config.initial_loss_scale,
                    min_scale=config.min_loss_scale,
                    growth_factor=2.0,
                    backoff_factor=0.5,
                    growth_interval=config.loss_scale_window,
                    hysteresis=config.hysteresis,
                )

        optimizer_args = [optimizer, config, grad_scaler, init_state_fn]
        if config.use_distributed_optimizer:
            # 核心：按配置选择分布式优化器包装
            optimizer_cls = DistributedOptimizer
            if config.optimizer == 'lamb':
                optimizer_cls = LambDistributedOptimizer
            elif config.optimizer == 'muon':
                optimizer_cls = MuonDistributedOptimizer
            elif config.optimizer in ('remuon', 'squareremuon', 'squareremuonv2'):
                optimizer_cls = ReMuonDistributedOptimizer
            elif config.optimizer == 'muonecho':
                optimizer_cls = MuonEchoDistributedOptimizer
            elif config.optimizer == 'distrib_muon':
                optimizer_cls = DistribMuonDistributedOptimizer
            elif config.optimizer == 'muonpl':
                optimizer_cls = MuonPLDistributedOptimizer
            optimizer = optimizer_cls(
                *optimizer_args,
                model_chunks=model_chunks,
                per_model_buffers=per_model_buffers,
                data_parallel_group=data_parallel_group,
                data_parallel_group_gloo=data_parallel_group_gloo,
                data_parallel_group_idx=data_parallel_group_idx,
                distributed_optimizer_instance_id=distributed_optimizer_instance_id,
            )
        else:
            # 核心：标准混合精度优化器包装
            optimizer_cls = Float16OptimizerWithFloat16Params
            if config.optimizer == 'muon':
                optimizer_cls = MuonOptimizer
            elif config.optimizer in ('remuon', 'squareremuon', 'squareremuonv2'):
                optimizer_cls = ReMuonOptimizer
            elif config.optimizer == 'muonecho':
                optimizer_cls = MuonEchoOptimizer
            elif config.optimizer == 'normuon':
                optimizer_cls = NormMuonOptimizer
            if config.optimizer in (
                'muon',
                'remuon',
                'squareremuon',
                'squareremuonv2',
                'muonecho',
                'normuon',
            ):
                optimizer = optimizer_cls(
                    *optimizer_args,
                    model_chunks=model_chunks,
                    per_model_buffers=per_model_buffers,
                )
            else:
                optimizer = optimizer_cls(*optimizer_args)
            setattr(optimizer, 'grad_stats_parallel_group', model_parallel_group)
    else:
        # 核心：纯 FP32 优化器包装
        # FP32 optimizer.
        optimizer = FP32Optimizer(optimizer, config, init_state_fn)
        setattr(optimizer, 'grad_stats_parallel_group', model_parallel_group)

    return optimizer


def get_megatron_optimizer(
    config: OptimizerConfig,
    model_chunks: List[MegatronModule],
    no_weight_decay_cond: Optional[Callable] = None,
    scale_lr_cond: Optional[Callable] = None,
    lr_mult: float = 1.0,
    use_gloo_process_groups: bool = True,
) -> MegatronOptimizer:
    """Retrieve the Megatron optimizer for model chunks.

    We use separate optimizers for expert parameters and non-expert parameters.

    Args:
        config (OptimizerConfig): optimizer configuration object.
        model_chunks (List[MegatronModule]): model chunks to get optimizer for.
        no_weight_decay_cond (func, optional): function to determine whether a parameter
            should not perform weight decay. Defaults to None.
        scale_lr_cond (func, optional): function to determine whether a parameter
            should have a scaled learning rate. Defaults to None.
        lr_mult (float, optional): learning rate multiplier for parameters that
            satisfy scale_lr_cond. Defaults to 1.0.
        use_gloo_process_groups (bool): if false, disable use of Gloo process groups
            in underlying Megatron optimizers.

    Returns:
        Instance of MegatronOptimizer.
    """

    # 核心：主入口，根据 config 和模型分块组装优化器
    log_single_rank(logger, logging.INFO, f'Setting up optimizer with config {config}')

    # Separate out first model chunk if overlapping param AG with optimizer step.
    # 核心：是否启用 overlap（参数 gather 与 optimizer step 交叠）
    if config.overlap_param_gather_with_optimizer_step:
        all_dense_model_chunks = [[model_chunks[0]], model_chunks[1:]]
        overlap_param_gather_with_optimizer_step_flags = [True, False]
    else:
        all_dense_model_chunks = [model_chunks]
        overlap_param_gather_with_optimizer_step_flags = [False]
    model_parallel_rank = torch.distributed.get_rank(mpu.get_model_parallel_group())

    if torch.distributed.get_world_size(
        mpu.get_data_parallel_group(with_context_parallel=True, partial_data_parallel=False)
    ) > torch.distributed.get_world_size(
        mpu.get_data_parallel_group(with_context_parallel=True, partial_data_parallel=True)
    ):
        # 核心：用于区分 inter/partial DP 的优化器实例 id
        distributed_optimizer_instance_id = torch.distributed.get_rank(
            mpu.get_inter_partial_data_parallel_group()
        )
    else:
        distributed_optimizer_instance_id = 0

    optimizers = []
    model_chunk_offset = 0
    ddp_config = model_chunks[0].ddp_config  # Use the first model chunk's DDP config
    if ddp_config.use_custom_fsdp:
        # 核心：自定义 FSDP 路径下，每个 chunk 独立构建优化器
        for model_chunk, overlap_param_gather_with_optimizer_step in zip(
            all_dense_model_chunks, overlap_param_gather_with_optimizer_step_flags
        ):
            param_groups, buffers = _get_param_groups_and_buffers(
                model_chunk,
                model_chunk_offset=model_chunk_offset,
                config=config,
                no_weight_decay_cond=no_weight_decay_cond,
                scale_lr_cond=scale_lr_cond,
                lr_mult=lr_mult,
                filter_fn=lambda g: True,
                buffer_name='buffers',
            )
            optimizers.extend(
                _build_optimizers_for_param_groups(
                    config,
                    model_chunks=model_chunk,
                    param_groups=param_groups,
                    per_model_buffers=buffers,
                    model_parallel_group=mpu.get_model_parallel_group(),
                    data_parallel_group=mpu.get_data_parallel_group(with_context_parallel=True),
                    data_parallel_group_gloo=mpu.get_data_parallel_group_gloo(
                        with_context_parallel=True
                    ),
                    data_parallel_group_idx=model_parallel_rank,
                )
            )
            model_chunk_offset += 1

        if len(optimizers) == 1:
            return optimizers[0]

        # 核心：多个优化器时用 ChainedOptimizer 统一管理
        return ChainedOptimizer(optimizers)

    for dense_model_chunks, overlap_param_gather_with_optimizer_step in zip(
        all_dense_model_chunks, overlap_param_gather_with_optimizer_step_flags
    ):
        # 核心：非专家参数（dense 部分）先构建优化器
        param_groups, buffers = _get_param_groups_and_buffers(
            dense_model_chunks,
            model_chunk_offset=model_chunk_offset,
            config=config,
            no_weight_decay_cond=no_weight_decay_cond,
            scale_lr_cond=scale_lr_cond,
            lr_mult=lr_mult,
            filter_fn=lambda g: not g['is_expert_parallel'],
            buffer_name='buffers',
        )
        for model_chunk in dense_model_chunks:
            model_chunk.overlap_param_gather_with_optimizer_step = (
                overlap_param_gather_with_optimizer_step
            )

        # Pass Gloo process groups into optimizer only if needed.
        # 核心：按需传入 Gloo 进程组（降低开销）
        if use_gloo_process_groups:
            data_parallel_group_gloo = mpu.get_data_parallel_group_gloo(
                with_context_parallel=True, partial_data_parallel=True
            )
        else:
            data_parallel_group_gloo = None
        optimizers.extend(
            _build_optimizers_for_param_groups(
                config,
                model_chunks=dense_model_chunks,
                param_groups=param_groups,
                per_model_buffers=buffers,
                model_parallel_group=mpu.get_model_parallel_group(),
                data_parallel_group=mpu.get_data_parallel_group(
                    with_context_parallel=True, partial_data_parallel=True
                ),
                data_parallel_group_gloo=data_parallel_group_gloo,
                data_parallel_group_idx=model_parallel_rank,
                distributed_optimizer_instance_id=distributed_optimizer_instance_id,
            )
        )
        model_chunk_offset += 1

    moe_param_groups, moe_buffers = _get_param_groups_and_buffers(
        model_chunks,
        model_chunk_offset=0,
        config=config,
        no_weight_decay_cond=no_weight_decay_cond,
        scale_lr_cond=scale_lr_cond,
        lr_mult=lr_mult,
        filter_fn=lambda g: g['is_expert_parallel'],
        buffer_name='expert_parallel_buffers',
    )
    if len(moe_param_groups) > 0:
        # 核心：专家并行（MoE）参数使用独立优化器
        model_parallel_rank = torch.distributed.get_rank(
            mpu.get_expert_tensor_model_pipeline_parallel_group()
        )
        # Pass Gloo process groups into optimizer only if needed.
        if use_gloo_process_groups:
            data_parallel_group_gloo = mpu.get_expert_data_parallel_group_gloo()
        else:
            data_parallel_group_gloo = None
        optimizers.extend(
            _build_optimizers_for_param_groups(
                config,
                model_chunks=model_chunks,
                param_groups=moe_param_groups,
                per_model_buffers=moe_buffers,
                model_parallel_group=mpu.get_expert_tensor_model_pipeline_parallel_group(),
                data_parallel_group=mpu.get_expert_data_parallel_group(),
                data_parallel_group_gloo=data_parallel_group_gloo,
                data_parallel_group_idx=model_parallel_rank,
            )
        )

    return ChainedOptimizer(optimizers)
