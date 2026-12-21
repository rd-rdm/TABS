from typing import Iterable, Optional

import torch

from .muon import (
    MUON_GRAM_NS_COEFFICIENTS,
    MUON_GRAM_NS_RESET_ITERATIONS,
    MUON_NS_COEFFICIENTS,
    _all_gather_grouped_expert_tensor_parallel_shards,
    _all_gather_tensor_parallel_shards,
    _get_grouped_expert_metadata,
    _get_grouped_expert_tensor_parallel_local_shard,
    _get_muon_gram_ns_compute_dtype,
    _get_muon_ns_compute_dtype,
    _normalize_muon_ns_compute_dtype,
    _get_muon_tp_info,
    _get_tensor_parallel_local_shard,
    _merge_split_qkv_tensor,
    _normalize_muon_tp_mode,
    _split_fused_qkv_tensor,
    adjust_lr_for_muon,
    apply_muon_update,
    get_or_create_fp32_momentum_buffer,
    muon_lr_scaling_uses_global_tp_shape,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
)


MUONECHO_Q_CACHE_VERSION = 2
MUONECHO_OFFSTEP_MODES = {"echo", "ns", "ds_ns"}
MUONECHO_OFFSTEP_NS_TAIL_COEFFICIENTS = (2.0, -1.5, 0.5)
MUONECHO_OFFSTEP_NS_TAIL_STEPS = 2


def _normalize_muonecho_offstep_mode(mode: str) -> str:
    normalized = str(mode).strip().lower().replace("-", "_")
    aliases = {
        "gram_ns": "echo",
        "gramns": "echo",
        "muonecho": "echo",
        "standard_ns": "ns",
        "deepseek_ns": "ds_ns",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in MUONECHO_OFFSTEP_MODES:
        raise ValueError(
            f"Unsupported MuonEcho offstep_mode={mode!r}. "
            f"Expected one of: {', '.join(sorted(MUONECHO_OFFSTEP_MODES))}."
        )
    return normalized


def _validate_muonecho_steps(steps: int) -> None:
    if steps < 0:
        raise ValueError(f"MuonEcho ns_steps must be >= 0, got {steps}.")
    if steps > len(MUON_GRAM_NS_COEFFICIENTS):
        raise ValueError(
            "MuonEcho currently supports at most "
            f"{len(MUON_GRAM_NS_COEFFICIENTS)} steps, got {steps}."
        )


def _validate_muonecho_refresh_interval(refresh_interval: int) -> None:
    if refresh_interval <= 0:
        raise ValueError(
            "MuonEcho echo_q_refresh_interval must be positive, "
            f"got {refresh_interval}."
        )


def _get_muonecho_offstep_ns_coefficients(
    steps: int,
) -> tuple[tuple[float, float, float], ...]:
    if steps < 0:
        raise ValueError(f"MuonEcho offstep_ns_steps must be >= 0, got {steps}.")

    tail_steps = min(int(steps), MUONECHO_OFFSTEP_NS_TAIL_STEPS)
    head_steps = int(steps) - tail_steps
    return (MUON_NS_COEFFICIENTS,) * head_steps + (
        MUONECHO_OFFSTEP_NS_TAIL_COEFFICIENTS,
    ) * tail_steps


def _muonecho_mode_uses_standard_ns(mode: str) -> bool:
    return mode in {"ns", "ds_ns"}


def _coerce_muonecho_step(step) -> int:
    if torch.is_tensor(step):
        step = step.item()
    return int(step)


def _should_refresh_muonecho_q(step_idx: int, refresh_interval: int) -> bool:
    return int(step_idx) % int(refresh_interval) == 0


def _batched_eye(batch_size: int, size: int, *, device, dtype) -> torch.Tensor:
    return torch.eye(size, device=device, dtype=dtype).expand(batch_size, -1, -1).clone()


def _canonicalize_matrix(matrix: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape={tuple(matrix.shape)}.")
    transposed = matrix.size(0) > matrix.size(1)
    if transposed:
        matrix = matrix.transpose(0, 1)
    return matrix, transposed


def _canonicalize_batched_matrix(matrix: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if matrix.ndim != 3:
        raise ValueError(f"Expected a batched 3D tensor, got shape={tuple(matrix.shape)}.")
    transposed = matrix.size(1) > matrix.size(2)
    if transposed:
        matrix = matrix.transpose(-2, -1)
    return matrix, transposed


def _resolve_q_cache_for_dense(
    q_cache: Optional[torch.Tensor],
    matrix_dim: int,
    *,
    device,
) -> Optional[torch.Tensor]:
    if (
        torch.is_tensor(q_cache)
        and q_cache.ndim == 2
        and tuple(q_cache.shape) == (matrix_dim, matrix_dim)
    ):
        if q_cache.device != device or q_cache.dtype != torch.float32:
            q_cache = q_cache.to(device=device, dtype=torch.float32)
        if not q_cache.is_contiguous():
            q_cache = q_cache.contiguous()
        return q_cache
    return None


def _resolve_q_cache_for_batched(
    q_cache: Optional[torch.Tensor],
    batch_size: int,
    matrix_dim: int,
    *,
    device,
) -> Optional[torch.Tensor]:
    if (
        torch.is_tensor(q_cache)
        and q_cache.ndim == 3
        and tuple(q_cache.shape) == (batch_size, matrix_dim, matrix_dim)
    ):
        if q_cache.device != device or q_cache.dtype != torch.float32:
            q_cache = q_cache.to(device=device, dtype=torch.float32)
        if not q_cache.is_contiguous():
            q_cache = q_cache.contiguous()
        return q_cache
    return None


def resolve_muonecho_state_q_cache(state: dict) -> object:
    if state.get("q_cache_version") != MUONECHO_Q_CACHE_VERSION:
        return None
    return state.get("q_cache")


def _run_muonecho_gram_ns_dense(
    normalized_matrix: torch.Tensor,
    steps: int,
    *,
    return_q_cache: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    _validate_muonecho_steps(steps)
    if normalized_matrix.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape={tuple(normalized_matrix.shape)}.")

    matrix_dim = normalized_matrix.size(0)
    if steps == 0:
        q_next = None
        if return_q_cache:
            q_next = torch.eye(matrix_dim, device=normalized_matrix.device, dtype=torch.float32)
        return normalized_matrix, q_next

    x = normalized_matrix
    r = x @ x.transpose(0, 1)
    identity = torch.eye(matrix_dim, device=x.device, dtype=x.dtype)
    q_applied = None
    if return_q_cache:
        q_applied = torch.eye(matrix_dim, device=x.device, dtype=torch.float32)
    q = None

    for idx, (a, b, c) in enumerate(MUON_GRAM_NS_COEFFICIENTS[:steps]):
        if idx in MUON_GRAM_NS_RESET_ITERATIONS and idx != 0:
            x = q @ x
            if return_q_cache:
                q_applied = q.float() @ q_applied
            r = x @ x.transpose(0, 1)
            q = None

        z = torch.addmm(r, r, r, beta=b, alpha=c)
        if idx == 0 or idx in MUON_GRAM_NS_RESET_ITERATIONS:
            q = z + a * identity
        else:
            q = torch.addmm(q, q, z, beta=a)

        if idx < steps - 1 and (idx + 1) not in MUON_GRAM_NS_RESET_ITERATIONS:
            rz = torch.addmm(r, r, z, beta=a)
            r = torch.addmm(rz, z, rz, beta=a)

    q_next = q.float() @ q_applied if return_q_cache else None
    return q @ x, q_next


def _run_muonecho_gram_ns_batched(
    normalized_matrix: torch.Tensor,
    steps: int,
    *,
    return_q_cache: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    _validate_muonecho_steps(steps)
    if normalized_matrix.ndim != 3:
        raise ValueError(
            f"Expected a batched 3D tensor, got shape={tuple(normalized_matrix.shape)}."
        )

    batch_size, matrix_dim, _ = normalized_matrix.shape
    if steps == 0:
        q_next = None
        if return_q_cache:
            q_next = _batched_eye(
                batch_size, matrix_dim, device=normalized_matrix.device, dtype=torch.float32
            )
        return normalized_matrix, q_next

    x = normalized_matrix
    r = torch.bmm(x, x.transpose(-2, -1))
    identity = _batched_eye(batch_size, matrix_dim, device=x.device, dtype=x.dtype)
    q_applied = None
    if return_q_cache:
        q_applied = _batched_eye(batch_size, matrix_dim, device=x.device, dtype=torch.float32)
    q = None

    for idx, (a, b, c) in enumerate(MUON_GRAM_NS_COEFFICIENTS[:steps]):
        if idx in MUON_GRAM_NS_RESET_ITERATIONS and idx != 0:
            x = torch.bmm(q, x)
            if return_q_cache:
                q_applied = torch.bmm(q.float(), q_applied)
            r = torch.bmm(x, x.transpose(-2, -1))
            q = None

        z = torch.baddbmm(r, r, r, beta=b, alpha=c)
        if idx == 0 or idx in MUON_GRAM_NS_RESET_ITERATIONS:
            q = z + a * identity
        else:
            q = torch.baddbmm(q, q, z, beta=a)

        if idx < steps - 1 and (idx + 1) not in MUON_GRAM_NS_RESET_ITERATIONS:
            rz = torch.baddbmm(r, r, z, beta=a)
            r = torch.baddbmm(rz, z, rz, beta=a)

    q_next = torch.bmm(q.float(), q_applied) if return_q_cache else None
    return torch.bmm(q, x), q_next


def muonecho_gram_newtonschulz5(
    matrix: torch.Tensor,
    *,
    steps: int,
    q_prev: Optional[torch.Tensor] = None,
    return_q_cache: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    canonical_matrix, transposed = _canonicalize_matrix(matrix.float())
    q_prev_dense = _resolve_q_cache_for_dense(
        q_prev, canonical_matrix.size(0), device=canonical_matrix.device
    )
    echoed_matrix = canonical_matrix if q_prev_dense is None else q_prev_dense @ canonical_matrix
    normalized = echoed_matrix / (echoed_matrix.norm() + 1e-7)
    compute_dtype = _get_muon_gram_ns_compute_dtype(normalized)
    output, q_next = _run_muonecho_gram_ns_dense(
        normalized.to(compute_dtype),
        steps,
        return_q_cache=return_q_cache,
    )
    if transposed:
        output = output.transpose(0, 1)
    return output, q_next


def muonecho_gram_newtonschulz5_batched(
    matrix: torch.Tensor,
    *,
    steps: int,
    q_prev: Optional[torch.Tensor] = None,
    return_q_cache: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    canonical_matrix, transposed = _canonicalize_batched_matrix(matrix.float())
    batch_size, matrix_dim, _ = canonical_matrix.shape
    q_prev_batched = _resolve_q_cache_for_batched(
        q_prev, batch_size, matrix_dim, device=canonical_matrix.device
    )
    echoed_matrix = (
        canonical_matrix if q_prev_batched is None else torch.bmm(q_prev_batched, canonical_matrix)
    )
    norms = echoed_matrix.flatten(1).norm(dim=1).unsqueeze(-1).unsqueeze(-1)
    normalized = echoed_matrix / (norms + 1e-7)
    compute_dtype = _get_muon_gram_ns_compute_dtype(normalized)
    output, q_next = _run_muonecho_gram_ns_batched(
        normalized.to(compute_dtype),
        steps,
        return_q_cache=return_q_cache,
    )
    if transposed:
        output = output.transpose(-2, -1)
    return output, q_next


def _apply_muonecho(
    grad_for_update: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    *,
    ns_steps: int,
    q_cache=None,
    return_q_cache: bool = True,
) -> tuple[torch.Tensor, object]:
    expert_metadata = _get_grouped_expert_metadata(metadata_param)
    if expert_metadata is not None:
        num_local_experts, expert_inner_shape = expert_metadata
        grad_3d = grad_for_update.reshape(num_local_experts, *expert_inner_shape)
        update_3d, q_next = muonecho_gram_newtonschulz5_batched(
            grad_3d,
            steps=ns_steps,
            q_prev=q_cache,
            return_q_cache=return_q_cache,
        )
        return update_3d.reshape_as(grad_for_update), q_next
    return muonecho_gram_newtonschulz5(
        grad_for_update,
        steps=ns_steps,
        q_prev=q_cache,
        return_q_cache=return_q_cache,
    )


def _apply_muonecho_with_tp(
    grad_for_update: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    *,
    ns_steps: int,
    q_cache=None,
    tp_mode: str,
    return_q_cache: bool = True,
) -> tuple[torch.Tensor, object]:
    tp_mode = _normalize_muon_tp_mode(tp_mode)
    tp_enabled, tp_world_size, tp_rank, tp_group, partition_dim = _get_muon_tp_info(
        metadata_param, tp_mode
    )
    if not tp_enabled:
        return _apply_muonecho(
            grad_for_update,
            metadata_param,
            ns_steps=ns_steps,
            q_cache=q_cache,
            return_q_cache=return_q_cache,
        )

    expert_metadata = _get_grouped_expert_metadata(metadata_param)
    if expert_metadata is not None:
        full_grad_3d = _all_gather_grouped_expert_tensor_parallel_shards(
            grad_for_update,
            metadata_param,
            tp_group,
            tp_world_size,
            partition_dim,
        )
        full_update_3d, q_next = muonecho_gram_newtonschulz5_batched(
            full_grad_3d,
            steps=ns_steps,
            q_prev=q_cache,
            return_q_cache=return_q_cache,
        )
        local_update = _get_grouped_expert_tensor_parallel_local_shard(
            full_update_3d,
            metadata_param,
            tuple(int(dim) for dim in grad_for_update.shape),
            tp_rank,
            partition_dim,
        )
        return local_update, q_next

    full_grad = _all_gather_tensor_parallel_shards(
        grad_for_update,
        tp_group,
        tp_world_size,
        partition_dim,
    )
    full_update, q_next = _apply_muonecho(
        full_grad,
        metadata_param,
        ns_steps=ns_steps,
        q_cache=q_cache,
        return_q_cache=return_q_cache,
    )
    local_update = _get_tensor_parallel_local_shard(
        full_update,
        tuple(int(dim) for dim in grad_for_update.shape),
        tp_rank,
        partition_dim,
    )
    return local_update, q_next


def _split_q_cache(q_cache) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    if isinstance(q_cache, tuple) and len(q_cache) == 3:
        return q_cache
    return None, None, None


def _get_muonecho_q_apply_dtype(matrix: torch.Tensor, ns_compute_dtype: str) -> torch.dtype:
    if matrix.device.type == "cpu":
        return torch.float32
    return _get_muon_ns_compute_dtype(ns_compute_dtype)


def _apply_q_cache_to_dense_matrix(
    matrix: torch.Tensor,
    q_cache,
    *,
    ns_compute_dtype: str,
) -> torch.Tensor:
    canonical_matrix, transposed = _canonicalize_matrix(matrix)
    q_prev = _resolve_q_cache_for_dense(
        q_cache, canonical_matrix.size(0), device=canonical_matrix.device
    )
    if q_prev is None:
        return matrix

    compute_dtype = _get_muonecho_q_apply_dtype(canonical_matrix, ns_compute_dtype)
    echoed = q_prev.to(dtype=compute_dtype) @ canonical_matrix.to(dtype=compute_dtype)
    if transposed:
        echoed = echoed.transpose(0, 1)
    return echoed.contiguous()


def _apply_q_cache_to_batched_matrix(
    matrix: torch.Tensor,
    q_cache,
    *,
    ns_compute_dtype: str,
) -> torch.Tensor:
    canonical_matrix, transposed = _canonicalize_batched_matrix(matrix)
    batch_size, matrix_dim, _ = canonical_matrix.shape
    q_prev = _resolve_q_cache_for_batched(
        q_cache, batch_size, matrix_dim, device=canonical_matrix.device
    )
    if q_prev is None:
        return matrix

    compute_dtype = _get_muonecho_q_apply_dtype(canonical_matrix, ns_compute_dtype)
    echoed = torch.bmm(q_prev.to(dtype=compute_dtype), canonical_matrix.to(dtype=compute_dtype))
    if transposed:
        echoed = echoed.transpose(-2, -1)
    return echoed.contiguous()


def _apply_muonecho_standard_ns(
    grad_for_update: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    *,
    ns_steps: int,
    q_cache=None,
    ns_compute_dtype: str,
    use_ds_ns_coefficients: bool = False,
) -> torch.Tensor:
    ns_coefficients = (
        _get_muonecho_offstep_ns_coefficients(ns_steps)
        if use_ds_ns_coefficients
        else None
    )
    expert_metadata = _get_grouped_expert_metadata(metadata_param)
    if expert_metadata is not None:
        num_local_experts, expert_inner_shape = expert_metadata
        grad_3d = grad_for_update.reshape(num_local_experts, *expert_inner_shape)
        echoed_3d = _apply_q_cache_to_batched_matrix(
            grad_3d, q_cache, ns_compute_dtype=ns_compute_dtype
        )
        update_3d = zeropower_via_newtonschulz5_batched(
            echoed_3d,
            steps=ns_steps,
            compute_dtype=ns_compute_dtype,
            coefficients=ns_coefficients,
        )
        return update_3d.reshape_as(grad_for_update)

    echoed = _apply_q_cache_to_dense_matrix(
        grad_for_update, q_cache, ns_compute_dtype=ns_compute_dtype
    )
    return zeropower_via_newtonschulz5(
        echoed,
        steps=ns_steps,
        compute_dtype=ns_compute_dtype,
        coefficients=ns_coefficients,
    )


def _apply_muonecho_standard_ns_with_tp(
    grad_for_update: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    *,
    ns_steps: int,
    q_cache=None,
    ns_compute_dtype: str,
    tp_mode: str,
    use_ds_ns_coefficients: bool = False,
) -> torch.Tensor:
    tp_mode = _normalize_muon_tp_mode(tp_mode)
    tp_enabled, tp_world_size, tp_rank, tp_group, partition_dim = _get_muon_tp_info(
        metadata_param, tp_mode
    )
    if not tp_enabled:
        return _apply_muonecho_standard_ns(
            grad_for_update,
            metadata_param,
            ns_steps=ns_steps,
            q_cache=q_cache,
            ns_compute_dtype=ns_compute_dtype,
            use_ds_ns_coefficients=use_ds_ns_coefficients,
        )

    ns_coefficients = (
        _get_muonecho_offstep_ns_coefficients(ns_steps)
        if use_ds_ns_coefficients
        else None
    )
    expert_metadata = _get_grouped_expert_metadata(metadata_param)
    if expert_metadata is not None:
        full_grad_3d = _all_gather_grouped_expert_tensor_parallel_shards(
            grad_for_update,
            metadata_param,
            tp_group,
            tp_world_size,
            partition_dim,
        )
        echoed_3d = _apply_q_cache_to_batched_matrix(
            full_grad_3d, q_cache, ns_compute_dtype=ns_compute_dtype
        )
        full_update_3d = zeropower_via_newtonschulz5_batched(
            echoed_3d,
            steps=ns_steps,
            compute_dtype=ns_compute_dtype,
            coefficients=ns_coefficients,
        )
        return _get_grouped_expert_tensor_parallel_local_shard(
            full_update_3d,
            metadata_param,
            tuple(int(dim) for dim in grad_for_update.shape),
            tp_rank,
            partition_dim,
        )

    full_grad = _all_gather_tensor_parallel_shards(
        grad_for_update,
        tp_group,
        tp_world_size,
        partition_dim,
    )
    echoed = _apply_q_cache_to_dense_matrix(
        full_grad, q_cache, ns_compute_dtype=ns_compute_dtype
    )
    full_update = zeropower_via_newtonschulz5(
        echoed,
        steps=ns_steps,
        compute_dtype=ns_compute_dtype,
        coefficients=ns_coefficients,
    )
    return _get_tensor_parallel_local_shard(
        full_update,
        tuple(int(dim) for dim in grad_for_update.shape),
        tp_rank,
        partition_dim,
    )


def compute_muonecho_update(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    *,
    momentum: float,
    nesterov: bool,
    ns_steps: int,
    q_cache=None,
    return_q_cache: bool = True,
    muonecho_mode: str = "echo",
    ns_compute_dtype: str = "bf16",
    ns_fused_qkv: bool = True,
    tp_mode: str = "blockwise",
) -> tuple[torch.Tensor, object]:
    if grad.ndim != 2:
        raise ValueError(f"MuonEcho only supports 2D grads. Got shape {tuple(grad.shape)}.")
    _validate_muonecho_steps(ns_steps)
    muonecho_mode = _normalize_muonecho_offstep_mode(muonecho_mode)
    ns_compute_dtype = _normalize_muon_ns_compute_dtype(ns_compute_dtype)
    tp_mode = _normalize_muon_tp_mode(tp_mode)

    grad_fp32 = grad if grad.dtype == torch.float32 else grad.float()
    momentum_buffer.mul_(momentum).add_(grad_fp32)
    if nesterov:
        grad_for_update = grad_fp32.add(momentum_buffer, alpha=momentum)
    else:
        grad_for_update = momentum_buffer

    if getattr(metadata_param, "is_qkv", False) and not ns_fused_qkv:
        q_cache_q, q_cache_k, q_cache_v = _split_q_cache(q_cache)
        qkv_parts, num_query_groups = _split_fused_qkv_tensor(grad_for_update, metadata_param)
        qkv_outputs = []
        qkv_caches = []
        for part, part_q_cache in zip(qkv_parts, (q_cache_q, q_cache_k, q_cache_v)):
            if _muonecho_mode_uses_standard_ns(muonecho_mode):
                part_update = _apply_muonecho_standard_ns_with_tp(
                    part,
                    metadata_param,
                    ns_steps=ns_steps,
                    q_cache=part_q_cache,
                    ns_compute_dtype=ns_compute_dtype,
                    tp_mode=tp_mode,
                    use_ds_ns_coefficients=muonecho_mode == "ds_ns",
                )
                part_q_next = None
            else:
                part_update, part_q_next = _apply_muonecho_with_tp(
                    part,
                    metadata_param,
                    ns_steps=ns_steps,
                    q_cache=part_q_cache,
                    return_q_cache=return_q_cache,
                    tp_mode=tp_mode,
                )
            qkv_outputs.append(part_update)
            if return_q_cache:
                qkv_caches.append(part_q_next)
        return _merge_split_qkv_tensor(
            qkv_outputs,
            tuple(grad_for_update.shape),
            num_query_groups,
        ), tuple(qkv_caches) if return_q_cache else None

    if _muonecho_mode_uses_standard_ns(muonecho_mode):
        return (
            _apply_muonecho_standard_ns_with_tp(
                grad_for_update,
                metadata_param,
                ns_steps=ns_steps,
                q_cache=q_cache,
                ns_compute_dtype=ns_compute_dtype,
                tp_mode=tp_mode,
                use_ds_ns_coefficients=muonecho_mode == "ds_ns",
            ),
            None,
        )

    return _apply_muonecho_with_tp(
        grad_for_update,
        metadata_param,
        ns_steps=ns_steps,
        q_cache=q_cache,
        return_q_cache=return_q_cache,
        tp_mode=tp_mode,
    )


def compute_muonecho_update_and_lr(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    *,
    momentum: float,
    nesterov: bool,
    ns_steps: int,
    q_cache=None,
    return_q_cache: bool = True,
    muonecho_mode: str = "echo",
    ns_compute_dtype: str = "bf16",
    ns_fused_qkv: bool = True,
    tp_mode: str = "blockwise",
    lr: float,
    use_global_tp_shape: bool = False,
) -> tuple[torch.Tensor, float, object]:
    del use_global_tp_shape
    effective_use_global_tp_shape = muon_lr_scaling_uses_global_tp_shape(tp_mode)
    update, q_next = compute_muonecho_update(
        grad,
        momentum_buffer,
        metadata_param,
        momentum=momentum,
        nesterov=nesterov,
        ns_steps=ns_steps,
        q_cache=q_cache,
        return_q_cache=return_q_cache,
        muonecho_mode=muonecho_mode,
        ns_compute_dtype=ns_compute_dtype,
        ns_fused_qkv=ns_fused_qkv,
        tp_mode=tp_mode,
    )

    if getattr(metadata_param, "is_qkv", False) and not ns_fused_qkv:
        qkv_updates, num_query_groups = _split_fused_qkv_tensor(update, metadata_param)
        qkv_updates = [
            part
            * adjust_lr_for_muon(
                lr,
                part.shape,
                use_global_tp_shape=effective_use_global_tp_shape,
                reference_param=metadata_param,
            )
            for part in qkv_updates
        ]
        return (
            _merge_split_qkv_tensor(qkv_updates, tuple(update.shape), num_query_groups),
            1.0,
            q_next,
        )

    return (
        update,
        adjust_lr_for_muon(
            lr, metadata_param, use_global_tp_shape=effective_use_global_tp_shape
        ),
        q_next,
    )


class MuonEcho(torch.optim.Optimizer):
    """MuonEcho optimizer with periodically refreshed Echo Gram-NS left factors."""

    state_keys = ["momentum_buffer"]

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        echo_q_refresh_interval: int = 1,
        use_global_tp_shape: bool = False,
        offstep_mode: str = "echo",
        offstep_ns_steps: Optional[int] = None,
        ns_compute_dtype: str = "bf16",
        ns_fused_qkv: bool = True,
        tp_mode: str = "blockwise",
    ):
        _validate_muonecho_steps(ns_steps)
        _validate_muonecho_refresh_interval(echo_q_refresh_interval)
        offstep_mode = _normalize_muonecho_offstep_mode(offstep_mode)
        if offstep_ns_steps is not None:
            offstep_ns_steps = int(offstep_ns_steps)
            if offstep_ns_steps < 0:
                raise ValueError(
                    f"MuonEcho offstep_ns_steps must be >= 0, got {offstep_ns_steps}."
                )
        ns_compute_dtype = _normalize_muon_ns_compute_dtype(ns_compute_dtype)
        tp_mode = _normalize_muon_tp_mode(tp_mode)
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            echo_q_refresh_interval=echo_q_refresh_interval,
            use_global_tp_shape=use_global_tp_shape,
            offstep_mode=offstep_mode,
            offstep_ns_steps=offstep_ns_steps,
            ns_compute_dtype=ns_compute_dtype,
            ns_fused_qkv=ns_fused_qkv,
            tp_mode=tp_mode,
        )
        super().__init__(params, defaults)

        for group in self.param_groups:
            for param in group["params"]:
                if param.ndim != 2:
                    raise ValueError(
                        f"MuonEcho only supports 2D params. Got shape {tuple(param.shape)}."
                    )

    @torch.no_grad()
    def step(self, closure: Optional[callable] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            echo_q_refresh_interval = group.get("echo_q_refresh_interval", 1)
            use_global_tp_shape = group.get("use_global_tp_shape", False)
            offstep_mode = group.get("offstep_mode", "echo")
            offstep_ns_steps = group.get("offstep_ns_steps")
            ns_compute_dtype = group.get("ns_compute_dtype", "bf16")
            ns_fused_qkv = group.get("ns_fused_qkv", True)
            tp_mode = group.get("tp_mode", "blockwise")

            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue

                state = self.state[param]
                if "step" not in state:
                    state["step"] = 0
                step_idx = _coerce_muonecho_step(state["step"])
                refresh_q = _should_refresh_muonecho_q(step_idx, echo_q_refresh_interval)
                muonecho_mode = "echo" if refresh_q else offstep_mode
                effective_ns_steps = (
                    offstep_ns_steps
                    if _muonecho_mode_uses_standard_ns(muonecho_mode)
                    and offstep_ns_steps is not None
                    else ns_steps
                )
                buffer = get_or_create_fp32_momentum_buffer(state, param)
                update, adjusted_lr, q_next = compute_muonecho_update_and_lr(
                    grad,
                    buffer,
                    param,
                    momentum=momentum,
                    nesterov=nesterov,
                    ns_steps=effective_ns_steps,
                    q_cache=(
                        None
                        if refresh_q
                        else resolve_muonecho_state_q_cache(state)
                    ),
                    return_q_cache=refresh_q,
                    muonecho_mode=muonecho_mode,
                    ns_compute_dtype=ns_compute_dtype,
                    ns_fused_qkv=ns_fused_qkv,
                    tp_mode=tp_mode,
                    lr=lr,
                    use_global_tp_shape=use_global_tp_shape,
                )
                apply_muon_update(
                    param,
                    update,
                    lr=lr,
                    weight_decay=weight_decay,
                    adjusted_lr=adjusted_lr,
                )
                if refresh_q:
                    state["q_cache"] = q_next
                    state["q_cache_version"] = MUONECHO_Q_CACHE_VERSION
                state["step"] = step_idx + 1

        return loss