# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

import math
import os
import re
from typing import Iterable, MutableMapping, Optional

import torch


MUON_GRAM_NS_COEFFICIENTS = (
    (8.28721201814563 / 1.05, -23.595886519098837 / (1.05**3), 17.300387312530933 / (1.05**5)),
    (4.107059111542203 / 1.05, -2.9478499167379106 / (1.05**3), 0.5448431082926601 / (1.05**5)),
    (3.9486908534822946 / 1.05, -2.908902115962949 / (1.05**3), 0.5518191394370137 / (1.05**5)),
    (3.3184196573706015 / 1.05, -2.488488024314874 / (1.05**3), 0.51004894012372 / (1.05**5)),
    (2.300652019954817 / 1.05, -1.6689039845747493 / (1.05**3), 0.4188073119525673 / (1.05**5)),
)
MUON_GRAM_NS_RESET_ITERATIONS = (2,)
MUON_NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
MUON_ZEROPOWER_MODES = {"ns", "gram_ns"}
MUON_TP_MODES = {"blockwise", "duplicated"}
MUON_NS_COMPUTE_DTYPES = {"bf16", "fp16"}
_MUON_NS_INPUT_DUMP_ID = 0


def _normalize_muon_zeropower_mode(mode: str) -> str:
    normalized = str(mode).strip().lower().replace("-", "_")
    aliases = {
        "newton_schulz": "ns",
        "gram_newton_schulz": "gram_ns",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in MUON_ZEROPOWER_MODES:
        raise ValueError(
            f"Unsupported Muon zeropower_mode={mode!r}. "
            f"Expected one of: {', '.join(sorted(MUON_ZEROPOWER_MODES))}."
        )
    return normalized


def _normalize_muon_tp_mode(mode: str) -> str:
    normalized = str(mode).strip().lower().replace("-", "_")
    if normalized not in MUON_TP_MODES:
        raise ValueError(
            f"Unsupported Muon tp_mode={mode!r}. "
            f"Expected one of: {', '.join(sorted(MUON_TP_MODES))}."
        )
    return normalized


def _normalize_muon_ns_compute_dtype(compute_dtype: str) -> str:
    normalized = str(compute_dtype).strip().lower()
    aliases = {
        "bfloat16": "bf16",
        "torch.bfloat16": "bf16",
        "float16": "fp16",
        "half": "fp16",
        "torch.float16": "fp16",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in MUON_NS_COMPUTE_DTYPES:
        raise ValueError(
            f"Unsupported Muon ns_compute_dtype={compute_dtype!r}. "
            f"Expected one of: {', '.join(sorted(MUON_NS_COMPUTE_DTYPES))}."
        )
    return normalized


def _get_muon_ns_compute_dtype(compute_dtype: str) -> torch.dtype:
    normalized = _normalize_muon_ns_compute_dtype(compute_dtype)
    return torch.float16 if normalized == "fp16" else torch.bfloat16


def _parse_muon_ns_input_dump_steps(dump_steps) -> set[int]:
    if dump_steps is None:
        return set()
    if isinstance(dump_steps, str):
        if not dump_steps.strip():
            return set()
        pieces = re.split(r"[,;\s]+", dump_steps.strip())
    else:
        pieces = dump_steps

    steps = set()
    for piece in pieces:
        if piece is None or piece == "":
            continue
        step = int(piece)
        if step > 0:
            steps.add(step)
    return steps


def _advance_muon_ns_input_dump_step(
    param_state: Optional[MutableMapping],
    dump_dir: str = "",
    dump_steps=None,
) -> Optional[int]:
    if not dump_dir or not _parse_muon_ns_input_dump_steps(dump_steps):
        return None
    if param_state is None:
        return None

    step = int(param_state.get("muon_ns_input_dump_step", 0)) + 1
    param_state["muon_ns_input_dump_step"] = step
    if step not in _parse_muon_ns_input_dump_steps(dump_steps):
        return None
    return step


def _get_or_create_muon_ns_input_dump_id(param_state: Optional[MutableMapping]) -> int:
    global _MUON_NS_INPUT_DUMP_ID
    if param_state is None:
        _MUON_NS_INPUT_DUMP_ID += 1
        return _MUON_NS_INPUT_DUMP_ID

    dump_id = param_state.get("muon_ns_input_dump_id")
    if dump_id is None:
        _MUON_NS_INPUT_DUMP_ID += 1
        dump_id = _MUON_NS_INPUT_DUMP_ID
        param_state["muon_ns_input_dump_id"] = dump_id
    return int(dump_id)


def _distributed_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def _safe_muon_dump_tag(tag: str) -> str:
    tag = str(tag).strip() or "matrix"
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", tag)


def _dump_muon_ns_input(
    tensor: torch.Tensor,
    param_state: Optional[MutableMapping],
    *,
    dump_dir: str = "",
    dump_step: Optional[int] = None,
    dump_tag: str = "muon",
) -> None:
    if not dump_dir or dump_step is None:
        return

    rank = _distributed_rank()
    dump_id = _get_or_create_muon_ns_input_dump_id(param_state)
    name = param_state.get("muon_ns_input_dump_name") if param_state is not None else None
    name_tag = ""
    if name:
        name_tag = "_" + _safe_muon_dump_tag(str(name))[:180]
    shape_tag = "x".join(str(int(dim)) for dim in tensor.shape)
    step_dir = os.path.join(dump_dir, f"rank{rank:05d}", f"step{int(dump_step):07d}")
    os.makedirs(step_dir, exist_ok=True)
    path = os.path.join(
        step_dir,
        f"ns_input_{_safe_muon_dump_tag(dump_tag)}_param{dump_id:06d}{name_tag}_shape{shape_tag}.pt",
    )
    torch.save(tensor.detach().cpu(), path)


def _get_muon_ns_coefficients(
    steps: int,
    coefficients: Optional[Iterable[tuple[float, float, float]]] = None,
) -> tuple[tuple[float, float, float], ...]:
    if coefficients is None:
        return (MUON_NS_COEFFICIENTS,) * steps

    coefficient_list = tuple(coefficients)
    if len(coefficient_list) != steps:
        raise ValueError(
            f"Expected {steps} Newton-Schulz coefficient sets, got {len(coefficient_list)}."
        )
    return coefficient_list


def _validate_muon_gram_ns_steps(steps: int) -> None:
    if steps > len(MUON_GRAM_NS_COEFFICIENTS):
        raise ValueError(
            "Muon gram_ns currently supports at most "
            f"{len(MUON_GRAM_NS_COEFFICIENTS)} steps, got {steps}."
        )


def _get_muon_gram_ns_compute_dtype(tensor: torch.Tensor) -> torch.dtype:
    if tensor.device.type == "cpu":
        return tensor.dtype
    return torch.float16


def _batched_eye(batch_size: int, size: int, *, device, dtype) -> torch.Tensor:
    return torch.eye(size, device=device, dtype=dtype).expand(batch_size, -1, -1).clone()


def _resolve_qkv_split_shapes(metadata_param: torch.nn.Parameter) -> tuple[int, int, int]:
    split_shapes = getattr(metadata_param, "qkv_split_shapes", None)
    if split_shapes is None:
        raise ValueError("Missing qkv_split_shapes on Muon QKV parameter.")
    if len(split_shapes) != 3:
        raise ValueError(
            f"Expected 3 qkv split sizes, got {tuple(split_shapes)}."
        )
    return tuple(int(dim) for dim in split_shapes)


def _split_fused_qkv_tensor(
    tensor: torch.Tensor, metadata_param: torch.nn.Parameter
) -> tuple[list[torch.Tensor], int]:
    if tensor.ndim != 2:
        raise ValueError(f"Expected fused QKV tensor to be 2D, got shape={tuple(tensor.shape)}.")

    split_shapes = _resolve_qkv_split_shapes(metadata_param)
    fused_qkv_width = sum(split_shapes)
    if fused_qkv_width <= 0:
        raise ValueError(f"Invalid qkv_split_shapes={split_shapes}.")
    if tensor.size(0) % fused_qkv_width != 0:
        raise ValueError(
            "Fused QKV tensor row dimension must be divisible by the per-group fused width: "
            f"shape={tuple(tensor.shape)}, qkv_split_shapes={split_shapes}."
        )

    num_query_groups = tensor.size(0) // fused_qkv_width
    reshaped = tensor.reshape(num_query_groups, fused_qkv_width, tensor.size(1))
    parts = torch.split(reshaped, split_shapes, dim=1)
    return [part.reshape(-1, tensor.size(1)) for part in parts], num_query_groups


def _merge_split_qkv_tensor(
    parts: list[torch.Tensor], reference_shape: tuple[int, int], num_query_groups: int
) -> torch.Tensor:
    if len(parts) != 3:
        raise ValueError(f"Expected 3 QKV parts, got {len(parts)}.")

    merged = torch.cat(
        [part.reshape(num_query_groups, -1, reference_shape[1]) for part in parts], dim=1
    )
    return merged.reshape(reference_shape)


def zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int,
    *,
    compute_dtype: str = "bf16",
    coefficients: Optional[Iterable[tuple[float, float, float]]] = None,
) -> torch.Tensor:
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G.

    We opt to use a quintic iteration whose coefficients are selected to maximize
    the slope at zero. For the purpose of minimizing steps, it turns out to be
    empirically effective to keep increasing the slope at zero even beyond the point
    where the iteration no longer converges all the way to one everywhere on the interval.
    This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5).
    """
    assert len(G.shape) == 2, f"Expected 2D tensor, got {G.shape}"
    ns_coefficients = _get_muon_ns_coefficients(steps, coefficients)
    X = G.to(dtype=_get_muon_ns_compute_dtype(compute_dtype))
    if G.size(0) > G.size(1):
        X = X.T
    # Ensure spectral norm is at most 1.
    X = X / (X.norm() + 1e-7)
    # Perform the NS iterations.
    for a, b, c in ns_coefficients:
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(0) > G.size(1):
        X = X.T
    return X


def zeropower_via_gram_newtonschulz5(G: torch.Tensor, steps: int) -> torch.Tensor:
    """Gram Newton-Schulz zeropower with a single restart after stage 2."""
    assert len(G.shape) == 2, f"Expected 2D tensor, got {G.shape}"
    _validate_muon_gram_ns_steps(steps)

    X = G.float()
    should_transpose = X.size(0) > X.size(1)
    if should_transpose:
        X = X.T

    compute_dtype = _get_muon_gram_ns_compute_dtype(X)
    X = (X / (X.norm() + 1e-7)).to(compute_dtype)
    if steps == 0:
        return X.T if should_transpose else X

    R = X @ X.T
    I = torch.eye(R.size(0), device=X.device, dtype=X.dtype)
    Q = None

    for idx, (a, b, c) in enumerate(MUON_GRAM_NS_COEFFICIENTS[:steps]):
        if idx in MUON_GRAM_NS_RESET_ITERATIONS and idx != 0:
            X = Q @ X
            R = X @ X.T
            Q = None

        Z = torch.addmm(R, R, R, beta=b, alpha=c)
        if idx == 0 or idx in MUON_GRAM_NS_RESET_ITERATIONS:
            Q = Z + a * I
        else:
            Q = torch.addmm(Q, Q, Z, beta=a)

        if idx < steps - 1 and (idx + 1) not in MUON_GRAM_NS_RESET_ITERATIONS:
            RZ = torch.addmm(R, R, Z, beta=a)
            R = torch.addmm(RZ, Z, RZ, beta=a)

    X = Q @ X
    if should_transpose:
        X = X.T
    return X


def zeropower_via_newtonschulz5_batched(
    G: torch.Tensor,
    steps: int,
    *,
    compute_dtype: str = "bf16",
    coefficients: Optional[Iterable[tuple[float, float, float]]] = None,
) -> torch.Tensor:
    """Batched Newton-Schulz iteration for (E, A, B) tensors.

    Applies per-expert orthogonalization in parallel using batched matmul.
    This is used for GroupedMLP expert weights where multiple independent expert
    matrices are stacked into a single 2D parameter.
    """
    assert len(G.shape) == 3, f"Expected 3D tensor (E, A, B), got {G.shape}"
    ns_coefficients = _get_muon_ns_coefficients(steps, coefficients)
    X = G.to(dtype=_get_muon_ns_compute_dtype(compute_dtype))
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(-2, -1)  # (E, B, A) — ensure rows <= cols
    # Normalize each expert's matrix independently.
    norms = X.flatten(1).norm(dim=1).unsqueeze(-1).unsqueeze(-1)  # (E, 1, 1)
    X = X / (norms + 1e-7)
    # Perform the NS iterations with batched matmul.
    for a, b, c in ns_coefficients:
        A = torch.bmm(X, X.transpose(-2, -1))  # (E, min_dim, min_dim)
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)

    if transposed:
        X = X.transpose(-2, -1)
    return X


def zeropower_via_gram_newtonschulz5_batched(G: torch.Tensor, steps: int) -> torch.Tensor:
    """Batched Gram Newton-Schulz zeropower with a single restart after stage 2."""
    assert len(G.shape) == 3, f"Expected 3D tensor (E, A, B), got {G.shape}"
    _validate_muon_gram_ns_steps(steps)

    X = G.float()
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(-2, -1)

    norms = X.flatten(1).norm(dim=1).unsqueeze(-1).unsqueeze(-1)
    compute_dtype = _get_muon_gram_ns_compute_dtype(X)
    X = (X / (norms + 1e-7)).to(compute_dtype)
    if steps == 0:
        return X.transpose(-2, -1) if transposed else X

    batch_size, rows, _ = X.shape
    R = torch.bmm(X, X.transpose(-2, -1))
    I = _batched_eye(batch_size, rows, device=X.device, dtype=X.dtype)
    Q = None

    for idx, (a, b, c) in enumerate(MUON_GRAM_NS_COEFFICIENTS[:steps]):
        if idx in MUON_GRAM_NS_RESET_ITERATIONS and idx != 0:
            X = torch.bmm(Q, X)
            R = torch.bmm(X, X.transpose(-2, -1))
            Q = None

        Z = torch.baddbmm(R, R, R, beta=b, alpha=c)
        if idx == 0 or idx in MUON_GRAM_NS_RESET_ITERATIONS:
            Q = Z + a * I
        else:
            Q = torch.baddbmm(Q, Q, Z, beta=a)

        if idx < steps - 1 and (idx + 1) not in MUON_GRAM_NS_RESET_ITERATIONS:
            RZ = torch.baddbmm(R, R, Z, beta=a)
            R = torch.baddbmm(RZ, Z, RZ, beta=a)

    X = torch.bmm(Q, X)
    if transposed:
        X = X.transpose(-2, -1)
    return X


def _get_tp_world_size(param) -> int:
    """Get the TP world size for a parameter."""
    try:
        from megatron.core import parallel_state

        if parallel_state.model_parallel_is_initialized():
            if getattr(param, "allreduce", True) is False:
                try:
                    return parallel_state.get_expert_tensor_parallel_world_size()
                except Exception:
                    return parallel_state.get_tensor_model_parallel_world_size()
            else:
                return parallel_state.get_tensor_model_parallel_world_size()
    except Exception:
        pass
    return 1


def _get_tp_group_and_rank(param):
    """Return the TP group, world size, and rank for a parameter."""
    try:
        from megatron.core import parallel_state

        if parallel_state.model_parallel_is_initialized():
            if getattr(param, "allreduce", True) is False:
                try:
                    return (
                        parallel_state.get_expert_tensor_parallel_group(),
                        int(parallel_state.get_expert_tensor_parallel_world_size()),
                        int(parallel_state.get_expert_tensor_parallel_rank()),
                    )
                except Exception:
                    return (
                        parallel_state.get_tensor_model_parallel_group(),
                        int(parallel_state.get_tensor_model_parallel_world_size()),
                        int(parallel_state.get_tensor_model_parallel_rank()),
                    )
            return (
                parallel_state.get_tensor_model_parallel_group(),
                int(parallel_state.get_tensor_model_parallel_world_size()),
                int(parallel_state.get_tensor_model_parallel_rank()),
            )
    except Exception:
        pass
    return None, 1, 0


def _get_muon_tp_info(
    metadata_param: torch.nn.Parameter, tp_mode: str
) -> tuple[bool, int, int, object, Optional[int]]:
    """Resolve TP metadata for Muon zeropower.

    Returns ``(enabled, tp_world_size, tp_rank, tp_group, partition_dim)``.
    When TP aggregation is not available, ``enabled`` is ``False`` and the
    remaining fields fall back to local defaults.
    """
    tp_mode = _normalize_muon_tp_mode(tp_mode)
    if tp_mode == "blockwise":
        return False, 1, 0, None, None
    if not getattr(metadata_param, "tensor_model_parallel", False):
        return False, 1, 0, None, None
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return False, 1, 0, None, None

    tp_group, tp_world_size, tp_rank = _get_tp_group_and_rank(metadata_param)
    partition_dim = int(getattr(metadata_param, "partition_dim", -1))
    if tp_group is None or tp_world_size <= 1 or not (0 <= partition_dim < 2):
        return False, 1, 0, None, None

    return True, tp_world_size, tp_rank, tp_group, partition_dim


def _all_gather_tensor_parallel_shards(
    tensor: torch.Tensor,
    tp_group,
    tp_world_size: int,
    partition_dim: int,
) -> torch.Tensor:
    """Concatenate equal-size TP shards into one full tensor."""
    if tp_world_size == 1:
        return tensor

    gathered = [torch.empty_like(tensor) for _ in range(tp_world_size)]
    torch.distributed.all_gather(gathered, tensor.contiguous(), group=tp_group)
    return torch.cat(gathered, dim=partition_dim)


def _get_tensor_parallel_local_shard(
    full_tensor: torch.Tensor,
    local_shape: tuple[int, ...],
    tp_rank: int,
    partition_dim: int,
) -> torch.Tensor:
    """Extract this rank's local TP shard from a full tensor."""
    shard_size = int(local_shape[partition_dim])
    shard_start = tp_rank * shard_size
    return full_tensor.narrow(partition_dim, shard_start, shard_size).contiguous()


def _get_grouped_expert_metadata(
    metadata_param: torch.nn.Parameter,
) -> Optional[tuple[int, tuple[int, int]]]:
    num_local_experts = int(getattr(metadata_param, 'num_local_experts', 0))
    if num_local_experts <= 1:
        return None

    expert_inner_shape_attr = getattr(metadata_param, 'expert_inner_shape', None)
    if expert_inner_shape_attr is None:
        raise ValueError("Missing expert_inner_shape for grouped-expert Muon parameter.")

    expert_inner_shape = tuple(int(dim) for dim in expert_inner_shape_attr)
    if len(expert_inner_shape) != 2:
        raise ValueError(
            "Grouped-expert Muon expects 2D expert_inner_shape, "
            f"got {expert_inner_shape}."
        )

    return num_local_experts, expert_inner_shape


def _all_gather_grouped_expert_tensor_parallel_shards(
    tensor: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    tp_group,
    tp_world_size: int,
    partition_dim: int,
) -> torch.Tensor:
    metadata = _get_grouped_expert_metadata(metadata_param)
    if metadata is None:
        raise ValueError("Expected grouped-expert metadata before TP expert gather.")

    num_local_experts, expert_inner_shape = metadata
    tensor_3d = tensor.reshape(num_local_experts, *expert_inner_shape)
    expert_partition_dim = partition_dim + 1
    return _all_gather_tensor_parallel_shards(
        tensor_3d,
        tp_group,
        tp_world_size,
        expert_partition_dim,
    )


def _get_grouped_expert_tensor_parallel_local_shard(
    full_tensor_3d: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    local_shape: tuple[int, ...],
    tp_rank: int,
    partition_dim: int,
) -> torch.Tensor:
    metadata = _get_grouped_expert_metadata(metadata_param)
    if metadata is None:
        raise ValueError("Expected grouped-expert metadata before TP expert shard.")

    _, expert_inner_shape = metadata
    expert_partition_dim = partition_dim + 1
    shard_size = int(expert_inner_shape[partition_dim])
    shard_start = tp_rank * shard_size
    return (
        full_tensor_3d.narrow(expert_partition_dim, shard_start, shard_size)
        .contiguous()
        .reshape(local_shape)
    )


def _resolve_muon_shape(
    param_or_shape,
    use_global_tp_shape: bool = False,
    reference_param: Optional[torch.nn.Parameter] = None,
) -> tuple[int, int]:
    """Resolve the matrix shape used for Muon shape-based LR scaling."""
    if hasattr(param_or_shape, "shape"):
        # For grouped expert params, use per-expert shape instead of the
        # full stacked shape to avoid inflating LR by sqrt(num_local_experts).
        num_local_experts = getattr(param_or_shape, 'num_local_experts', 0)
        if num_local_experts > 1:
            shape = list(getattr(param_or_shape, 'expert_inner_shape'))
        else:
            shape = list(param_or_shape.shape)

        tp_reference = param_or_shape
    else:
        shape = list(param_or_shape)
        tp_reference = reference_param

    if use_global_tp_shape and tp_reference is not None and getattr(
        tp_reference, "tensor_model_parallel", False
    ):
        partition_dim = int(getattr(tp_reference, "partition_dim", -1))
        if 0 <= partition_dim < len(shape):
            tp_world_size = max(int(_get_tp_world_size(tp_reference)), 1)
            shape[partition_dim] *= tp_world_size

    shape = tuple(int(dim) for dim in shape)
    if len(shape) < 2:
        raise ValueError(f"Muon expects 2D shape, got {shape}")
    return int(shape[0]), int(shape[1])


def adjust_lr_for_muon(
    lr: float,
    param_or_shape,
    use_global_tp_shape: bool = False,
    reference_param: Optional[torch.nn.Parameter] = None,
) -> float:
    """Scale LR by matrix size as in the Muon paper.

    By default, use the local shape. Optionally (`use_global_tp_shape=True`),
    if tensor-parallel metadata is present on a tensor, reconstruct the global
    matrix shape from partition metadata before computing the scaling factor.

    For GroupedMLP expert weights (detected via ``num_local_experts`` attribute),
    the per-expert 2D shape is used instead of the full stacked shape.
    """
    A, B = _resolve_muon_shape(
        param_or_shape,
        use_global_tp_shape=use_global_tp_shape,
        reference_param=reference_param,
    )
    adjusted_ratio = 0.2 * math.sqrt(max(A, B))
    return lr * adjusted_ratio


def muon_lr_scaling_uses_global_tp_shape(tp_mode: str) -> bool:
    """LR scaling must follow the matrix shape that actually enters zeropower.

    Blockwise Muon operates on the TP-local shard, while duplicated Muon first
    all-gathers the logical full matrix and therefore must scale by the global
    TP shape.
    """
    return _normalize_muon_tp_mode(tp_mode) == "duplicated"


def get_or_create_fp32_momentum_buffer(
    state: MutableMapping[str, torch.Tensor], reference: torch.Tensor
) -> torch.Tensor:
    """Return a contiguous FP32 momentum buffer matching ``reference``."""
    momentum_buffer = state.get("momentum_buffer")
    if momentum_buffer is None:
        momentum_buffer = torch.zeros_like(
            reference,
            dtype=torch.float32,
            memory_format=torch.contiguous_format,
        )
    else:
        if momentum_buffer.shape != reference.shape:
            raise ValueError(
                "Muon momentum buffer shape mismatch: "
                f"expected {tuple(reference.shape)}, got {tuple(momentum_buffer.shape)}."
            )
        if momentum_buffer.dtype != torch.float32 or momentum_buffer.device != reference.device:
            momentum_buffer = momentum_buffer.to(
                device=reference.device,
                dtype=torch.float32,
            )
        if not momentum_buffer.is_contiguous():
            momentum_buffer = momentum_buffer.contiguous()

    state["momentum_buffer"] = momentum_buffer
    return momentum_buffer


def _apply_muon_zeropower(
    grad_for_update: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    *,
    ns_steps: int,
    zeropower_mode: str,
    ns_compute_dtype: str,
    param_state: Optional[MutableMapping] = None,
    dump_ns_input_dir: str = "",
    dump_step: Optional[int] = None,
    dump_tag: str = "muon",
) -> torch.Tensor:
    expert_metadata = _get_grouped_expert_metadata(metadata_param)
    if expert_metadata is not None:
        num_local_experts, expert_inner_shape = expert_metadata
        grad_for_update_3d = grad_for_update.reshape(num_local_experts, *expert_inner_shape)
        _dump_muon_ns_input(
            grad_for_update_3d,
            param_state,
            dump_dir=dump_ns_input_dir,
            dump_step=dump_step,
            dump_tag=f"{dump_tag}_experts",
        )
        rows, cols = (int(expert_inner_shape[0]), int(expert_inner_shape[1]))
        with torch.autograd.profiler.record_function(
            f"muon_ns:{dump_tag}:shape={rows}x{cols}:batch={num_local_experts}:"
            f"mode={zeropower_mode}:steps={ns_steps}"
        ):
            if zeropower_mode == "gram_ns":
                return zeropower_via_gram_newtonschulz5_batched(
                    grad_for_update_3d, steps=ns_steps
                ).reshape_as(grad_for_update)
            return zeropower_via_newtonschulz5_batched(
                grad_for_update_3d, steps=ns_steps, compute_dtype=ns_compute_dtype
            ).reshape_as(grad_for_update)

    _dump_muon_ns_input(
        grad_for_update,
        param_state,
        dump_dir=dump_ns_input_dir,
        dump_step=dump_step,
        dump_tag=dump_tag,
    )
    rows, cols = (int(grad_for_update.shape[0]), int(grad_for_update.shape[1]))
    with torch.autograd.profiler.record_function(
        f"muon_ns:{dump_tag}:shape={rows}x{cols}:mode={zeropower_mode}:steps={ns_steps}"
    ):
        if zeropower_mode == "gram_ns":
            return zeropower_via_gram_newtonschulz5(grad_for_update, steps=ns_steps)
        return zeropower_via_newtonschulz5(
            grad_for_update, steps=ns_steps, compute_dtype=ns_compute_dtype
        )


def _apply_muon_zeropower_with_tp(
    grad_for_update: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    *,
    ns_steps: int,
    zeropower_mode: str,
    ns_compute_dtype: str,
    tp_mode: str,
    param_state: Optional[MutableMapping] = None,
    dump_ns_input_dir: str = "",
    dump_step: Optional[int] = None,
    dump_tag: str = "muon",
) -> torch.Tensor:
    """Apply Muon zeropower on either the local shard or the reconstructed TP tensor."""
    tp_mode = _normalize_muon_tp_mode(tp_mode)
    tp_enabled, tp_world_size, tp_rank, tp_group, partition_dim = _get_muon_tp_info(
        metadata_param, tp_mode
    )
    if not tp_enabled:
        return _apply_muon_zeropower(
            grad_for_update,
            metadata_param,
            ns_steps=ns_steps,
            zeropower_mode=zeropower_mode,
            ns_compute_dtype=ns_compute_dtype,
            param_state=param_state,
            dump_ns_input_dir=dump_ns_input_dir,
            dump_step=dump_step,
            dump_tag=dump_tag,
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
        _dump_muon_ns_input(
            full_grad_3d,
            param_state,
            dump_dir=dump_ns_input_dir,
            dump_step=dump_step,
            dump_tag=f"{dump_tag}_tp_full_experts",
        )
        rows, cols = (int(full_grad_3d.shape[1]), int(full_grad_3d.shape[2]))
        with torch.autograd.profiler.record_function(
            f"muon_ns:{dump_tag}_tp_full_experts:shape={rows}x{cols}:"
            f"batch={int(full_grad_3d.shape[0])}:mode={zeropower_mode}:steps={ns_steps}"
        ):
            if zeropower_mode == "gram_ns":
                full_update_3d = zeropower_via_gram_newtonschulz5_batched(
                    full_grad_3d, steps=ns_steps
                )
            else:
                full_update_3d = zeropower_via_newtonschulz5_batched(
                    full_grad_3d, steps=ns_steps, compute_dtype=ns_compute_dtype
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
    full_update = _apply_muon_zeropower(
        full_grad,
        metadata_param,
        ns_steps=ns_steps,
        zeropower_mode=zeropower_mode,
        ns_compute_dtype=ns_compute_dtype,
        param_state=param_state,
        dump_ns_input_dir=dump_ns_input_dir,
        dump_step=dump_step,
        dump_tag=f"{dump_tag}_tp_full",
    )
    return _get_tensor_parallel_local_shard(
        full_update,
        tuple(int(dim) for dim in grad_for_update.shape),
        tp_rank,
        partition_dim,
    )


def compute_muon_update(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    *,
    momentum: float,
    nesterov: bool,
    ns_steps: int,
    zeropower_mode: str = "ns",
    ns_compute_dtype: str = "bf16",
    ns_fused_qkv: bool = True,
    tp_mode: str = "blockwise",
    param_state: Optional[MutableMapping] = None,
    dump_ns_input_dir: str = "",
    dump_ns_input_steps=None,
) -> torch.Tensor:
    """Compute the Muon update from a gradient and FP32 momentum buffer.

    ``ns_fused_qkv=True`` preserves MindSpeed's historical fused-QKV zeropower path.
    ``ns_fused_qkv=False`` mirrors Megatron official behavior by splitting fused
    QKV into Q/K/V blocks before applying the zeropower path.
    """
    if grad.ndim != 2:
        raise ValueError(f"Muon only supports 2D grads. Got shape {tuple(grad.shape)}.")
    zeropower_mode = _normalize_muon_zeropower_mode(zeropower_mode)
    ns_compute_dtype = _normalize_muon_ns_compute_dtype(ns_compute_dtype)
    tp_mode = _normalize_muon_tp_mode(tp_mode)

    grad_fp32 = grad if grad.dtype == torch.float32 else grad.float()
    momentum_buffer.mul_(momentum).add_(grad_fp32)
    if nesterov:
        grad_for_update = grad_fp32.add(momentum_buffer, alpha=momentum)
    else:
        grad_for_update = momentum_buffer

    dump_step = _advance_muon_ns_input_dump_step(
        param_state,
        dump_ns_input_dir,
        dump_ns_input_steps,
    )

    if getattr(metadata_param, "is_qkv", False) and not ns_fused_qkv:
        # Official-style path: orthogonalize fused QKV as independent Q/K/V blocks.
        qkv_parts, num_query_groups = _split_fused_qkv_tensor(grad_for_update, metadata_param)
        qkv_tags = ("q", "k", "v")
        qkv_updates = []
        for idx, part in enumerate(qkv_parts):
            qkv_updates.append(
                _apply_muon_zeropower_with_tp(
                    part,
                    metadata_param,
                    ns_steps=ns_steps,
                    zeropower_mode=zeropower_mode,
                    ns_compute_dtype=ns_compute_dtype,
                    tp_mode=tp_mode,
                    param_state=param_state,
                    dump_ns_input_dir=dump_ns_input_dir,
                    dump_step=dump_step,
                    dump_tag=f"muon_{qkv_tags[idx]}",
                )
            )
        return _merge_split_qkv_tensor(qkv_updates, tuple(grad_for_update.shape), num_query_groups)

    return _apply_muon_zeropower_with_tp(
        grad_for_update,
        metadata_param,
        ns_steps=ns_steps,
        zeropower_mode=zeropower_mode,
        ns_compute_dtype=ns_compute_dtype,
        tp_mode=tp_mode,
        param_state=param_state,
        dump_ns_input_dir=dump_ns_input_dir,
        dump_step=dump_step,
        dump_tag="muon",
    )


def compute_muon_update_and_lr(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    *,
    momentum: float,
    nesterov: bool,
    ns_steps: int,
    zeropower_mode: str = "ns",
    ns_compute_dtype: str = "bf16",
    ns_fused_qkv: bool = True,
    tp_mode: str = "blockwise",
    lr: float,
    use_global_tp_shape: bool = False,
    param_state: Optional[MutableMapping] = None,
    dump_ns_input_dir: str = "",
    dump_ns_input_steps=None,
) -> tuple[torch.Tensor, float]:
    """Compute the Muon update and the effective LR scaling applied to it."""
    del use_global_tp_shape
    effective_use_global_tp_shape = muon_lr_scaling_uses_global_tp_shape(tp_mode)
    update = compute_muon_update(
        grad,
        momentum_buffer,
        metadata_param,
        momentum=momentum,
        nesterov=nesterov,
        ns_steps=ns_steps,
        zeropower_mode=zeropower_mode,
        ns_compute_dtype=ns_compute_dtype,
        ns_fused_qkv=ns_fused_qkv,
        tp_mode=tp_mode,
        param_state=param_state,
        dump_ns_input_dir=dump_ns_input_dir,
        dump_ns_input_steps=dump_ns_input_steps,
    )

    if getattr(metadata_param, "is_qkv", False) and not ns_fused_qkv:
        # When QKV is split for zeropower, shape-based LR scaling must also be
        # applied per split matrix instead of using the fused matrix shape.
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
        return _merge_split_qkv_tensor(
            qkv_updates, tuple(update.shape), num_query_groups
        ), 1.0

    return update, adjust_lr_for_muon(
        lr, metadata_param, use_global_tp_shape=effective_use_global_tp_shape
    )


def apply_muon_update(
    param: torch.nn.Parameter,
    update: torch.Tensor,
    *,
    lr: float,
    weight_decay: float,
    adjusted_lr: float,
) -> None:
    """Apply Muon weight decay and update to ``param``."""
    if weight_decay != 0.0:
        param.mul_(1 - lr * weight_decay)
    param.add_(update, alpha=-adjusted_lr)


class Muon(torch.optim.Optimizer):
    """
    Muon - MomentUm Orthogonalized by Newton-Schulz.

    This optimizer is intended for 2D parameters only and supports either the
    original Newton-Schulz zeropower path (`ns`) or Gram-Newton-Schulz (`gram_ns`).
    """

    state_keys = ["momentum_buffer"]

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        use_global_tp_shape: bool = False,
        zeropower_mode: str = "ns",
        ns_compute_dtype: str = "bf16",
        ns_fused_qkv: bool = True,
        tp_mode: str = "blockwise",
        dump_ns_input_dir: str = "",
        dump_ns_input_steps=None,
    ):
        zeropower_mode = _normalize_muon_zeropower_mode(zeropower_mode)
        ns_compute_dtype = _normalize_muon_ns_compute_dtype(ns_compute_dtype)
        tp_mode = _normalize_muon_tp_mode(tp_mode)
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            use_global_tp_shape=use_global_tp_shape,
            zeropower_mode=zeropower_mode,
            ns_compute_dtype=ns_compute_dtype,
            ns_fused_qkv=ns_fused_qkv,
            tp_mode=tp_mode,
            dump_ns_input_dir=dump_ns_input_dir,
            dump_ns_input_steps=dump_ns_input_steps,
        )
        super().__init__(params, defaults)

        # Validate params are 2D.
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(
                        f"Muon only supports 2D params. Got shape {tuple(p.shape)}."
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
            use_global_tp_shape = group.get("use_global_tp_shape", False)
            zeropower_mode = group.get("zeropower_mode", "ns")
            ns_compute_dtype = group.get("ns_compute_dtype", "bf16")
            ns_fused_qkv = group.get("ns_fused_qkv", True)
            tp_mode = group.get("tp_mode", "blockwise")
            dump_ns_input_dir = group.get("dump_ns_input_dir", "")
            dump_ns_input_steps = group.get("dump_ns_input_steps", None)

            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue

                state = self.state[p]
                buf = get_or_create_fp32_momentum_buffer(state, p)
                u, adjusted_lr = compute_muon_update_and_lr(
                    g,
                    buf,
                    p,
                    momentum=momentum,
                    nesterov=nesterov,
                    ns_steps=ns_steps,
                    zeropower_mode=zeropower_mode,
                    ns_compute_dtype=ns_compute_dtype,
                    ns_fused_qkv=ns_fused_qkv,
                    tp_mode=tp_mode,
                    param_state=state,
                    dump_ns_input_dir=dump_ns_input_dir,
                    dump_ns_input_steps=dump_ns_input_steps,
                    lr=lr,
                    use_global_tp_shape=use_global_tp_shape,
                )
                apply_muon_update(
                    p,
                    u,
                    lr=lr,
                    weight_decay=weight_decay,
                    adjusted_lr=adjusted_lr,
                )

        return loss
