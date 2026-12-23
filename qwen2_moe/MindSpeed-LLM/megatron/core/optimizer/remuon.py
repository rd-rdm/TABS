"""Standalone ReMuon optimizers.

The standalone helper optimizers are kept here together with the
MindSpeed/Megatron integration path.

Included optimizers:
    - ReMuon: alpha row/column reshape before Muon Newton-Schulz update.
    - SquareReMuon: structure-preserving reshape toward a square matrix.
    - SquareReMuonV2: flatten first, then reshape to the closest square factor.
    - MegatronReMuon: MindSpeed/Megatron-compatible ReMuon optimizer class.

The per-step reshuffle ablation is intentionally omitted.
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, List, Optional, Sequence, Tuple

import torch

from .muon import (
    _all_gather_grouped_expert_tensor_parallel_shards,
    _all_gather_tensor_parallel_shards,
    _advance_muon_ns_input_dump_step,
    _dump_muon_ns_input,
    _get_grouped_expert_metadata,
    _get_grouped_expert_tensor_parallel_local_shard,
    _get_tensor_parallel_local_shard,
    _get_muon_tp_info,
    _merge_split_qkv_tensor,
    _normalize_muon_ns_compute_dtype,
    _normalize_muon_tp_mode,
    _resolve_muon_shape,
    _split_fused_qkv_tensor,
    adjust_lr_for_muon,
    apply_muon_update,
    get_or_create_fp32_momentum_buffer,
    muon_lr_scaling_uses_global_tp_shape,
    zeropower_via_gram_newtonschulz5 as _muon_zeropower_via_gram_newtonschulz5,
    zeropower_via_newtonschulz5 as _muon_zeropower_via_newtonschulz5,
)


RESHAPE_MODE_ALIASES = {
    "row": "row",
    "rows": "row",
    "row_group": "row",
    "col": "col",
    "cols": "col",
    "column": "col",
    "columns": "col",
    "col_group": "col",
}

ZEROPOWER_MODE_ALIASES = {
    "native": "native",
    "newton_schulz": "native",
    "newton-schulz": "native",
    "ns": "native",
    "zeropower_via_newtonschulz5": "native",
}

REMUON_ZEROPOWER_MODE_ALIASES = {
    "native": "ns",
    "newton_schulz": "ns",
    "newton-schulz": "ns",
    "ns": "ns",
    "zeropower_via_newtonschulz5": "ns",
    "gram_ns": "gram_ns",
    "gramns": "gram_ns",
    "gram_newton_schulz": "gram_ns",
    "gram-newton-schulz": "gram_ns",
}

REMUON_VARIANT_ALIASES = {
    "reshape": "reshape",
    "alpha": "reshape",
    "alpha_reshape": "reshape",
    "remuon": "reshape",
    "square": "square",
    "square_remuon": "square",
    "squareremuon": "square",
    "square_reshape": "square",
    "square_v2": "square_v2",
    "squarev2": "square_v2",
    "square_remuon_v2": "square_v2",
    "squareremuonv2": "square_v2",
    "flat_square": "square_v2",
    "flat_square_remuon": "square_v2",
}

REMUON_V2_SHAPE_ALIASES = {
    "square": "square",
    "flat_square": "square",
    "nearest_square": "square",
    "muse": "square",
    "skinny": "skinny",
    "skinny_muse": "skinny",
    "muse_skinny": "skinny",
    "vector": "vector",
    "vector_muse": "vector",
    "normalized_sgdm": "vector",
    "norm_sgdm": "vector",
    "1xn": "vector",
    "random": "random",
    "random_muse": "random",
    "randomized_muse": "random",
    "muon": "muon",
    "canonical_muon": "muon",
    "boosted_muon": "muon",
}

REMUON_V2_SCALE_MODE_ALIASES = {
    "original": "original",
    "original_shape": "original",
    "os": "original",
    "reshaped": "reshaped",
    "reshape": "reshaped",
    "reshape_shape": "reshaped",
    "rs": "reshaped",
    "muse_os_rms": "muse_os_rms",
    "rms_match": "muse_os_rms",
    "rms_matched": "muse_os_rms",
    "rms_match_muse_os": "muse_os_rms",
    "rms_matched_muse_os": "muse_os_rms",
    "boosted": "muse_os_rms",
    "muon_boosted": "muse_os_rms",
}
_RANDOM_MUSE_SEED_OFFSET = 0


def split_muon_params(
    named_parameters: Iterable[Tuple[str, torch.nn.Parameter]],
    exclude_name_tokens: Sequence[str] = ("wte", "wpe", "embed", "lm_head"),
) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter]]:
    """Split model parameters into Muon and AdamW groups.

    ReMuon is intended for 2D hidden-layer matrices. Embeddings, output heads,
    biases, and normalization parameters are usually better handled by AdamW.

    Example:
        muon_params, adamw_params = split_muon_params(model.named_parameters())
        optimizer = SquareReMuon(muon_params=muon_params, adamw_params=adamw_params)
    """

    muon_params = []
    adamw_params = []
    for name, param in named_parameters:
        use_muon = (
            param.requires_grad
            and param.ndim == 2
            and not any(token in name for token in exclude_name_tokens)
        )
        if use_muon:
            muon_params.append(param)
        else:
            adamw_params.append(param)
    return muon_params, adamw_params


def _validate_alpha(alpha: int) -> int:
    if isinstance(alpha, bool) or not isinstance(alpha, int):
        raise TypeError(f"Expected integer alpha, got {alpha!r}.")
    if alpha < 1:
        raise ValueError(f"Expected alpha >= 1, got {alpha}.")
    return alpha


def canonicalize_reshape_mode(reshape_mode: str) -> str:
    mode = RESHAPE_MODE_ALIASES.get(str(reshape_mode).strip().lower().replace("-", "_"))
    if mode is None:
        raise ValueError(
            f"Unsupported reshape_mode={reshape_mode!r}. Expected one of: row, col."
        )
    return mode


def canonicalize_zeropower_mode(zeropower_mode: str) -> str:
    mode = ZEROPOWER_MODE_ALIASES.get(str(zeropower_mode).lower())
    if mode is None:
        raise ValueError(
            f"Unsupported zeropower_mode={zeropower_mode!r}. "
            "This standalone file currently supports native Newton-Schulz only."
        )
    return mode


def canonicalize_remuon_zeropower_mode(zeropower_mode: str) -> str:
    mode = REMUON_ZEROPOWER_MODE_ALIASES.get(
        str(zeropower_mode).strip().lower().replace("-", "_")
    )
    if mode is None:
        raise ValueError(
            f"Unsupported ReMuon zeropower_mode={zeropower_mode!r}. "
            "Expected one of: ns, gram_ns."
        )
    return mode


def canonicalize_remuon_variant(variant: str) -> str:
    mode = REMUON_VARIANT_ALIASES.get(
        str(variant).strip().lower().replace("-", "_")
    )
    if mode is None:
        raise ValueError(
            f"Unsupported ReMuon variant={variant!r}. "
            "Expected one of: reshape, square, square_v2."
        )
    return mode


def canonicalize_remuon_v2_shape(v2_shape: str) -> str:
    mode = REMUON_V2_SHAPE_ALIASES.get(
        str(v2_shape).strip().lower().replace("-", "_")
    )
    if mode is None:
        raise ValueError(
            f"Unsupported SquareReMuonV2 shape={v2_shape!r}. "
            "Expected one of: square, skinny, vector, random, muon."
        )
    return mode


def canonicalize_remuon_v2_scale_mode(scale_mode: str) -> str:
    mode = REMUON_V2_SCALE_MODE_ALIASES.get(
        str(scale_mode).strip().lower().replace("-", "_")
    )
    if mode is None:
        raise ValueError(
            f"Unsupported SquareReMuonV2 scale mode={scale_mode!r}. "
            "Expected one of: original, reshaped, muse_os_rms."
        )
    return mode


def zeropower_via_newtonschulz5(
    g: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Approximate the polar factor of a 2D matrix with quintic Newton-Schulz.

    The implementation follows the Muon optimizer convention: if the input is
    tall, it is transposed so the Gram matrix is formed on the short side.
    """

    if g.ndim != 2:
        raise ValueError(f"Expected a 2D tensor, got ndim={g.ndim}.")
    if steps < 0:
        raise ValueError(f"Expected non-negative steps, got {steps}.")

    a, b, c = 3.4445, -4.7750, 2.0315
    transposed = g.size(0) > g.size(1)
    x = g.T if transposed else g
    compute_dtype = torch.bfloat16 if x.is_cuda else torch.float32
    x = x.to(dtype=compute_dtype)

    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.T
        update = b * gram + c * (gram @ gram)
        x = a * x + update @ x

    if transposed:
        x = x.T
    return x.to(dtype=g.dtype)


def apply_zeropower(
    g: torch.Tensor,
    steps: int,
    zeropower_mode: str = "native",
) -> torch.Tensor:
    canonicalize_zeropower_mode(zeropower_mode)
    return zeropower_via_newtonschulz5(g, steps=steps)


def row_group_reshape(x: torch.Tensor, alpha: int) -> torch.Tensor:
    """Row grouping: (n, m) -> (n / alpha, alpha * m)."""

    alpha = _validate_alpha(alpha)
    if x.ndim != 2:
        raise ValueError(f"row_group_reshape expects a 2D tensor, got ndim={x.ndim}.")
    n, m = x.shape
    if n % alpha != 0:
        raise ValueError(f"row alpha={alpha} must divide number of rows n={n}.")
    return x.reshape(n // alpha, alpha * m)


def row_group_unreshape(
    x: torch.Tensor,
    original_shape: Sequence[int],
    alpha: int,
) -> torch.Tensor:
    alpha = _validate_alpha(alpha)
    n, m = original_shape
    expected_shape = (n // alpha, alpha * m)
    if n % alpha != 0 or tuple(x.shape) != expected_shape:
        raise ValueError(f"Expected reshaped tensor shape {expected_shape}, got {tuple(x.shape)}.")
    return x.reshape(n // alpha, alpha, m).reshape(n, m)


def col_group_reshape(x: torch.Tensor, alpha: int) -> torch.Tensor:
    """Column grouping: (n, m) -> (alpha * n, m / alpha)."""

    alpha = _validate_alpha(alpha)
    if x.ndim != 2:
        raise ValueError(f"col_group_reshape expects a 2D tensor, got ndim={x.ndim}.")
    n, m = x.shape
    if m % alpha != 0:
        raise ValueError(f"col alpha={alpha} must divide number of columns m={m}.")
    return x.reshape(n, m // alpha, alpha).permute(2, 0, 1).reshape(alpha * n, m // alpha)


def col_group_unreshape(
    x: torch.Tensor,
    original_shape: Sequence[int],
    alpha: int,
) -> torch.Tensor:
    alpha = _validate_alpha(alpha)
    n, m = original_shape
    expected_shape = (alpha * n, m // alpha)
    if m % alpha != 0 or tuple(x.shape) != expected_shape:
        raise ValueError(f"Expected reshaped tensor shape {expected_shape}, got {tuple(x.shape)}.")
    return x.reshape(alpha, n, m // alpha).permute(1, 2, 0).reshape(n, m)


def reshape_update_input(
    g: torch.Tensor,
    alpha: int,
    reshape_mode: str,
) -> torch.Tensor:
    reshape_mode = canonicalize_reshape_mode(reshape_mode)
    if reshape_mode == "col":
        return col_group_reshape(g, alpha)
    return row_group_reshape(g, alpha)


def unreshape_update_output(
    g_hat: torch.Tensor,
    original_shape: Sequence[int],
    alpha: int,
    reshape_mode: str,
) -> torch.Tensor:
    reshape_mode = canonicalize_reshape_mode(reshape_mode)
    if reshape_mode == "col":
        return col_group_unreshape(g_hat, original_shape, alpha)
    return row_group_unreshape(g_hat, original_shape, alpha)


def validate_reshape_shape(
    param_shape: Sequence[int],
    alpha: int,
    reshape_mode: str,
) -> None:
    if len(param_shape) != 2:
        raise ValueError(f"ReMuon expects 2D parameters, got shape {tuple(param_shape)}.")
    alpha = _validate_alpha(alpha)
    reshape_mode = canonicalize_reshape_mode(reshape_mode)
    n, m = param_shape
    if reshape_mode == "row" and n % alpha != 0:
        raise ValueError(f"row alpha={alpha} must divide rows n={n}.")
    if reshape_mode == "col" and m % alpha != 0:
        raise ValueError(f"col alpha={alpha} must divide columns m={m}.")


def reshape_muon_update(
    g: torch.Tensor,
    alpha: int,
    ns_steps: int,
    zeropower_mode: str = "native",
    reshape_mode: str = "row",
) -> torch.Tensor:
    g_hat = reshape_update_input(g, alpha, reshape_mode)
    u_hat = apply_zeropower(g_hat, steps=ns_steps, zeropower_mode=zeropower_mode)
    return unreshape_update_output(u_hat, g.shape, alpha, reshape_mode)


def _divisors(value: int) -> List[int]:
    divisors = []
    for candidate in range(1, math.isqrt(value) + 1):
        if value % candidate == 0:
            divisors.append(candidate)
            other = value // candidate
            if other != candidate:
                divisors.append(other)
    return divisors


def _aspect_ratio(rows: int, cols: int) -> float:
    return max(rows, cols) / min(rows, cols)


def choose_square_reshape_plan(
    param_shape: Sequence[int],
    square_threshold: float = 1.25,
) -> Tuple[str, int, Tuple[int, int]]:
    """Choose a structure-preserving reshape plan.

    Returns `(reshape_mode, alpha, reshaped_shape)`, where reshape_mode is one of
    `none`, `row`, or `col`.
    """

    if len(param_shape) != 2:
        raise ValueError(f"SquareReMuon expects 2D parameters, got shape {tuple(param_shape)}.")
    if square_threshold < 1.0:
        raise ValueError(f"Expected square_threshold >= 1.0, got {square_threshold}.")

    n, m = param_shape
    original_aspect = _aspect_ratio(n, m)
    if original_aspect <= square_threshold:
        return "none", 1, (n, m)

    if n > m:
        best_alpha = 1
        best_shape = (n, m)
        best_aspect = original_aspect
        for alpha in _divisors(n):
            rows, cols = n // alpha, alpha * m
            aspect = _aspect_ratio(rows, cols)
            if aspect < best_aspect:
                best_alpha = alpha
                best_shape = (rows, cols)
                best_aspect = aspect
        if best_alpha == 1:
            return "none", 1, (n, m)
        return "row", best_alpha, best_shape

    best_alpha = 1
    best_shape = (n, m)
    best_aspect = original_aspect
    for alpha in _divisors(m):
        rows, cols = alpha * n, m // alpha
        aspect = _aspect_ratio(rows, cols)
        if aspect < best_aspect:
            best_alpha = alpha
            best_shape = (rows, cols)
            best_aspect = aspect
    if best_alpha == 1:
        return "none", 1, (n, m)
    return "col", best_alpha, best_shape


def square_reshape_muon_update(
    g: torch.Tensor,
    plan: Tuple[str, int, Tuple[int, int]],
    ns_steps: int,
    zeropower_mode: str = "native",
) -> torch.Tensor:
    reshape_mode, alpha, _reshaped_shape = plan
    if reshape_mode == "none":
        return apply_zeropower(g, steps=ns_steps, zeropower_mode=zeropower_mode)
    return reshape_muon_update(
        g,
        alpha=alpha,
        ns_steps=ns_steps,
        zeropower_mode=zeropower_mode,
        reshape_mode=reshape_mode,
    )


def choose_flat_square_shape(param_shape: Sequence[int]) -> Tuple[int, int]:
    """Choose the factor pair of numel closest to a square."""

    if len(param_shape) != 2:
        raise ValueError(f"SquareReMuonV2 expects 2D parameters, got shape {tuple(param_shape)}.")
    numel = int(param_shape[0]) * int(param_shape[1])
    root = math.isqrt(numel)
    for rows in range(root, 0, -1):
        if numel % rows == 0:
            return rows, numel // rows
    return 1, numel


def choose_flat_vector_shape(param_shape: Sequence[int]) -> Tuple[int, int]:
    """Choose the 1 x N endpoint used by Vector-Muse / normalized SGDM."""

    if len(param_shape) != 2:
        raise ValueError(f"Vector-Muse expects 2D parameters, got shape {tuple(param_shape)}.")
    return 1, int(param_shape[0]) * int(param_shape[1])


def _validate_remuon_v2_skinny_size(skinny_size: Optional[int]) -> Optional[int]:
    if skinny_size is None:
        return None
    if isinstance(skinny_size, bool):
        raise TypeError(f"remuon_v2_skinny_size must be an integer >= 1, got {skinny_size!r}.")
    skinny_size = int(skinny_size)
    if skinny_size < 1:
        raise ValueError(f"remuon_v2_skinny_size must be >= 1, got {skinny_size}.")
    return skinny_size


def _choose_short_factor_near(numel: int, target: int) -> int:
    target = max(int(target), 1)
    candidates = sorted(factor for factor in _divisors(numel) if factor <= numel // factor)
    if not candidates:
        return 1
    return min(candidates, key=lambda factor: (abs(factor - target), factor))


def choose_flat_skinny_shape(
    param_shape: Sequence[int],
    skinny_size: Optional[int] = None,
) -> Tuple[int, int]:
    """Choose a flattened skinny shape.

    With an explicit ``skinny_size``, use the closest divisor as the short side.
    Without it, use the existing Muse-skinny rule: tall matrices become taller
    and wide matrices become wider when an exact factor-2 reshape is available.
    """

    if len(param_shape) != 2:
        raise ValueError(f"Skinny-Muse expects 2D parameters, got shape {tuple(param_shape)}.")

    rows, cols = int(param_shape[0]), int(param_shape[1])
    numel = rows * cols
    skinny_size = _validate_remuon_v2_skinny_size(skinny_size)
    if skinny_size is not None:
        short_side = _choose_short_factor_near(numel, skinny_size)
        long_side = numel // short_side
        if rows > cols:
            return long_side, short_side
        return short_side, long_side

    if rows == cols:
        return rows, cols
    if rows > cols and cols % 2 == 0:
        return rows * 2, cols // 2
    if rows < cols and rows % 2 == 0:
        return rows // 2, cols * 2

    target_ratio = (rows / cols) * (4 if rows > cols else 0.25)
    best = (rows, cols)
    best_err = float("inf")
    for factor in range(1, math.isqrt(numel) + 1):
        if numel % factor != 0:
            continue
        candidates = ((factor, numel // factor), (numel // factor, factor))
        for cand_rows, cand_cols in candidates:
            if (rows > cols and cand_rows < cand_cols) or (rows < cols and cand_rows > cand_cols):
                continue
            err = abs(math.log((cand_rows / cand_cols) / target_ratio))
            if err < best_err:
                best = (cand_rows, cand_cols)
                best_err = err
    return best


def choose_remuon_v2_reshape_shape(
    param_shape: Sequence[int],
    v2_shape: str = "square",
    skinny_size: Optional[int] = None,
) -> Tuple[int, int]:
    """Choose the 2D shape that SquareReMuonV2 uses before zeropower."""

    v2_shape = canonicalize_remuon_v2_shape(v2_shape)
    if v2_shape == "square":
        return choose_flat_square_shape(param_shape)
    if v2_shape == "skinny":
        return choose_flat_skinny_shape(param_shape, skinny_size=skinny_size)
    if v2_shape == "vector":
        return choose_flat_vector_shape(param_shape)
    if v2_shape == "random":
        if len(param_shape) != 2:
            raise ValueError(f"Random-Muse expects 2D parameters, got shape {tuple(param_shape)}.")
        return int(param_shape[0]), int(param_shape[1])
    if len(param_shape) != 2:
        raise ValueError(f"SquareReMuonV2 expects 2D parameters, got shape {tuple(param_shape)}.")
    return int(param_shape[0]), int(param_shape[1])


def normalized_sgdm_update(g: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Normalize the momentum matrix by its Frobenius norm."""

    return g / (g.norm() + eps)


def _random_muse_state_key(matrix_shape: Sequence[int]) -> str:
    return f"remuon_v2_random_perm_{int(matrix_shape[0])}x{int(matrix_shape[1])}"


def _random_muse_inverse_state_key(matrix_shape: Sequence[int]) -> str:
    return f"remuon_v2_random_inv_perm_{int(matrix_shape[0])}x{int(matrix_shape[1])}"


def _random_muse_seed(
    matrix_shape: Sequence[int],
    param_state: Optional[dict] = None,
) -> int:
    global _RANDOM_MUSE_SEED_OFFSET
    if param_state is not None and "remuon_v2_random_seed" in param_state:
        return int(param_state["remuon_v2_random_seed"]) % (2**63 - 1)
    if param_state is not None:
        name = param_state.get("muon_ns_input_dump_name", "")
        if name:
            seed_key = f"{name}:{tuple(int(dim) for dim in matrix_shape)}".encode("utf-8")
            seed = int.from_bytes(hashlib.sha256(seed_key).digest()[:8], "little")
        else:
            seed = 1729 + _RANDOM_MUSE_SEED_OFFSET
            _RANDOM_MUSE_SEED_OFFSET += 1
        param_state["remuon_v2_random_seed"] = seed
        return seed % (2**63 - 1)
    rows, cols = int(matrix_shape[0]), int(matrix_shape[1])
    return (0x9E3779B97F4A7C15 + rows * 1000003 + cols * 9176) % (2**63 - 1)


def _get_or_create_random_muse_perm(
    param_state: Optional[dict],
    matrix_shape: Sequence[int],
    device: torch.device,
) -> torch.Tensor:
    numel = int(matrix_shape[0]) * int(matrix_shape[1])
    state_key = _random_muse_state_key(matrix_shape)
    perm = None if param_state is None else param_state.get(state_key)
    if perm is None or perm.numel() != numel:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_random_muse_seed(matrix_shape, param_state))
        perm = torch.randperm(numel, generator=generator)
        if param_state is not None:
            param_state[state_key] = perm
    if perm.device != device:
        perm = perm.to(device=device, non_blocking=True)
        if param_state is not None:
            param_state[state_key] = perm
    return perm


def _get_or_create_random_muse_inverse_perm(
    param_state: Optional[dict],
    matrix_shape: Sequence[int],
    device: torch.device,
) -> torch.Tensor:
    numel = int(matrix_shape[0]) * int(matrix_shape[1])
    perm = _get_or_create_random_muse_perm(param_state, matrix_shape, device)
    state_key = _random_muse_inverse_state_key(matrix_shape)
    inv_perm = None if param_state is None else param_state.get(state_key)
    if inv_perm is None or inv_perm.numel() != numel:
        perm_cpu = perm.cpu()
        inv_perm = torch.empty_like(perm_cpu)
        inv_perm[perm_cpu] = torch.arange(numel, dtype=perm_cpu.dtype)
        if param_state is not None:
            param_state[state_key] = inv_perm
    if inv_perm.device != device:
        inv_perm = inv_perm.to(device=device, non_blocking=True)
        if param_state is not None:
            param_state[state_key] = inv_perm
    return inv_perm


def random_muse_update(
    g: torch.Tensor,
    ns_steps: int,
    zeropower_mode: str = "native",
    param_state: Optional[dict] = None,
) -> torch.Tensor:
    """Shuffle entries once, polarize in the original shape, then unshuffle."""

    if g.ndim != 2:
        raise ValueError(f"Random-Muse expects a 2D tensor, got shape {tuple(g.shape)}.")
    perm = _get_or_create_random_muse_perm(param_state, g.shape, g.device)
    inv_perm = _get_or_create_random_muse_inverse_perm(param_state, g.shape, g.device)
    flat = g.reshape(-1)
    shuffled = flat.index_select(0, perm).reshape_as(g)
    shuffled_update = apply_zeropower(shuffled, steps=ns_steps, zeropower_mode=zeropower_mode)
    shuffled_update_flat = shuffled_update.reshape(-1)
    return shuffled_update_flat.index_select(0, inv_perm).reshape_as(g)


def flat_square_muon_update(
    g: torch.Tensor,
    square_shape: Sequence[int],
    ns_steps: int,
    zeropower_mode: str = "native",
) -> torch.Tensor:
    return flat_remuon_v2_update(
        g,
        reshape_shape=square_shape,
        ns_steps=ns_steps,
        zeropower_mode=zeropower_mode,
        v2_shape="square",
    )


def flat_remuon_v2_update(
    g: torch.Tensor,
    reshape_shape: Sequence[int],
    ns_steps: int,
    zeropower_mode: str = "native",
    v2_shape: str = "square",
    param_state: Optional[dict] = None,
) -> torch.Tensor:
    v2_shape = canonicalize_remuon_v2_shape(v2_shape)
    if v2_shape == "muon":
        return apply_zeropower(g, steps=ns_steps, zeropower_mode=zeropower_mode)
    if v2_shape == "vector":
        return normalized_sgdm_update(g)
    if v2_shape == "random":
        return random_muse_update(
            g,
            ns_steps=ns_steps,
            zeropower_mode=zeropower_mode,
            param_state=param_state,
        )

    g_reshaped = g.reshape(-1).reshape(tuple(reshape_shape))
    u_reshaped = apply_zeropower(g_reshaped, steps=ns_steps, zeropower_mode=zeropower_mode)
    return u_reshaped.reshape(-1).reshape_as(g)


def _validate_remuon_steps(steps: int) -> int:
    steps = int(steps)
    if steps < 0:
        raise ValueError(f"remuon ns_steps must be >= 0, got {steps}.")
    return steps


def _validate_square_threshold(square_threshold: float) -> float:
    square_threshold = float(square_threshold)
    if square_threshold < 1.0:
        raise ValueError(
            f"remuon_square_threshold must be >= 1.0, got {square_threshold}."
        )
    return square_threshold


def _validate_remuon_v2_scale_combo(v2_shape: str, v2_scale_mode: str) -> None:
    if v2_scale_mode == "muse_os_rms" and v2_shape != "muon":
        raise ValueError(
            "remuon_v2_scale_mode=muse_os_rms is only defined for "
            "remuon_v2_shape=muon."
        )


def _apply_zeropower_to_2d(
    grad_for_update: torch.Tensor,
    *,
    ns_steps: int,
    zeropower_mode: str,
    ns_compute_dtype: str,
) -> torch.Tensor:
    if zeropower_mode == "gram_ns":
        return _muon_zeropower_via_gram_newtonschulz5(
            grad_for_update,
            steps=ns_steps,
        )
    return _muon_zeropower_via_newtonschulz5(
        grad_for_update,
        steps=ns_steps,
        compute_dtype=ns_compute_dtype,
    )


def _apply_remuon_zeropower_to_2d(
    grad_for_update: torch.Tensor,
    *,
    variant: str,
    alpha: int,
    reshape_mode: str,
    square_threshold: float,
    v2_shape: str,
    v2_skinny_size: Optional[int],
    param_state: Optional[dict],
    ns_steps: int,
    zeropower_mode: str,
    ns_compute_dtype: str,
    dump_ns_input_dir: str = "",
    dump_step: Optional[int] = None,
    dump_tag: str = "remuon",
) -> torch.Tensor:
    variant = canonicalize_remuon_variant(variant)
    if variant == "square":
        reshape_mode, alpha, _reshaped_shape = choose_square_reshape_plan(
            grad_for_update.shape,
            square_threshold=square_threshold,
        )
        if reshape_mode == "none":
            _dump_muon_ns_input(
                grad_for_update,
                param_state,
                dump_dir=dump_ns_input_dir,
                dump_step=dump_step,
                dump_tag=f"{dump_tag}_square_original",
            )
            return _apply_zeropower_to_2d(
                grad_for_update,
                ns_steps=ns_steps,
                zeropower_mode=zeropower_mode,
                ns_compute_dtype=ns_compute_dtype,
            )
    elif variant == "square_v2":
        v2_shape = canonicalize_remuon_v2_shape(v2_shape)
        if v2_shape == "muon":
            _dump_muon_ns_input(
                grad_for_update,
                param_state,
                dump_dir=dump_ns_input_dir,
                dump_step=dump_step,
                dump_tag=f"{dump_tag}_muon",
            )
            return _apply_zeropower_to_2d(
                grad_for_update,
                ns_steps=ns_steps,
                zeropower_mode=zeropower_mode,
                ns_compute_dtype=ns_compute_dtype,
            )
        if v2_shape == "vector":
            return normalized_sgdm_update(grad_for_update)
        if v2_shape == "random":
            perm = _get_or_create_random_muse_perm(
                param_state,
                grad_for_update.shape,
                grad_for_update.device,
            )
            inv_perm = _get_or_create_random_muse_inverse_perm(
                param_state,
                grad_for_update.shape,
                grad_for_update.device,
            )
            flat = grad_for_update.reshape(-1)
            shuffled = flat.index_select(0, perm).reshape_as(grad_for_update)
            _dump_muon_ns_input(
                shuffled,
                param_state,
                dump_dir=dump_ns_input_dir,
                dump_step=dump_step,
                dump_tag=f"{dump_tag}_random",
            )
            shuffled_update = _apply_zeropower_to_2d(
                shuffled,
                ns_steps=ns_steps,
                zeropower_mode=zeropower_mode,
                ns_compute_dtype=ns_compute_dtype,
            )
            shuffled_update_flat = shuffled_update.reshape(-1)
            return shuffled_update_flat.index_select(0, inv_perm).reshape_as(grad_for_update)

        remuon_v2_shape = choose_remuon_v2_reshape_shape(
            grad_for_update.shape,
            v2_shape=v2_shape,
            skinny_size=v2_skinny_size,
        )
        reshaped = grad_for_update.reshape(-1).reshape(remuon_v2_shape)
        _dump_muon_ns_input(
            reshaped,
            param_state,
            dump_dir=dump_ns_input_dir,
            dump_step=dump_step,
            dump_tag=f"{dump_tag}_{v2_shape}",
        )
        reshaped_update = _apply_zeropower_to_2d(
            reshaped,
            ns_steps=ns_steps,
            zeropower_mode=zeropower_mode,
            ns_compute_dtype=ns_compute_dtype,
        )
        return reshaped_update.reshape(-1).reshape_as(grad_for_update)
    else:
        validate_reshape_shape(grad_for_update.shape, alpha, reshape_mode)

    reshaped = reshape_update_input(grad_for_update, alpha, reshape_mode)
    _dump_muon_ns_input(
        reshaped,
        param_state,
        dump_dir=dump_ns_input_dir,
        dump_step=dump_step,
        dump_tag=f"{dump_tag}_reshape",
    )
    reshaped_update = _apply_zeropower_to_2d(
        reshaped,
        ns_steps=ns_steps,
        zeropower_mode=zeropower_mode,
        ns_compute_dtype=ns_compute_dtype,
    )
    return unreshape_update_output(
        reshaped_update,
        grad_for_update.shape,
        alpha,
        reshape_mode,
    )


def _apply_remuon_zeropower(
    grad_for_update: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    *,
    variant: str,
    alpha: int,
    reshape_mode: str,
    square_threshold: float,
    v2_shape: str,
    v2_skinny_size: Optional[int],
    param_state: Optional[dict],
    ns_steps: int,
    zeropower_mode: str,
    ns_compute_dtype: str,
    dump_ns_input_dir: str = "",
    dump_step: Optional[int] = None,
    dump_tag: str = "remuon",
) -> torch.Tensor:
    expert_metadata = _get_grouped_expert_metadata(metadata_param)
    if expert_metadata is not None:
        num_local_experts, expert_inner_shape = expert_metadata
        grad_for_update_3d = grad_for_update.reshape(num_local_experts, *expert_inner_shape)
        update_3d = torch.stack(
            [
                _apply_remuon_zeropower_to_2d(
                    grad_for_update_3d[idx],
                    variant=variant,
                    alpha=alpha,
                    reshape_mode=reshape_mode,
                    square_threshold=square_threshold,
                    v2_shape=v2_shape,
                    v2_skinny_size=v2_skinny_size,
                    param_state=param_state,
                    ns_steps=ns_steps,
                    zeropower_mode=zeropower_mode,
                    ns_compute_dtype=ns_compute_dtype,
                    dump_ns_input_dir=dump_ns_input_dir,
                    dump_step=dump_step,
                    dump_tag=f"{dump_tag}_expert{idx}",
                )
                for idx in range(num_local_experts)
            ],
            dim=0,
        )
        return update_3d.reshape_as(grad_for_update)

    return _apply_remuon_zeropower_to_2d(
        grad_for_update,
        variant=variant,
        alpha=alpha,
        reshape_mode=reshape_mode,
        square_threshold=square_threshold,
        v2_shape=v2_shape,
        v2_skinny_size=v2_skinny_size,
        param_state=param_state,
        ns_steps=ns_steps,
        zeropower_mode=zeropower_mode,
        ns_compute_dtype=ns_compute_dtype,
        dump_ns_input_dir=dump_ns_input_dir,
        dump_step=dump_step,
        dump_tag=dump_tag,
    )


def _apply_remuon_zeropower_with_tp(
    grad_for_update: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    *,
    variant: str,
    alpha: int,
    reshape_mode: str,
    square_threshold: float,
    v2_shape: str,
    v2_skinny_size: Optional[int],
    param_state: Optional[dict],
    ns_steps: int,
    zeropower_mode: str,
    ns_compute_dtype: str,
    tp_mode: str,
    dump_ns_input_dir: str = "",
    dump_step: Optional[int] = None,
    dump_tag: str = "remuon",
) -> torch.Tensor:
    tp_mode = _normalize_muon_tp_mode(tp_mode)
    tp_enabled, tp_world_size, tp_rank, tp_group, partition_dim = _get_muon_tp_info(
        metadata_param,
        tp_mode,
    )
    if not tp_enabled:
        return _apply_remuon_zeropower(
            grad_for_update,
            metadata_param,
            variant=variant,
            alpha=alpha,
            reshape_mode=reshape_mode,
            square_threshold=square_threshold,
            v2_shape=v2_shape,
            v2_skinny_size=v2_skinny_size,
            param_state=param_state,
            ns_steps=ns_steps,
            zeropower_mode=zeropower_mode,
            ns_compute_dtype=ns_compute_dtype,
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
        full_update_3d = torch.stack(
            [
                _apply_remuon_zeropower_to_2d(
                    full_grad_3d[idx],
                    variant=variant,
                    alpha=alpha,
                    reshape_mode=reshape_mode,
                    square_threshold=square_threshold,
                    v2_shape=v2_shape,
                    v2_skinny_size=v2_skinny_size,
                    param_state=param_state,
                    ns_steps=ns_steps,
                    zeropower_mode=zeropower_mode,
                    ns_compute_dtype=ns_compute_dtype,
                    dump_ns_input_dir=dump_ns_input_dir,
                    dump_step=dump_step,
                    dump_tag=f"{dump_tag}_tp_full_expert{idx}",
                )
                for idx in range(full_grad_3d.size(0))
            ],
            dim=0,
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
    full_update = _apply_remuon_zeropower(
        full_grad,
        metadata_param,
        variant=variant,
        alpha=alpha,
        reshape_mode=reshape_mode,
        square_threshold=square_threshold,
        v2_shape=v2_shape,
        v2_skinny_size=v2_skinny_size,
        param_state=param_state,
        ns_steps=ns_steps,
        zeropower_mode=zeropower_mode,
        ns_compute_dtype=ns_compute_dtype,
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


def _muse_os_rms_boost_factor(original_shape: Sequence[int]) -> float:
    square_shape = choose_flat_square_shape(original_shape)
    return math.sqrt(max(original_shape) / max(square_shape))


def _adjust_lr_for_remuon_update(
    lr: float,
    param_or_shape,
    metadata_param: torch.nn.Parameter,
    *,
    variant: str,
    v2_shape: str,
    v2_skinny_size: Optional[int],
    v2_scale_mode: str,
    use_global_tp_shape: bool,
) -> float:
    variant = canonicalize_remuon_variant(variant)
    if variant != "square_v2":
        return adjust_lr_for_muon(
            lr,
            param_or_shape,
            use_global_tp_shape=use_global_tp_shape,
            reference_param=metadata_param,
        )

    v2_shape = canonicalize_remuon_v2_shape(v2_shape)
    v2_scale_mode = canonicalize_remuon_v2_scale_mode(v2_scale_mode)
    v2_skinny_size = _validate_remuon_v2_skinny_size(v2_skinny_size)
    _validate_remuon_v2_scale_combo(v2_shape, v2_scale_mode)

    original_shape = _resolve_muon_shape(
        param_or_shape,
        use_global_tp_shape=use_global_tp_shape,
        reference_param=metadata_param,
    )
    if v2_scale_mode == "reshaped":
        scale_shape = choose_remuon_v2_reshape_shape(
            original_shape,
            v2_shape=v2_shape,
            skinny_size=v2_skinny_size,
        )
        return adjust_lr_for_muon(lr, scale_shape)

    adjusted_lr = adjust_lr_for_muon(lr, original_shape)
    if v2_scale_mode == "muse_os_rms":
        adjusted_lr *= _muse_os_rms_boost_factor(original_shape)
    return adjusted_lr


def compute_remuon_update(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    *,
    momentum: float,
    nesterov: bool,
    ns_steps: int,
    variant: str = "reshape",
    alpha: int = 1,
    reshape_mode: str = "row",
    square_threshold: float = 1.25,
    v2_shape: str = "square",
    v2_skinny_size: Optional[int] = None,
    param_state: Optional[dict] = None,
    zeropower_mode: str = "ns",
    ns_compute_dtype: str = "bf16",
    ns_fused_qkv: bool = True,
    tp_mode: str = "blockwise",
    dump_ns_input_dir: str = "",
    dump_ns_input_steps=None,
) -> torch.Tensor:
    if grad.ndim != 2:
        raise ValueError(f"ReMuon only supports 2D grads. Got shape {tuple(grad.shape)}.")

    variant = canonicalize_remuon_variant(variant)
    alpha = _validate_alpha(alpha)
    reshape_mode = canonicalize_reshape_mode(reshape_mode)
    square_threshold = _validate_square_threshold(square_threshold)
    v2_shape = canonicalize_remuon_v2_shape(v2_shape)
    v2_skinny_size = _validate_remuon_v2_skinny_size(v2_skinny_size)
    ns_steps = _validate_remuon_steps(ns_steps)
    zeropower_mode = canonicalize_remuon_zeropower_mode(zeropower_mode)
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
        qkv_parts, num_query_groups = _split_fused_qkv_tensor(
            grad_for_update,
            metadata_param,
        )
        qkv_tags = ("q", "k", "v")
        qkv_updates = []
        for idx, part in enumerate(qkv_parts):
            qkv_updates.append(
                _apply_remuon_zeropower_with_tp(
                    part,
                    metadata_param,
                    variant=variant,
                    alpha=alpha,
                    reshape_mode=reshape_mode,
                    square_threshold=square_threshold,
                    v2_shape=v2_shape,
                    v2_skinny_size=v2_skinny_size,
                    param_state=param_state,
                    ns_steps=ns_steps,
                    zeropower_mode=zeropower_mode,
                    ns_compute_dtype=ns_compute_dtype,
                    tp_mode=tp_mode,
                    dump_ns_input_dir=dump_ns_input_dir,
                    dump_step=dump_step,
                    dump_tag=f"remuon_{qkv_tags[idx]}",
                )
            )
        return _merge_split_qkv_tensor(qkv_updates, tuple(grad_for_update.shape), num_query_groups)

    return _apply_remuon_zeropower_with_tp(
        grad_for_update,
        metadata_param,
        variant=variant,
        alpha=alpha,
        reshape_mode=reshape_mode,
        square_threshold=square_threshold,
        v2_shape=v2_shape,
        v2_skinny_size=v2_skinny_size,
        param_state=param_state,
        ns_steps=ns_steps,
        zeropower_mode=zeropower_mode,
        ns_compute_dtype=ns_compute_dtype,
        tp_mode=tp_mode,
        dump_ns_input_dir=dump_ns_input_dir,
        dump_step=dump_step,
        dump_tag="remuon",
    )


def compute_remuon_update_and_lr(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    metadata_param: torch.nn.Parameter,
    *,
    momentum: float,
    nesterov: bool,
    ns_steps: int,
    variant: str = "reshape",
    alpha: int = 1,
    reshape_mode: str = "row",
    square_threshold: float = 1.25,
    v2_shape: str = "square",
    v2_skinny_size: Optional[int] = None,
    v2_scale_mode: str = "original",
    param_state: Optional[dict] = None,
    zeropower_mode: str = "ns",
    ns_compute_dtype: str = "bf16",
    ns_fused_qkv: bool = True,
    tp_mode: str = "blockwise",
    lr: float,
    use_global_tp_shape: bool = False,
    dump_ns_input_dir: str = "",
    dump_ns_input_steps=None,
) -> tuple[torch.Tensor, float]:
    del use_global_tp_shape
    effective_use_global_tp_shape = muon_lr_scaling_uses_global_tp_shape(tp_mode)
    v2_shape = canonicalize_remuon_v2_shape(v2_shape)
    v2_scale_mode = canonicalize_remuon_v2_scale_mode(v2_scale_mode)
    v2_skinny_size = _validate_remuon_v2_skinny_size(v2_skinny_size)
    _validate_remuon_v2_scale_combo(v2_shape, v2_scale_mode)
    update = compute_remuon_update(
        grad,
        momentum_buffer,
        metadata_param,
        momentum=momentum,
        nesterov=nesterov,
        ns_steps=ns_steps,
        variant=variant,
        alpha=alpha,
        reshape_mode=reshape_mode,
        square_threshold=square_threshold,
        v2_shape=v2_shape,
        v2_skinny_size=v2_skinny_size,
        param_state=param_state,
        zeropower_mode=zeropower_mode,
        ns_compute_dtype=ns_compute_dtype,
        ns_fused_qkv=ns_fused_qkv,
        tp_mode=tp_mode,
        dump_ns_input_dir=dump_ns_input_dir,
        dump_ns_input_steps=dump_ns_input_steps,
    )

    if getattr(metadata_param, "is_qkv", False) and not ns_fused_qkv:
        qkv_updates, num_query_groups = _split_fused_qkv_tensor(update, metadata_param)
        qkv_updates = [
            part
            * _adjust_lr_for_remuon_update(
                lr,
                part.shape,
                metadata_param,
                variant=variant,
                v2_shape=v2_shape,
                v2_skinny_size=v2_skinny_size,
                v2_scale_mode=v2_scale_mode,
                use_global_tp_shape=effective_use_global_tp_shape,
            )
            for part in qkv_updates
        ]
        return _merge_split_qkv_tensor(
            qkv_updates,
            tuple(update.shape),
            num_query_groups,
        ), 1.0

    return update, _adjust_lr_for_remuon_update(
        lr,
        metadata_param,
        metadata_param,
        variant=variant,
        v2_shape=v2_shape,
        v2_skinny_size=v2_skinny_size,
        v2_scale_mode=v2_scale_mode,
        use_global_tp_shape=effective_use_global_tp_shape,
    )


class MegatronReMuon(torch.optim.Optimizer):
    """Megatron-compatible ReMuon optimizer.

    This class mirrors the existing Muon optimizer interface, but reshapes the
    matrix that enters Newton-Schulz and unreshapes the resulting update before
    applying it to the original parameter shard. `variant` selects the reshape
    rule: alpha row/column ReMuon, SquareReMuon, or SquareReMuonV2.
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
        variant: str = "reshape",
        alpha: int = 1,
        reshape_mode: str = "row",
        square_threshold: float = 1.25,
        v2_shape: str = "square",
        v2_skinny_size: Optional[int] = None,
        v2_scale_mode: str = "original",
        use_global_tp_shape: bool = False,
        zeropower_mode: str = "ns",
        ns_compute_dtype: str = "bf16",
        ns_fused_qkv: bool = True,
        tp_mode: str = "blockwise",
        dump_ns_input_dir: str = "",
        dump_ns_input_steps=None,
    ):
        variant = canonicalize_remuon_variant(variant)
        alpha = _validate_alpha(alpha)
        reshape_mode = canonicalize_reshape_mode(reshape_mode)
        square_threshold = _validate_square_threshold(square_threshold)
        v2_shape = canonicalize_remuon_v2_shape(v2_shape)
        v2_skinny_size = _validate_remuon_v2_skinny_size(v2_skinny_size)
        v2_scale_mode = canonicalize_remuon_v2_scale_mode(v2_scale_mode)
        _validate_remuon_v2_scale_combo(v2_shape, v2_scale_mode)
        zeropower_mode = canonicalize_remuon_zeropower_mode(zeropower_mode)
        ns_compute_dtype = _normalize_muon_ns_compute_dtype(ns_compute_dtype)
        tp_mode = _normalize_muon_tp_mode(tp_mode)
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            variant=variant,
            alpha=alpha,
            reshape_mode=reshape_mode,
            square_threshold=square_threshold,
            v2_shape=v2_shape,
            v2_skinny_size=v2_skinny_size,
            v2_scale_mode=v2_scale_mode,
            use_global_tp_shape=use_global_tp_shape,
            zeropower_mode=zeropower_mode,
            ns_compute_dtype=ns_compute_dtype,
            ns_fused_qkv=ns_fused_qkv,
            tp_mode=tp_mode,
            dump_ns_input_dir=dump_ns_input_dir,
            dump_ns_input_steps=dump_ns_input_steps,
        )
        super().__init__(params, defaults)

        for group in self.param_groups:
            group_variant = canonicalize_remuon_variant(group.get("variant", variant))
            group_alpha = _validate_alpha(group.get("alpha", alpha))
            group_mode = canonicalize_reshape_mode(group.get("reshape_mode", reshape_mode))
            group_square_threshold = _validate_square_threshold(
                group.get("square_threshold", square_threshold)
            )
            group_v2_shape = canonicalize_remuon_v2_shape(group.get("v2_shape", v2_shape))
            group_v2_skinny_size = _validate_remuon_v2_skinny_size(
                group.get("v2_skinny_size", v2_skinny_size)
            )
            group_v2_scale_mode = canonicalize_remuon_v2_scale_mode(
                group.get("v2_scale_mode", v2_scale_mode)
            )
            _validate_remuon_v2_scale_combo(group_v2_shape, group_v2_scale_mode)
            for param in group["params"]:
                if param.ndim != 2:
                    raise ValueError(
                        f"ReMuon only supports 2D params. Got shape {tuple(param.shape)}."
                    )
                expert_metadata = _get_grouped_expert_metadata(param)
                if expert_metadata is not None:
                    _, expert_inner_shape = expert_metadata
                    if group_variant == "reshape":
                        validate_reshape_shape(expert_inner_shape, group_alpha, group_mode)
                    elif group_variant == "square":
                        choose_square_reshape_plan(
                            expert_inner_shape,
                            square_threshold=group_square_threshold,
                        )
                    else:
                        choose_remuon_v2_reshape_shape(
                            expert_inner_shape,
                            v2_shape=group_v2_shape,
                            skinny_size=group_v2_skinny_size,
                        )
                else:
                    if group_variant == "reshape":
                        validate_reshape_shape(param.shape, group_alpha, group_mode)
                    elif group_variant == "square":
                        choose_square_reshape_plan(
                            param.shape,
                            square_threshold=group_square_threshold,
                        )
                    else:
                        choose_remuon_v2_reshape_shape(
                            param.shape,
                            v2_shape=group_v2_shape,
                            skinny_size=group_v2_skinny_size,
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
            variant = group.get("variant", "reshape")
            alpha = group.get("alpha", 1)
            reshape_mode = group.get("reshape_mode", "row")
            square_threshold = group.get("square_threshold", 1.25)
            v2_shape = group.get("v2_shape", "square")
            v2_skinny_size = group.get("v2_skinny_size", None)
            v2_scale_mode = group.get("v2_scale_mode", "original")
            use_global_tp_shape = group.get("use_global_tp_shape", False)
            zeropower_mode = group.get("zeropower_mode", "ns")
            ns_compute_dtype = group.get("ns_compute_dtype", "bf16")
            ns_fused_qkv = group.get("ns_fused_qkv", True)
            tp_mode = group.get("tp_mode", "blockwise")
            dump_ns_input_dir = group.get("dump_ns_input_dir", "")
            dump_ns_input_steps = group.get("dump_ns_input_steps", None)

            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue

                update, adjusted_lr = compute_remuon_update_and_lr(
                    grad,
                    get_or_create_fp32_momentum_buffer(self.state[param], param),
                    param,
                    momentum=momentum,
                    nesterov=nesterov,
                    ns_steps=ns_steps,
                    variant=variant,
                    alpha=alpha,
                    reshape_mode=reshape_mode,
                    square_threshold=square_threshold,
                    v2_shape=v2_shape,
                    v2_skinny_size=v2_skinny_size,
                    v2_scale_mode=v2_scale_mode,
                    param_state=self.state[param],
                    zeropower_mode=zeropower_mode,
                    ns_compute_dtype=ns_compute_dtype,
                    ns_fused_qkv=ns_fused_qkv,
                    tp_mode=tp_mode,
                    dump_ns_input_dir=dump_ns_input_dir,
                    dump_ns_input_steps=dump_ns_input_steps,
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

        return loss


class MegatronSquareReMuon(MegatronReMuon):
    """Megatron-compatible SquareReMuon optimizer."""

    def __init__(self, *args, **kwargs):
        kwargs["variant"] = "square"
        super().__init__(*args, **kwargs)


class MegatronSquareReMuonV2(MegatronReMuon):
    """Megatron-compatible SquareReMuonV2 optimizer."""

    def __init__(self, *args, **kwargs):
        kwargs["variant"] = "square_v2"
        super().__init__(*args, **kwargs)


class _MuonAdamWBase(torch.optim.Optimizer):
    def __init__(
        self,
        muon_params: Iterable[torch.nn.Parameter],
        adamw_params: Iterable[torch.nn.Parameter] | None,
        defaults: dict,
    ) -> None:
        muon_params = list(muon_params)
        adamw_params = list(adamw_params) if adamw_params is not None else []
        if not muon_params:
            raise ValueError("muon_params must contain at least one 2D parameter.")

        params = muon_params + adamw_params
        super().__init__(params, defaults)

        for idx, param in enumerate(muon_params):
            if param.ndim != 2:
                raise ValueError(f"Muon parameters must be 2D, got shape {tuple(param.shape)}.")
            state = self.state[param]
            state["use_muon"] = True
            self._init_muon_state(param, idx)

        for param in adamw_params:
            self.state[param]["use_muon"] = False

    def _init_muon_state(self, param: torch.nn.Parameter, param_idx: int) -> None:
        del param, param_idx

    def _muon_update(
        self,
        g: torch.Tensor,
        param: torch.nn.Parameter,
        state: dict,
        group: dict,
    ) -> torch.Tensor:
        raise NotImplementedError

    @staticmethod
    def adjust_lr_for_muon(
        lr: float,
        param_shape: Sequence[int],
        muon_lr_scale: float,
    ) -> float:
        n, m = param_shape[:2]
        return lr * muon_lr_scale * math.sqrt(max(n, m))

    def _adjusted_muon_lr(
        self,
        lr: float,
        param: torch.nn.Parameter,
        state: dict,
        group: dict,
    ) -> float:
        del state
        return self.adjust_lr_for_muon(
            lr,
            param.shape,
            group["muon_lr_scale"],
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]

            for param in group["params"]:
                if not self.state[param]["use_muon"]:
                    continue
                grad = param.grad
                if grad is None:
                    continue

                state = self.state[param]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)

                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(grad)
                update_input = grad.add(buf, alpha=momentum) if group["nesterov"] else buf
                update = self._muon_update(update_input, param, state, group)

                adjusted_lr = self._adjusted_muon_lr(
                    lr,
                    param,
                    state,
                    group,
                )
                param.mul_(1 - lr * group["weight_decay"])
                param.add_(update, alpha=-adjusted_lr)

            beta1, beta2 = group["adamw_betas"]
            eps = group["adamw_eps"]
            weight_decay = group["weight_decay"]

            for param in group["params"]:
                if self.state[param]["use_muon"]:
                    continue
                grad = param.grad
                if grad is None:
                    continue

                state = self.state[param]
                if "step" not in state:
                    state["step"] = 0
                    state["moment1"] = torch.zeros_like(grad)
                    state["moment2"] = torch.zeros_like(grad)
                state["step"] += 1

                moment1 = state["moment1"]
                moment2 = state["moment2"]
                moment1.lerp_(grad, 1 - beta1)
                moment2.lerp_(grad.square(), 1 - beta2)

                denom = moment2.sqrt().add_(eps)
                bias_correction1 = 1 - beta1 ** state["step"]
                bias_correction2 = 1 - beta2 ** state["step"]
                scale = bias_correction1 / math.sqrt(bias_correction2)
                adam_update = moment1 / denom

                param.mul_(1 - lr * weight_decay)
                param.add_(adam_update, alpha=-lr / scale)

        return loss


def _resolve_weight_decay(weight_decay: float, wd: float | None) -> float:
    return weight_decay if wd is None else wd


class ReMuon(_MuonAdamWBase):
    """alpha-Reshape-Muon.

    Row mode:
        (n, m) -> (n / alpha, alpha * m)

    Column mode:
        (n, m) -> (alpha * n, m / alpha)
    """

    def __init__(
        self,
        muon_params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        wd: float | None = None,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        alpha: int = 1,
        reshape_mode: str = "row",
        muon_lr_scale: float = 0.2,
        zeropower_mode: str = "native",
        adamw_params: Iterable[torch.nn.Parameter] | None = None,
        adamw_betas: Tuple[float, float] = (0.95, 0.95),
        adamw_eps: float = 1e-8,
    ) -> None:
        self.alpha = _validate_alpha(alpha)
        self.reshape_mode = canonicalize_reshape_mode(reshape_mode)
        self.zeropower_mode = canonicalize_zeropower_mode(zeropower_mode)

        defaults = dict(
            lr=lr,
            weight_decay=_resolve_weight_decay(weight_decay, wd),
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            alpha=self.alpha,
            reshape_mode=self.reshape_mode,
            muon_lr_scale=muon_lr_scale,
            zeropower_mode=self.zeropower_mode,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
        )
        super().__init__(muon_params=muon_params, adamw_params=adamw_params, defaults=defaults)

    def _init_muon_state(self, param: torch.nn.Parameter, param_idx: int) -> None:
        del param_idx
        validate_reshape_shape(param.shape, self.alpha, self.reshape_mode)

    def _muon_update(
        self,
        g: torch.Tensor,
        param: torch.nn.Parameter,
        state: dict,
        group: dict,
    ) -> torch.Tensor:
        del param, state
        return reshape_muon_update(
            g,
            alpha=group["alpha"],
            ns_steps=group["ns_steps"],
            zeropower_mode=group["zeropower_mode"],
            reshape_mode=group["reshape_mode"],
        )


class SquareReMuon(_MuonAdamWBase):
    """Structure-preserving square-ish ReMuon.

    Tall matrices use row grouping, wide matrices use column grouping, and
    already near-square matrices are left in their original shape.
    """

    def __init__(
        self,
        muon_params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        wd: float | None = None,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        square_threshold: float = 1.25,
        muon_lr_scale: float = 0.2,
        zeropower_mode: str = "native",
        adamw_params: Iterable[torch.nn.Parameter] | None = None,
        adamw_betas: Tuple[float, float] = (0.95, 0.95),
        adamw_eps: float = 1e-8,
    ) -> None:
        self.square_threshold = square_threshold
        self.zeropower_mode = canonicalize_zeropower_mode(zeropower_mode)

        defaults = dict(
            lr=lr,
            weight_decay=_resolve_weight_decay(weight_decay, wd),
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            square_threshold=square_threshold,
            muon_lr_scale=muon_lr_scale,
            zeropower_mode=self.zeropower_mode,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
        )
        super().__init__(muon_params=muon_params, adamw_params=adamw_params, defaults=defaults)

    def _init_muon_state(self, param: torch.nn.Parameter, param_idx: int) -> None:
        del param_idx
        self.state[param]["square_reshape_plan"] = choose_square_reshape_plan(
            param.shape,
            square_threshold=self.square_threshold,
        )

    def _muon_update(
        self,
        g: torch.Tensor,
        param: torch.nn.Parameter,
        state: dict,
        group: dict,
    ) -> torch.Tensor:
        del param
        return square_reshape_muon_update(
            g,
            plan=state["square_reshape_plan"],
            ns_steps=group["ns_steps"],
            zeropower_mode=group["zeropower_mode"],
        )


class SquareReMuonV2(_MuonAdamWBase):
    """Flattened ReMuon V2 ablations.

    By default this is Muse-OS: flatten to the closest square factor pair,
    orthogonalize, reshape back, and scale by the original matrix shape.
    """

    def __init__(
        self,
        muon_params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        wd: float | None = None,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        muon_lr_scale: float = 0.2,
        zeropower_mode: str = "native",
        v2_shape: str = "square",
        v2_skinny_size: Optional[int] = None,
        v2_scale_mode: str = "original",
        adamw_params: Iterable[torch.nn.Parameter] | None = None,
        adamw_betas: Tuple[float, float] = (0.95, 0.95),
        adamw_eps: float = 1e-8,
    ) -> None:
        self.zeropower_mode = canonicalize_zeropower_mode(zeropower_mode)
        self.v2_shape = canonicalize_remuon_v2_shape(v2_shape)
        self.v2_skinny_size = _validate_remuon_v2_skinny_size(v2_skinny_size)
        self.v2_scale_mode = canonicalize_remuon_v2_scale_mode(v2_scale_mode)
        _validate_remuon_v2_scale_combo(self.v2_shape, self.v2_scale_mode)

        defaults = dict(
            lr=lr,
            weight_decay=_resolve_weight_decay(weight_decay, wd),
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            muon_lr_scale=muon_lr_scale,
            zeropower_mode=self.zeropower_mode,
            v2_shape=self.v2_shape,
            v2_skinny_size=self.v2_skinny_size,
            v2_scale_mode=self.v2_scale_mode,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
        )
        super().__init__(muon_params=muon_params, adamw_params=adamw_params, defaults=defaults)

    def _init_muon_state(self, param: torch.nn.Parameter, param_idx: int) -> None:
        reshape_shape = choose_remuon_v2_reshape_shape(
            param.shape,
            v2_shape=self.v2_shape,
            skinny_size=self.v2_skinny_size,
        )
        self.state[param]["remuon_v2_reshape_shape"] = reshape_shape
        if self.v2_shape == "random":
            self.state[param]["remuon_v2_random_seed"] = 1729 + int(param_idx)
        if self.v2_shape == "square":
            self.state[param]["flat_square_shape"] = reshape_shape

    def _muon_update(
        self,
        g: torch.Tensor,
        param: torch.nn.Parameter,
        state: dict,
        group: dict,
    ) -> torch.Tensor:
        del param
        return flat_remuon_v2_update(
            g,
            reshape_shape=state["remuon_v2_reshape_shape"],
            ns_steps=group["ns_steps"],
            zeropower_mode=group["zeropower_mode"],
            v2_shape=group["v2_shape"],
            param_state=state,
        )

    def _adjusted_muon_lr(
        self,
        lr: float,
        param: torch.nn.Parameter,
        state: dict,
        group: dict,
    ) -> float:
        del state
        adjusted_lr = _adjust_lr_for_remuon_update(
            lr,
            param,
            param,
            variant="square_v2",
            v2_shape=group["v2_shape"],
            v2_skinny_size=group["v2_skinny_size"],
            v2_scale_mode=group["v2_scale_mode"],
            use_global_tp_shape=False,
        )
        return adjusted_lr * (group["muon_lr_scale"] / 0.2)


ReshapeMuon = ReMuon
AlphaReshapeMuon = ReMuon
Remuon = ReMuon
SquareReshapeMuon = SquareReMuon
SquareRemuon = SquareReMuon
SqureReMuonV2 = SquareReMuonV2
SquareRemuonV2 = SquareReMuonV2

__all__ = [
    "ReMuon",
    "ReshapeMuon",
    "AlphaReshapeMuon",
    "Remuon",
    "SquareReMuon",
    "SquareReshapeMuon",
    "SquareRemuon",
    "SquareReMuonV2",
    "SqureReMuonV2",
    "SquareRemuonV2",
    "MegatronReMuon",
    "MegatronSquareReMuon",
    "MegatronSquareReMuonV2",
    "split_muon_params",
    "zeropower_via_newtonschulz5",
    "compute_remuon_update",
    "compute_remuon_update_and_lr",
    "choose_square_reshape_plan",
    "choose_flat_square_shape",
    "choose_flat_skinny_shape",
    "choose_flat_vector_shape",
    "choose_remuon_v2_reshape_shape",
    "random_muse_update",
    "canonicalize_remuon_variant",
    "canonicalize_remuon_v2_shape",
    "canonicalize_remuon_v2_scale_mode",
]