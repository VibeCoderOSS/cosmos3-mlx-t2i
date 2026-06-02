from __future__ import annotations

import numpy as np


SUPPORTED_PACKED_BITS = {2, 4, 8}


def quantize_affine_numpy(
    weight: np.ndarray,
    *,
    group_size: int,
    bits: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if bits not in SUPPORTED_PACKED_BITS:
        raise ValueError(f"NumPy affine packing currently supports bits={sorted(SUPPORTED_PACKED_BITS)}")
    if weight.ndim < 2:
        raise ValueError("weight must have at least two dimensions")
    if weight.shape[-1] % group_size != 0:
        raise ValueError("last dimension must be divisible by group_size")

    source_dtype = np.float16 if weight.dtype == np.float16 else np.float32
    values = weight.astype(np.float32, copy=False)
    original_shape = values.shape
    groups_per_row = original_shape[-1] // group_size
    grouped = values.reshape(*original_shape[:-1], groups_per_row, group_size)

    alpha = np.max(grouped, axis=-1)
    beta = np.min(grouped, axis=-1)
    qmax = (1 << bits) - 1
    scales = (alpha - beta) / qmax
    safe_scales = np.where(scales == 0, 1.0, scales)
    q_values = np.rint((grouped - beta[..., None]) / safe_scales[..., None])
    q_values = np.clip(q_values, 0, qmax).astype(np.uint32)
    q_values = np.where(scales[..., None] == 0, 0, q_values).astype(np.uint32)

    pack_factor = 32 // bits
    words_per_group = group_size // pack_factor
    q_grouped_words = q_values.reshape(*q_values.shape[:-1], words_per_group, pack_factor)
    shifts = (np.arange(pack_factor, dtype=np.uint32) * bits).reshape(
        *((1,) * (q_grouped_words.ndim - 1)),
        pack_factor,
    )
    packed = np.bitwise_or.reduce(q_grouped_words << shifts, axis=-1).astype(np.uint32)
    qweight = packed.reshape(*original_shape[:-1], groups_per_row * words_per_group)

    return qweight, scales.astype(source_dtype), beta.astype(source_dtype)


def dequantize_affine_numpy(
    qweight: np.ndarray,
    *,
    original_shape: tuple[int, ...],
    scales: np.ndarray,
    biases: np.ndarray,
    group_size: int,
    bits: int,
) -> np.ndarray:
    if bits not in SUPPORTED_PACKED_BITS:
        raise ValueError(f"NumPy affine unpacking currently supports bits={sorted(SUPPORTED_PACKED_BITS)}")
    pack_factor = 32 // bits
    groups_per_row = original_shape[-1] // group_size
    words_per_group = group_size // pack_factor
    packed = qweight.reshape(*original_shape[:-1], groups_per_row, words_per_group)
    shifts = (np.arange(pack_factor, dtype=np.uint32) * bits).reshape(
        *((1,) * packed.ndim),
        pack_factor,
    )
    mask = np.uint32((1 << bits) - 1)
    expanded = ((packed[..., None] >> shifts) & mask).astype(np.float32)
    q_values = expanded.reshape(*original_shape[:-1], groups_per_row, group_size)
    values = q_values * scales.astype(np.float32)[..., None] + biases.astype(np.float32)[..., None]
    return values.reshape(original_shape)
