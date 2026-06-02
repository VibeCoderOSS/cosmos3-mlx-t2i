from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TextSegment:
    input_ids: np.ndarray
    text_indexes: np.ndarray
    und_len: int
    text_mrope_ids: np.ndarray
    vision_start_temporal_offset: int | float


@dataclass(frozen=True)
class VisionSegment:
    vision_token_shapes: list[tuple[int, int, int]]
    vision_sequence_indexes: np.ndarray
    vision_mse_loss_indexes: np.ndarray
    vision_noisy_frame_indexes: list[np.ndarray]
    vision_mrope_ids: np.ndarray
    num_vision_tokens: int
    num_noisy_vision_tokens: int


@dataclass(frozen=True)
class PackedT2ISequence:
    text: TextSegment
    vision: VisionSegment
    position_ids: np.ndarray
    sequence_length: int


def get_3d_mrope_ids_text_tokens(
    num_tokens: int,
    temporal_offset: int | float,
    use_float_positions: bool = False,
) -> tuple[np.ndarray, int | float]:
    dtype = np.float32 if use_float_positions else np.int64
    ids = np.arange(num_tokens, dtype=dtype) + temporal_offset
    if not use_float_positions:
        ids = ids.astype(np.int64)
    mrope_ids = np.broadcast_to(ids[None, :], (3, num_tokens)).copy()
    return mrope_ids, temporal_offset + num_tokens


def get_3d_mrope_ids_vae_tokens(
    grid_t: int,
    grid_h: int,
    grid_w: int,
    temporal_offset: int | float,
    reset_spatial_indices: bool = True,
    fps: float | None = None,
    base_fps: float = 24.0,
    temporal_compression_factor: int = 4,
    base_temporal_compression_factor: int | None = None,
    start_frame_offset: int = 0,
) -> tuple[np.ndarray, int | float]:
    fps_modulation_enabled = fps is not None and grid_t > 1
    effective_base_tcf = base_temporal_compression_factor or temporal_compression_factor
    if fps_modulation_enabled:
        tps = fps / temporal_compression_factor
        base_tps = base_fps / effective_base_tcf
        frame_indices = np.arange(grid_t, dtype=np.float32)
        scaled_t = (frame_indices + start_frame_offset) / tps * base_tps + temporal_offset
        t_index = np.broadcast_to(scaled_t[:, None], (grid_t, grid_h * grid_w)).reshape(-1)
    else:
        t_index = (
            np.broadcast_to(np.arange(grid_t, dtype=np.int64)[:, None], (grid_t, grid_h * grid_w)).reshape(-1)
            + int(temporal_offset)
            + start_frame_offset
        )

    h_index = np.broadcast_to(np.arange(grid_h, dtype=np.int64)[None, :, None], (grid_t, grid_h, grid_w)).reshape(-1)
    w_index = np.broadcast_to(np.arange(grid_w, dtype=np.int64)[None, None, :], (grid_t, grid_h, grid_w)).reshape(-1)

    if not reset_spatial_indices:
        spatial_offset = int(temporal_offset)
        h_index = h_index + spatial_offset
        w_index = w_index + spatial_offset

    if fps_modulation_enabled:
        mrope_ids = np.stack([t_index, h_index.astype(np.float32), w_index.astype(np.float32)], axis=0)
    else:
        mrope_ids = np.stack([t_index, h_index, w_index], axis=0)
    return mrope_ids, math.ceil(float(np.max(mrope_ids))) + 1


def prepare_text_segment(
    input_ids: list[int],
    temporal_modality_margin: int = 15000,
    enable_fps_modulation: bool = True,
) -> TextSegment:
    und_len = len(input_ids)
    text_mrope_ids, next_mrope_offset = get_3d_mrope_ids_text_tokens(
        num_tokens=und_len,
        temporal_offset=0,
        use_float_positions=enable_fps_modulation,
    )
    return TextSegment(
        input_ids=np.asarray(input_ids, dtype=np.int64),
        text_indexes=np.arange(und_len, dtype=np.int64),
        und_len=und_len,
        text_mrope_ids=text_mrope_ids,
        vision_start_temporal_offset=next_mrope_offset + temporal_modality_margin,
    )


def prepare_image_vision_segment(
    *,
    und_len: int,
    height: int,
    width: int,
    mrope_offset: int | float,
    latent_downsample_factor: int = 16,
    latent_patch_size: int = 2,
    base_fps: float = 24.0,
    temporal_compression_factor: int = 4,
    reset_spatial_indices: bool = True,
    enable_fps_modulation: bool = True,
) -> VisionSegment:
    if height % latent_downsample_factor != 0 or width % latent_downsample_factor != 0:
        raise ValueError(f"height and width must be divisible by {latent_downsample_factor}")

    latent_t = 1
    latent_h = height // latent_downsample_factor
    latent_w = width // latent_downsample_factor
    patch_h = math.ceil(latent_h / latent_patch_size)
    patch_w = math.ceil(latent_w / latent_patch_size)
    num_vision_tokens = latent_t * patch_h * patch_w
    sequence_indexes = np.arange(und_len, und_len + num_vision_tokens, dtype=np.int64)
    noisy_frame_indexes = np.arange(0, latent_t, dtype=np.int64)
    mrope_ids, _ = get_3d_mrope_ids_vae_tokens(
        grid_t=latent_t,
        grid_h=patch_h,
        grid_w=patch_w,
        temporal_offset=mrope_offset,
        reset_spatial_indices=reset_spatial_indices,
        fps=None if enable_fps_modulation else None,
        base_fps=base_fps,
        temporal_compression_factor=temporal_compression_factor,
    )
    return VisionSegment(
        vision_token_shapes=[(latent_t, patch_h, patch_w)],
        vision_sequence_indexes=sequence_indexes,
        vision_mse_loss_indexes=sequence_indexes.copy(),
        vision_noisy_frame_indexes=[noisy_frame_indexes],
        vision_mrope_ids=mrope_ids,
        num_vision_tokens=num_vision_tokens,
        num_noisy_vision_tokens=num_vision_tokens,
    )


def pack_t2i_sequence(
    input_ids: list[int],
    *,
    height: int,
    width: int,
    temporal_modality_margin: int = 15000,
    enable_fps_modulation: bool = True,
) -> PackedT2ISequence:
    text = prepare_text_segment(
        input_ids,
        temporal_modality_margin=temporal_modality_margin,
        enable_fps_modulation=enable_fps_modulation,
    )
    vision = prepare_image_vision_segment(
        und_len=text.und_len,
        height=height,
        width=width,
        mrope_offset=text.vision_start_temporal_offset,
        enable_fps_modulation=enable_fps_modulation,
    )
    position_ids = np.concatenate([text.text_mrope_ids, vision.vision_mrope_ids], axis=1)
    return PackedT2ISequence(
        text=text,
        vision=vision,
        position_ids=position_ids,
        sequence_length=text.und_len + vision.num_vision_tokens,
    )
