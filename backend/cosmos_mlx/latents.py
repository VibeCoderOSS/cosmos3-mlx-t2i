from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ImageLatents:
    values: np.ndarray
    shape: tuple[int, int, int, int, int]
    latent_frames: int
    latent_height: int
    latent_width: int
    patch_height: int
    patch_width: int
    vision_tokens: int


@dataclass(frozen=True)
class PatchifiedLatents:
    tokens: np.ndarray
    original_shape: tuple[int, int, int, int, int]
    padded_height: int
    padded_width: int
    patch_size: int


@dataclass(frozen=True)
class PatchifiedLatentsMlx:
    tokens: object
    original_shape: tuple[int, int, int, int, int]
    padded_height: int
    padded_width: int
    patch_size: int


def prepare_image_latents(
    *,
    height: int,
    width: int,
    seed: int,
    channels: int = 48,
    num_frames: int = 1,
    latent_downsample_factor: int = 16,
    latent_patch_size: int = 2,
) -> ImageLatents:
    if num_frames != 1:
        raise RuntimeError("This MLX port currently supports image-only num_frames=1.")
    if height % latent_downsample_factor != 0 or width % latent_downsample_factor != 0:
        raise RuntimeError(f"height and width must be divisible by {latent_downsample_factor}.")
    latent_frames = 1
    latent_height = height // latent_downsample_factor
    latent_width = width // latent_downsample_factor
    patch_height = (latent_height + latent_patch_size - 1) // latent_patch_size
    patch_width = (latent_width + latent_patch_size - 1) // latent_patch_size
    rng = np.random.default_rng(seed)
    values = rng.standard_normal(
        (1, channels, latent_frames, latent_height, latent_width),
        dtype=np.float32,
    )
    return ImageLatents(
        values=values,
        shape=tuple(int(dim) for dim in values.shape),
        latent_frames=latent_frames,
        latent_height=latent_height,
        latent_width=latent_width,
        patch_height=patch_height,
        patch_width=patch_width,
        vision_tokens=latent_frames * patch_height * patch_width,
    )


def patchify_latents(latents: np.ndarray, patch_size: int = 2) -> PatchifiedLatents:
    if latents.ndim != 5:
        raise RuntimeError("latents must be [B, C, T, H, W].")
    batch, channels, frames, height, width = (int(dim) for dim in latents.shape)
    pad_h = (-height) % patch_size
    pad_w = (-width) % patch_size
    if pad_h or pad_w:
        latents = np.pad(latents, ((0, 0), (0, 0), (0, 0), (0, pad_h), (0, pad_w)))
    padded_height = height + pad_h
    padded_width = width + pad_w
    patch_h = padded_height // patch_size
    patch_w = padded_width // patch_size
    tokens = latents.reshape(batch, channels, frames, patch_h, patch_size, patch_w, patch_size)
    tokens = tokens.transpose(0, 2, 3, 5, 4, 6, 1)
    tokens = tokens.reshape(batch, frames * patch_h * patch_w, patch_size * patch_size * channels)
    return PatchifiedLatents(
        tokens=tokens,
        original_shape=(batch, channels, frames, height, width),
        padded_height=padded_height,
        padded_width=padded_width,
        patch_size=patch_size,
    )


def unpatchify_latents(patched: PatchifiedLatents) -> np.ndarray:
    batch, channels, frames, height, width = patched.original_shape
    patch_size = patched.patch_size
    patch_h = patched.padded_height // patch_size
    patch_w = patched.padded_width // patch_size
    values = patched.tokens.reshape(batch, frames, patch_h, patch_w, patch_size, patch_size, channels)
    values = values.transpose(0, 6, 1, 2, 4, 3, 5)
    values = values.reshape(batch, channels, frames, patched.padded_height, patched.padded_width)
    return values[:, :, :, :height, :width]


def patchify_latents_mlx(latents, patch_size: int = 2) -> PatchifiedLatentsMlx:
    import mlx.core as mx

    if len(latents.shape) != 5:
        raise RuntimeError("latents must be [B, C, T, H, W].")
    batch, channels, frames, height, width = (int(dim) for dim in latents.shape)
    pad_h = (-height) % patch_size
    pad_w = (-width) % patch_size
    values = latents
    if pad_h or pad_w:
        values = mx.pad(values, ((0, 0), (0, 0), (0, 0), (0, pad_h), (0, pad_w)))
    padded_height = height + pad_h
    padded_width = width + pad_w
    patch_h = padded_height // patch_size
    patch_w = padded_width // patch_size
    tokens = values.reshape(batch, channels, frames, patch_h, patch_size, patch_w, patch_size)
    tokens = tokens.transpose(0, 2, 3, 5, 4, 6, 1)
    tokens = tokens.reshape(batch, frames * patch_h * patch_w, patch_size * patch_size * channels)
    return PatchifiedLatentsMlx(
        tokens=tokens,
        original_shape=(batch, channels, frames, height, width),
        padded_height=padded_height,
        padded_width=padded_width,
        patch_size=patch_size,
    )


def unpatchify_latents_mlx(patched: PatchifiedLatentsMlx):
    batch, channels, frames, height, width = patched.original_shape
    patch_size = patched.patch_size
    patch_h = patched.padded_height // patch_size
    patch_w = patched.padded_width // patch_size
    values = patched.tokens.reshape(batch, frames, patch_h, patch_w, patch_size, patch_size, channels)
    values = values.transpose(0, 6, 1, 2, 4, 3, 5)
    values = values.reshape(batch, channels, frames, patched.padded_height, patched.padded_width)
    return values[:, :, :, :height, :width]
