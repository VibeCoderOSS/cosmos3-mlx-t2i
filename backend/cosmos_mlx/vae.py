from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .safetensor_reader import read_safetensor_tensor, read_tensor_metadata
from .layers import silu_numpy, softmax_numpy


@dataclass(frozen=True)
class WanVAEConfig:
    z_dim: int
    out_channels: int
    in_channels: int
    base_dim: int
    decoder_base_dim: int
    dim_mult: tuple[int, ...]
    patch_size: int
    scale_factor_spatial: int
    scale_factor_temporal: int
    latents_mean: tuple[float, ...]
    latents_std: tuple[float, ...]
    num_res_blocks: int
    is_residual: bool

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WanVAEConfig":
        return cls(
            z_dim=int(data["z_dim"]),
            out_channels=int(data["out_channels"]),
            in_channels=int(data["in_channels"]),
            base_dim=int(data["base_dim"]),
            decoder_base_dim=int(data["decoder_base_dim"]),
            dim_mult=tuple(int(value) for value in data["dim_mult"]),
            patch_size=int(data["patch_size"]),
            scale_factor_spatial=int(data["scale_factor_spatial"]),
            scale_factor_temporal=int(data["scale_factor_temporal"]),
            latents_mean=tuple(float(value) for value in data["latents_mean"]),
            latents_std=tuple(float(value) for value in data["latents_std"]),
            num_res_blocks=int(data["num_res_blocks"]),
            is_residual=bool(data["is_residual"]),
        )


@dataclass(frozen=True)
class VAETensorInfo:
    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class VAEDecodeShape:
    latent_shape: tuple[int, int, int, int, int]
    raw_decoder_shape: tuple[int, int, int, int, int]
    output_video_shape: tuple[int, int, int, int, int]


class WanVAEStore:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.vae_dir = self.model_dir / "vae"
        self.config_path = self.vae_dir / "config.json"
        self.weights_path = self.vae_dir / "diffusion_pytorch_model.safetensors"
        if not self.config_path.exists():
            raise RuntimeError(f"Missing VAE config: {self.config_path}")
        if not self.weights_path.exists():
            raise RuntimeError(f"Missing VAE weights: {self.weights_path}")
        self.config = WanVAEConfig.from_dict(json.loads(self.config_path.read_text()))
        self.tensor_index = self._load_tensor_index()
        self._array_cache: dict[str, np.ndarray] = {}
        self._mlx_array_cache: dict[str, Any] = {}

    def _load_tensor_index(self) -> dict[str, VAETensorInfo]:
        return {
            name: VAETensorInfo(name, metadata.shape, metadata.dtype)
            for name, metadata in read_tensor_metadata(self.weights_path).items()
        }

    def tensor_info(self, name: str) -> VAETensorInfo:
        try:
            return self.tensor_index[name]
        except KeyError as exc:
            raise KeyError(f"VAE tensor not found: {name}") from exc

    def get_array(self, name: str) -> np.ndarray:
        self.tensor_info(name)
        if name not in self._array_cache:
            self._array_cache[name] = read_safetensor_tensor(self.weights_path, name).array.astype(np.float32, copy=False)
        return self._array_cache[name]

    def get_mlx_array(self, name: str):
        import mlx.core as mx

        self.tensor_info(name)
        if name not in self._mlx_array_cache:
            self._mlx_array_cache[name] = mx.array(self.get_array(name))
        return self._mlx_array_cache[name]

    def summary(self) -> dict[str, Any]:
        decoder_tensors = sum(1 for name in self.tensor_index if name.startswith("decoder."))
        encoder_tensors = sum(1 for name in self.tensor_index if name.startswith("encoder."))
        return {
            "class_name": "AutoencoderKLWan",
            "z_dim": self.config.z_dim,
            "out_channels": self.config.out_channels,
            "decoder_base_dim": self.config.decoder_base_dim,
            "scale_factor_spatial": self.config.scale_factor_spatial,
            "scale_factor_temporal": self.config.scale_factor_temporal,
            "latents_mean": len(self.config.latents_mean),
            "latents_std": len(self.config.latents_std),
            "tensors": len(self.tensor_index),
            "decoder_tensors": decoder_tensors,
            "encoder_tensors": encoder_tensors,
            "has_post_quant_conv": "post_quant_conv.weight" in self.tensor_index,
            "has_decoder": "decoder.conv_in.weight" in self.tensor_index and "decoder.conv_out.weight" in self.tensor_index,
        }

    def validate_decoder_structure(self) -> None:
        expected = {
            "post_quant_conv.weight": (self.config.z_dim, self.config.z_dim, 1, 1, 1),
            "post_quant_conv.bias": (self.config.z_dim,),
            "decoder.conv_in.weight": (self.config.decoder_base_dim * self.config.dim_mult[-1], self.config.z_dim, 3, 3, 3),
            "decoder.conv_in.bias": (self.config.decoder_base_dim * self.config.dim_mult[-1],),
            "decoder.conv_out.weight": (self.config.out_channels, self.config.decoder_base_dim, 3, 3, 3),
            "decoder.conv_out.bias": (self.config.out_channels,),
        }
        for name, shape in expected.items():
            actual = self.tensor_info(name)
            if actual.shape != shape:
                raise RuntimeError(f"Unexpected VAE tensor shape for {name}: got {actual.shape}, expected {shape}.")

    def denormalize_latents_numpy(self, latents: np.ndarray) -> np.ndarray:
        if latents.ndim != 5:
            raise RuntimeError(f"latents must have shape [B,C,T,H,W], got {latents.shape}.")
        if latents.shape[1] != self.config.z_dim:
            raise RuntimeError(f"Expected {self.config.z_dim} latent channels, got {latents.shape[1]}.")
        mean = np.asarray(self.config.latents_mean, dtype=np.float32).reshape(1, -1, 1, 1, 1)
        std = np.asarray(self.config.latents_std, dtype=np.float32).reshape(1, -1, 1, 1, 1)
        return latents.astype(np.float32) * std + mean

    def post_quant_conv_numpy(self, latents: np.ndarray) -> np.ndarray:
        return conv3d_numpy(
            latents,
            self.get_array("post_quant_conv.weight"),
            self.get_array("post_quant_conv.bias"),
        )

    def post_quant_conv_mlx(self, latents):
        return conv3d_mlx(
            latents,
            self.get_mlx_array("post_quant_conv.weight"),
            self.get_mlx_array("post_quant_conv.bias"),
        )

    def decoder_conv_in_numpy(self, latents: np.ndarray) -> np.ndarray:
        return causal_conv3d_numpy(
            latents,
            self.get_array("decoder.conv_in.weight"),
            self.get_array("decoder.conv_in.bias"),
            padding=(1, 1, 1),
        )

    def decoder_conv_in_mlx(self, latents):
        return causal_conv3d_mlx(
            latents,
            self.get_mlx_array("decoder.conv_in.weight"),
            self.get_mlx_array("decoder.conv_in.bias"),
            padding=(1, 1, 1),
        )

    def decode_initial_numpy(self, latents: np.ndarray) -> np.ndarray:
        raw = self.denormalize_latents_numpy(latents)
        projected = self.post_quant_conv_numpy(raw)
        return self.decoder_conv_in_numpy(projected)

    def denormalize_latents_mlx(self, latents):
        import mlx.core as mx

        if len(latents.shape) != 5:
            raise RuntimeError(f"latents must have shape [B,C,T,H,W], got {latents.shape}.")
        if int(latents.shape[1]) != self.config.z_dim:
            raise RuntimeError(f"Expected {self.config.z_dim} latent channels, got {latents.shape[1]}.")
        mean = mx.array(np.asarray(self.config.latents_mean, dtype=np.float32).reshape(1, -1, 1, 1, 1))
        std = mx.array(np.asarray(self.config.latents_std, dtype=np.float32).reshape(1, -1, 1, 1, 1))
        return latents.astype(mx.float32) * std + mean

    def decode_initial_mlx(self, latents):
        raw = self.denormalize_latents_mlx(latents)
        projected = self.post_quant_conv_mlx(raw)
        return self.decoder_conv_in_mlx(projected)

    def residual_block_numpy(self, x: np.ndarray, prefix: str) -> np.ndarray:
        shortcut_name = f"{prefix}.conv_shortcut.weight"
        if shortcut_name in self.tensor_index:
            shortcut = causal_conv3d_numpy(
                x,
                self.get_array(shortcut_name),
                self.get_array(f"{prefix}.conv_shortcut.bias"),
                padding=(0, 0, 0),
            )
        else:
            shortcut = x.astype(np.float32, copy=False)

        hidden = vae_rms_norm_numpy(x, self.get_array(f"{prefix}.norm1.gamma"))
        hidden = silu_numpy(hidden)
        hidden = causal_conv3d_numpy(
            hidden,
            self.get_array(f"{prefix}.conv1.weight"),
            self.get_array(f"{prefix}.conv1.bias"),
            padding=(1, 1, 1),
        )
        hidden = vae_rms_norm_numpy(hidden, self.get_array(f"{prefix}.norm2.gamma"))
        hidden = silu_numpy(hidden)
        hidden = causal_conv3d_numpy(
            hidden,
            self.get_array(f"{prefix}.conv2.weight"),
            self.get_array(f"{prefix}.conv2.bias"),
            padding=(1, 1, 1),
        )
        return hidden + shortcut

    def residual_block_mlx(self, x, prefix: str):
        shortcut_name = f"{prefix}.conv_shortcut.weight"
        if shortcut_name in self.tensor_index:
            shortcut = causal_conv3d_mlx(
                x,
                self.get_mlx_array(shortcut_name),
                self.get_mlx_array(f"{prefix}.conv_shortcut.bias"),
                padding=(0, 0, 0),
            )
        else:
            import mlx.core as mx

            shortcut = x.astype(mx.float32)

        hidden = vae_rms_norm_mlx(x, self.get_mlx_array(f"{prefix}.norm1.gamma"))
        hidden = silu_mlx(hidden)
        hidden = causal_conv3d_mlx(
            hidden,
            self.get_mlx_array(f"{prefix}.conv1.weight"),
            self.get_mlx_array(f"{prefix}.conv1.bias"),
            padding=(1, 1, 1),
        )
        hidden = vae_rms_norm_mlx(hidden, self.get_mlx_array(f"{prefix}.norm2.gamma"))
        hidden = silu_mlx(hidden)
        hidden = causal_conv3d_mlx(
            hidden,
            self.get_mlx_array(f"{prefix}.conv2.weight"),
            self.get_mlx_array(f"{prefix}.conv2.bias"),
            padding=(1, 1, 1),
        )
        return hidden + shortcut

    def decoder_mid_resnet_numpy(self, x: np.ndarray, index: int = 0) -> np.ndarray:
        return self.residual_block_numpy(x, f"decoder.mid_block.resnets.{index}")

    def decoder_mid_resnet_mlx(self, x, index: int = 0):
        return self.residual_block_mlx(x, f"decoder.mid_block.resnets.{index}")

    def attention_block_numpy(self, x: np.ndarray, prefix: str) -> np.ndarray:
        if x.ndim != 5:
            raise RuntimeError(f"attention input must have shape [B,C,T,H,W], got {x.shape}.")
        identity = x.astype(np.float32, copy=False)
        batch, channels, frames, height, width = (int(dim) for dim in x.shape)
        hidden = x.transpose(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        hidden = vae_rms_norm_2d_numpy(hidden, self.get_array(f"{prefix}.norm.gamma"))
        qkv = conv2d_numpy(
            hidden,
            self.get_array(f"{prefix}.to_qkv.weight"),
            self.get_array(f"{prefix}.to_qkv.bias"),
        )
        tokens = height * width
        qkv = qkv.reshape(batch * frames, 3, channels, tokens).transpose(0, 3, 1, 2)
        q = qkv[:, :, 0, :]
        k = qkv[:, :, 1, :]
        v = qkv[:, :, 2, :]
        scores = np.einsum("bnc,bmc->bnm", q, k) * (channels**-0.5)
        probs = softmax_numpy(scores, axis=-1)
        attended = np.einsum("bnm,bmc->bnc", probs, v)
        hidden = attended.transpose(0, 2, 1).reshape(batch * frames, channels, height, width)
        hidden = conv2d_numpy(
            hidden,
            self.get_array(f"{prefix}.proj.weight"),
            self.get_array(f"{prefix}.proj.bias"),
        )
        hidden = hidden.reshape(batch, frames, channels, height, width).transpose(0, 2, 1, 3, 4)
        return hidden + identity

    def attention_block_mlx(self, x, prefix: str):
        import mlx.core as mx

        if len(x.shape) != 5:
            raise RuntimeError(f"attention input must have shape [B,C,T,H,W], got {x.shape}.")
        identity = x.astype(mx.float32)
        batch, channels, frames, height, width = (int(dim) for dim in x.shape)
        hidden = x.transpose(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        hidden = vae_rms_norm_2d_mlx(hidden, self.get_mlx_array(f"{prefix}.norm.gamma"))
        qkv = conv2d_mlx(
            hidden,
            self.get_mlx_array(f"{prefix}.to_qkv.weight"),
            self.get_mlx_array(f"{prefix}.to_qkv.bias"),
        )
        tokens = height * width
        qkv = qkv.reshape(batch * frames, 3, channels, tokens).transpose(0, 3, 1, 2)
        q = qkv[:, :, 0, :]
        k = qkv[:, :, 1, :]
        v = qkv[:, :, 2, :]
        scores = mx.einsum("bnc,bmc->bnm", q, k) * (channels**-0.5)
        probs = mx.softmax(scores, axis=-1)
        attended = mx.einsum("bnm,bmc->bnc", probs, v)
        hidden = attended.transpose(0, 2, 1).reshape(batch * frames, channels, height, width)
        hidden = conv2d_mlx(
            hidden,
            self.get_mlx_array(f"{prefix}.proj.weight"),
            self.get_mlx_array(f"{prefix}.proj.bias"),
        )
        hidden = hidden.reshape(batch, frames, channels, height, width).transpose(0, 2, 1, 3, 4)
        return hidden + identity

    def decoder_mid_attention_numpy(self, x: np.ndarray, index: int = 0) -> np.ndarray:
        return self.attention_block_numpy(x, f"decoder.mid_block.attentions.{index}")

    def decoder_mid_attention_mlx(self, x, index: int = 0):
        return self.attention_block_mlx(x, f"decoder.mid_block.attentions.{index}")

    def decoder_mid_block_numpy(self, x: np.ndarray) -> np.ndarray:
        hidden = self.decoder_mid_resnet_numpy(x, 0)
        hidden = self.decoder_mid_attention_numpy(hidden, 0)
        return self.decoder_mid_resnet_numpy(hidden, 1)

    def decoder_mid_block_mlx(self, x):
        hidden = self.decoder_mid_resnet_mlx(x, 0)
        hidden = self.decoder_mid_attention_mlx(hidden, 0)
        return self.decoder_mid_resnet_mlx(hidden, 1)

    def upsample2d_numpy(self, x: np.ndarray, prefix: str) -> np.ndarray:
        batch, channels, frames, height, width = (int(dim) for dim in x.shape)
        hidden = nearest_2d_upsample_numpy(x)
        hidden = hidden.transpose(0, 2, 1, 3, 4).reshape(batch * frames, channels, height * 2, width * 2)
        hidden = conv2d_numpy(
            hidden,
            self.get_array(f"{prefix}.resample.1.weight"),
            self.get_array(f"{prefix}.resample.1.bias"),
            padding=(1, 1),
        )
        out_channels = int(hidden.shape[1])
        return hidden.reshape(batch, frames, out_channels, height * 2, width * 2).transpose(0, 2, 1, 3, 4)

    def upsample2d_mlx(self, x, prefix: str):
        batch, channels, frames, height, width = (int(dim) for dim in x.shape)
        hidden = nearest_2d_upsample_mlx(x)
        hidden = hidden.transpose(0, 2, 1, 3, 4).reshape(batch * frames, channels, height * 2, width * 2)
        hidden = conv2d_mlx(
            hidden,
            self.get_mlx_array(f"{prefix}.resample.1.weight"),
            self.get_mlx_array(f"{prefix}.resample.1.bias"),
            padding=(1, 1),
        )
        out_channels = int(hidden.shape[1])
        return hidden.reshape(batch, frames, out_channels, height * 2, width * 2).transpose(0, 2, 1, 3, 4)

    def upsample3d_numpy(self, x: np.ndarray, prefix: str, *, first_chunk: bool = False) -> np.ndarray:
        if first_chunk:
            return self.upsample2d_numpy(x, prefix)
        batch, channels, frames, height, width = (int(dim) for dim in x.shape)
        hidden = causal_conv3d_numpy(
            x,
            self.get_array(f"{prefix}.time_conv.weight"),
            self.get_array(f"{prefix}.time_conv.bias"),
            padding=(1, 0, 0),
        )
        hidden = hidden.reshape(batch, 2, channels, frames, height, width)
        hidden = np.stack((hidden[:, 0], hidden[:, 1]), axis=3)
        hidden = hidden.reshape(batch, channels, frames * 2, height, width)
        return self.upsample2d_numpy(hidden, prefix)

    def upsample3d_mlx(self, x, prefix: str, *, first_chunk: bool = False):
        import mlx.core as mx

        if first_chunk:
            return self.upsample2d_mlx(x, prefix)
        batch, channels, frames, height, width = (int(dim) for dim in x.shape)
        hidden = causal_conv3d_mlx(
            x,
            self.get_mlx_array(f"{prefix}.time_conv.weight"),
            self.get_mlx_array(f"{prefix}.time_conv.bias"),
            padding=(1, 0, 0),
        )
        hidden = hidden.reshape(batch, 2, channels, frames, height, width)
        hidden = mx.stack((hidden[:, 0], hidden[:, 1]), axis=3)
        hidden = hidden.reshape(batch, channels, frames * 2, height, width)
        return self.upsample2d_mlx(hidden, prefix)

    def upsample_numpy(self, x: np.ndarray, block_idx: int, *, first_chunk: bool = False) -> np.ndarray:
        prefix = f"decoder.up_blocks.{block_idx}.upsampler"
        if f"{prefix}.time_conv.weight" in self.tensor_index:
            return self.upsample3d_numpy(x, prefix, first_chunk=first_chunk)
        return self.upsample2d_numpy(x, prefix)

    def upsample_mlx(self, x, block_idx: int, *, first_chunk: bool = False):
        prefix = f"decoder.up_blocks.{block_idx}.upsampler"
        if f"{prefix}.time_conv.weight" in self.tensor_index:
            return self.upsample3d_mlx(x, prefix, first_chunk=first_chunk)
        return self.upsample2d_mlx(x, prefix)

    def dup_up3d_numpy(
        self,
        x: np.ndarray,
        *,
        out_channels: int,
        factor_t: int,
        factor_s: int = 2,
        first_chunk: bool = False,
    ) -> np.ndarray:
        batch, in_channels, frames, height, width = (int(dim) for dim in x.shape)
        factor = factor_t * factor_s * factor_s
        if out_channels * factor % in_channels != 0:
            raise RuntimeError(
                f"Cannot DupUp3D from {in_channels} channels to {out_channels} with factor {factor}."
            )
        repeats = out_channels * factor // in_channels
        hidden = np.repeat(x.astype(np.float32, copy=False), repeats, axis=1)
        hidden = hidden.reshape(batch, out_channels, factor_t, factor_s, factor_s, frames, height, width)
        hidden = hidden.transpose(0, 1, 5, 2, 6, 3, 7, 4)
        hidden = hidden.reshape(batch, out_channels, frames * factor_t, height * factor_s, width * factor_s)
        if first_chunk:
            hidden = hidden[:, :, factor_t - 1 :, :, :]
        return hidden

    def dup_up3d_mlx(
        self,
        x,
        *,
        out_channels: int,
        factor_t: int,
        factor_s: int = 2,
        first_chunk: bool = False,
    ):
        import mlx.core as mx

        batch, in_channels, frames, height, width = (int(dim) for dim in x.shape)
        factor = factor_t * factor_s * factor_s
        if out_channels * factor % in_channels != 0:
            raise RuntimeError(
                f"Cannot DupUp3D from {in_channels} channels to {out_channels} with factor {factor}."
            )
        repeats = out_channels * factor // in_channels
        hidden = mx.repeat(x.astype(mx.float32), repeats, axis=1)
        hidden = hidden.reshape(batch, out_channels, factor_t, factor_s, factor_s, frames, height, width)
        hidden = hidden.transpose(0, 1, 5, 2, 6, 3, 7, 4)
        hidden = hidden.reshape(batch, out_channels, frames * factor_t, height * factor_s, width * factor_s)
        if first_chunk:
            hidden = hidden[:, :, factor_t - 1 :, :, :]
        return hidden

    def residual_up_block_numpy(self, x: np.ndarray, block_idx: int, *, first_chunk: bool = False) -> np.ndarray:
        prefix = f"decoder.up_blocks.{block_idx}"
        shortcut = x.astype(np.float32, copy=True)
        hidden = x
        for resnet_idx in range(self.config.num_res_blocks + 1):
            hidden = self.residual_block_numpy(hidden, f"{prefix}.resnets.{resnet_idx}")
        upsampler_prefix = f"{prefix}.upsampler"
        if f"{upsampler_prefix}.resample.1.weight" not in self.tensor_index:
            return hidden
        hidden = self.upsample_numpy(hidden, block_idx, first_chunk=first_chunk)
        out_channels = int(hidden.shape[1])
        factor_t = 2 if f"{upsampler_prefix}.time_conv.weight" in self.tensor_index else 1
        return hidden + self.dup_up3d_numpy(
            shortcut,
            out_channels=out_channels,
            factor_t=factor_t,
            factor_s=2,
            first_chunk=first_chunk,
        )

    def residual_up_block_mlx(self, x, block_idx: int, *, first_chunk: bool = False):
        import mlx.core as mx

        prefix = f"decoder.up_blocks.{block_idx}"
        shortcut = x.astype(mx.float32)
        hidden = x
        for resnet_idx in range(self.config.num_res_blocks + 1):
            hidden = self.residual_block_mlx(hidden, f"{prefix}.resnets.{resnet_idx}")
        upsampler_prefix = f"{prefix}.upsampler"
        if f"{upsampler_prefix}.resample.1.weight" not in self.tensor_index:
            return hidden
        hidden = self.upsample_mlx(hidden, block_idx, first_chunk=first_chunk)
        out_channels = int(hidden.shape[1])
        factor_t = 2 if f"{upsampler_prefix}.time_conv.weight" in self.tensor_index else 1
        return hidden + self.dup_up3d_mlx(
            shortcut,
            out_channels=out_channels,
            factor_t=factor_t,
            factor_s=2,
            first_chunk=first_chunk,
        )

    def decoder_output_head_numpy(self, x: np.ndarray) -> np.ndarray:
        hidden = vae_rms_norm_numpy(x, self.get_array("decoder.norm_out.gamma"))
        hidden = silu_numpy(hidden)
        return causal_conv3d_numpy(
            hidden,
            self.get_array("decoder.conv_out.weight"),
            self.get_array("decoder.conv_out.bias"),
            padding=(1, 1, 1),
        )

    def decoder_output_head_mlx(self, x):
        hidden = vae_rms_norm_mlx(x, self.get_mlx_array("decoder.norm_out.gamma"))
        hidden = silu_mlx(hidden)
        return causal_conv3d_mlx(
            hidden,
            self.get_mlx_array("decoder.conv_out.weight"),
            self.get_mlx_array("decoder.conv_out.bias"),
            padding=(1, 1, 1),
        )

    def unpatchify_output_numpy(self, x: np.ndarray) -> np.ndarray:
        return unpatchify_video_numpy(x, self.config.patch_size)

    def unpatchify_output_mlx(self, x):
        return unpatchify_video_mlx(x, self.config.patch_size)

    def postprocess_image_numpy(self, video: np.ndarray, *, batch_index: int = 0, frame_index: int = 0) -> np.ndarray:
        return vae_video_frame_to_uint8_numpy(video, batch_index=batch_index, frame_index=frame_index)

    def postprocess_image_mlx(self, video, *, batch_index: int = 0, frame_index: int = 0):
        return vae_video_frame_to_uint8_mlx(video, batch_index=batch_index, frame_index=frame_index)

    def decode_partial_numpy(self, latents: np.ndarray, *, up_blocks: int = 0, first_chunk: bool = True) -> np.ndarray:
        if up_blocks < 0 or up_blocks > len(self.config.dim_mult):
            raise ValueError(f"up_blocks out of range: {up_blocks}")
        hidden = self.decode_initial_numpy(latents)
        hidden = self.decoder_mid_block_numpy(hidden)
        for block_idx in range(up_blocks):
            hidden = self.residual_up_block_numpy(hidden, block_idx, first_chunk=first_chunk)
        return hidden

    def decode_partial_mlx(self, latents, *, up_blocks: int = 0, first_chunk: bool = True):
        if up_blocks < 0 or up_blocks > len(self.config.dim_mult):
            raise ValueError(f"up_blocks out of range: {up_blocks}")
        hidden = self.decode_initial_mlx(latents)
        hidden = self.decoder_mid_block_mlx(hidden)
        for block_idx in range(up_blocks):
            hidden = self.residual_up_block_mlx(hidden, block_idx, first_chunk=first_chunk)
        return hidden

    def decode_numpy(self, latents: np.ndarray, *, unpatchify: bool = True) -> np.ndarray:
        hidden = self.decode_partial_numpy(latents, up_blocks=len(self.config.dim_mult), first_chunk=True)
        raw = self.decoder_output_head_numpy(hidden)
        return self.unpatchify_output_numpy(raw) if unpatchify else raw

    def decode_mlx(self, latents, *, unpatchify: bool = True):
        hidden = self.decode_partial_mlx(latents, up_blocks=len(self.config.dim_mult), first_chunk=True)
        raw = self.decoder_output_head_mlx(hidden)
        return self.unpatchify_output_mlx(raw) if unpatchify else raw

    def decode_shape(self, latents: np.ndarray) -> VAEDecodeShape:
        if latents.ndim != 5:
            raise RuntimeError(f"latents must have shape [B,C,T,H,W], got {latents.shape}.")
        batch, channels, frames, height, width = (int(dim) for dim in latents.shape)
        if channels != self.config.z_dim:
            raise RuntimeError(f"Expected {self.config.z_dim} latent channels, got {channels}.")
        raw_height = height * (self.config.scale_factor_spatial // self.config.patch_size)
        raw_width = width * (self.config.scale_factor_spatial // self.config.patch_size)
        output_channels = self.config.out_channels // (self.config.patch_size * self.config.patch_size)
        output_frames = frames
        output_height = raw_height * self.config.patch_size
        output_width = raw_width * self.config.patch_size
        return VAEDecodeShape(
            latent_shape=(batch, channels, frames, height, width),
            raw_decoder_shape=(batch, self.config.out_channels, frames, raw_height, raw_width),
            output_video_shape=(batch, output_channels, output_frames, output_height, output_width),
        )


def conv3d_numpy(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    padding: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    if x.ndim != 5:
        raise RuntimeError(f"x must have shape [B,C,T,H,W], got {x.shape}.")
    if weight.ndim != 5:
        raise RuntimeError(f"weight must have shape [O,C,KT,KH,KW], got {weight.shape}.")
    pad_t, pad_h, pad_w = padding
    if pad_t or pad_h or pad_w:
        x = np.pad(x, ((0, 0), (0, 0), (pad_t, pad_t), (pad_h, pad_h), (pad_w, pad_w)))
    batch, channels, time, height, width = (int(dim) for dim in x.shape)
    out_channels, in_channels, kernel_t, kernel_h, kernel_w = (int(dim) for dim in weight.shape)
    if channels != in_channels:
        raise RuntimeError(f"conv3d input channel mismatch: x={channels}, weight={in_channels}.")
    out_t = time - kernel_t + 1
    out_h = height - kernel_h + 1
    out_w = width - kernel_w + 1
    if out_t < 1 or out_h < 1 or out_w < 1:
        raise RuntimeError(f"conv3d kernel {weight.shape[2:]} is larger than input {x.shape[2:]}.")
    y = np.zeros((batch, out_channels, out_t, out_h, out_w), dtype=np.float32)
    values = x.astype(np.float32, copy=False)
    weights = weight.astype(np.float32, copy=False)
    for kt in range(kernel_t):
        for kh in range(kernel_h):
            for kw in range(kernel_w):
                window = values[:, :, kt : kt + out_t, kh : kh + out_h, kw : kw + out_w]
                y += np.einsum("bcthw,oc->bothw", window, weights[:, :, kt, kh, kw])
    if bias is not None:
        y += bias.astype(np.float32).reshape(1, -1, 1, 1, 1)
    return y


def conv3d_mlx(
    x,
    weight,
    bias=None,
    *,
    padding: tuple[int, int, int] = (0, 0, 0),
):
    import mlx.core as mx

    if len(x.shape) != 5:
        raise RuntimeError(f"x must have shape [B,C,T,H,W], got {x.shape}.")
    if len(weight.shape) != 5:
        raise RuntimeError(f"weight must have shape [O,C,KT,KH,KW], got {weight.shape}.")
    values = x.astype(mx.float32).transpose(0, 2, 3, 4, 1)
    weights = weight.astype(mx.float32).transpose(0, 2, 3, 4, 1)
    y = mx.conv3d(values, weights, padding=padding)
    y = y.transpose(0, 4, 1, 2, 3)
    if bias is not None:
        y = y + bias.astype(mx.float32).reshape(1, -1, 1, 1, 1)
    return y


def nearest_2d_upsample_numpy(x: np.ndarray, scale: int = 2) -> np.ndarray:
    if x.ndim != 5:
        raise RuntimeError(f"upsample input must have shape [B,C,T,H,W], got {x.shape}.")
    return np.repeat(np.repeat(x, scale, axis=3), scale, axis=4)


def nearest_2d_upsample_mlx(x, scale: int = 2):
    import mlx.core as mx

    if len(x.shape) != 5:
        raise RuntimeError(f"upsample input must have shape [B,C,T,H,W], got {x.shape}.")
    return mx.repeat(mx.repeat(x, scale, axis=3), scale, axis=4)


def unpatchify_video_numpy(x: np.ndarray, patch_size: int) -> np.ndarray:
    if patch_size == 1:
        return x
    if x.ndim != 5:
        raise RuntimeError(f"VAE unpatchify expects [B,C,T,H,W], got {x.shape}.")
    batch, channels_patched, frames, height, width = (int(dim) for dim in x.shape)
    factor = patch_size * patch_size
    if channels_patched % factor != 0:
        raise RuntimeError(f"Patched channels {channels_patched} are not divisible by patch factor {factor}.")
    channels = channels_patched // factor
    values = x.reshape(batch, channels, patch_size, patch_size, frames, height, width)
    values = values.transpose(0, 1, 4, 5, 3, 6, 2)
    return values.reshape(batch, channels, frames, height * patch_size, width * patch_size)


def unpatchify_video_mlx(x, patch_size: int):
    if patch_size == 1:
        return x
    if len(x.shape) != 5:
        raise RuntimeError(f"VAE unpatchify expects [B,C,T,H,W], got {x.shape}.")
    batch, channels_patched, frames, height, width = (int(dim) for dim in x.shape)
    factor = patch_size * patch_size
    if channels_patched % factor != 0:
        raise RuntimeError(f"Patched channels {channels_patched} are not divisible by patch factor {factor}.")
    channels = channels_patched // factor
    values = x.reshape(batch, channels, patch_size, patch_size, frames, height, width)
    values = values.transpose(0, 1, 4, 5, 3, 6, 2)
    return values.reshape(batch, channels, frames, height * patch_size, width * patch_size)


def vae_video_frame_to_uint8_numpy(video: np.ndarray, *, batch_index: int = 0, frame_index: int = 0) -> np.ndarray:
    if video.ndim != 5:
        raise RuntimeError(f"VAE postprocess expects [B,3,T,H,W], got {video.shape}.")
    batch, channels, frames, height, width = (int(dim) for dim in video.shape)
    if channels != 3:
        raise RuntimeError(f"VAE postprocess expects 3 RGB channels, got {channels}.")
    if batch_index < 0 or batch_index >= batch:
        raise IndexError(f"batch_index out of range: {batch_index}")
    if frame_index < 0 or frame_index >= frames:
        raise IndexError(f"frame_index out of range: {frame_index}")
    frame = video[batch_index, :, frame_index].astype(np.float32, copy=False)
    frame = np.clip(frame * 0.5 + 0.5, 0.0, 1.0)
    return np.rint(frame.transpose(1, 2, 0) * 255.0).astype(np.uint8)


def save_vae_image_numpy(
    video: np.ndarray,
    output_path: str | Path,
    *,
    batch_index: int = 0,
    frame_index: int = 0,
) -> str:
    from PIL import Image

    image = vae_video_frame_to_uint8_numpy(video, batch_index=batch_index, frame_index=frame_index)
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(output)
    return str(output)


def vae_video_frame_to_uint8_mlx(video, *, batch_index: int = 0, frame_index: int = 0):
    import mlx.core as mx

    if len(video.shape) != 5:
        raise RuntimeError(f"VAE postprocess expects [B,3,T,H,W], got {video.shape}.")
    batch, channels, frames, height, width = (int(dim) for dim in video.shape)
    if channels != 3:
        raise RuntimeError(f"VAE postprocess expects 3 RGB channels, got {channels}.")
    if batch_index < 0 or batch_index >= batch:
        raise IndexError(f"batch_index out of range: {batch_index}")
    if frame_index < 0 or frame_index >= frames:
        raise IndexError(f"frame_index out of range: {frame_index}")
    frame = video[batch_index, :, frame_index].astype(mx.float32)
    frame = mx.clip(frame * 0.5 + 0.5, 0.0, 1.0)
    return mx.round(frame.transpose(1, 2, 0) * 255.0).astype(mx.uint8)


def save_vae_image_mlx(
    video,
    output_path: str | Path,
    *,
    batch_index: int = 0,
    frame_index: int = 0,
) -> str:
    import mlx.core as mx
    from PIL import Image

    image = vae_video_frame_to_uint8_mlx(video, batch_index=batch_index, frame_index=frame_index)
    mx.eval(image)
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.array(image), mode="RGB").save(output)
    return str(output)


def vae_rms_norm_numpy(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if x.ndim != 5:
        raise RuntimeError(f"VAE RMS norm expects [B,C,T,H,W], got {x.shape}.")
    values = x.astype(np.float32, copy=False)
    denom = np.sqrt(np.sum(values * values, axis=1, keepdims=True) + eps)
    scale = np.sqrt(values.shape[1])
    return values / denom * scale * gamma.astype(np.float32).reshape(1, -1, 1, 1, 1)


def vae_rms_norm_mlx(x, gamma, eps: float = 1e-12):
    import mlx.core as mx

    if len(x.shape) != 5:
        raise RuntimeError(f"VAE RMS norm expects [B,C,T,H,W], got {x.shape}.")
    values = x.astype(mx.float32)
    denom = mx.sqrt(mx.sum(values * values, axis=1, keepdims=True) + eps)
    scale = float(values.shape[1]) ** 0.5
    return values / denom * scale * gamma.astype(mx.float32).reshape(1, -1, 1, 1, 1)


def vae_rms_norm_2d_numpy(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if x.ndim != 4:
        raise RuntimeError(f"VAE 2D RMS norm expects [B,C,H,W], got {x.shape}.")
    values = x.astype(np.float32, copy=False)
    denom = np.sqrt(np.sum(values * values, axis=1, keepdims=True) + eps)
    scale = np.sqrt(values.shape[1])
    return values / denom * scale * gamma.astype(np.float32).reshape(1, -1, 1, 1)


def vae_rms_norm_2d_mlx(x, gamma, eps: float = 1e-12):
    import mlx.core as mx

    if len(x.shape) != 4:
        raise RuntimeError(f"VAE 2D RMS norm expects [B,C,H,W], got {x.shape}.")
    values = x.astype(mx.float32)
    denom = mx.sqrt(mx.sum(values * values, axis=1, keepdims=True) + eps)
    scale = float(values.shape[1]) ** 0.5
    return values / denom * scale * gamma.astype(mx.float32).reshape(1, -1, 1, 1)


def conv2d_numpy(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    padding: tuple[int, int] = (0, 0),
) -> np.ndarray:
    if x.ndim != 4:
        raise RuntimeError(f"x must have shape [B,C,H,W], got {x.shape}.")
    if weight.ndim != 4:
        raise RuntimeError(f"weight must have shape [O,C,KH,KW], got {weight.shape}.")
    pad_h, pad_w = padding
    if pad_h or pad_w:
        x = np.pad(x, ((0, 0), (0, 0), (pad_h, pad_h), (pad_w, pad_w)))
    batch, channels, height, width = (int(dim) for dim in x.shape)
    out_channels, in_channels, kernel_h, kernel_w = (int(dim) for dim in weight.shape)
    if channels != in_channels:
        raise RuntimeError(f"conv2d input channel mismatch: x={channels}, weight={in_channels}.")
    out_h = height - kernel_h + 1
    out_w = width - kernel_w + 1
    if out_h < 1 or out_w < 1:
        raise RuntimeError(f"conv2d kernel {weight.shape[2:]} is larger than input {x.shape[2:]}.")
    y = np.zeros((batch, out_channels, out_h, out_w), dtype=np.float32)
    values = x.astype(np.float32, copy=False)
    weights = weight.astype(np.float32, copy=False)
    for kh in range(kernel_h):
        for kw in range(kernel_w):
            window = values[:, :, kh : kh + out_h, kw : kw + out_w]
            y += np.einsum("bchw,oc->bohw", window, weights[:, :, kh, kw])
    if bias is not None:
        y += bias.astype(np.float32).reshape(1, -1, 1, 1)
    return y


def conv2d_mlx(
    x,
    weight,
    bias=None,
    *,
    padding: tuple[int, int] = (0, 0),
):
    import mlx.core as mx

    if len(x.shape) != 4:
        raise RuntimeError(f"x must have shape [B,C,H,W], got {x.shape}.")
    if len(weight.shape) != 4:
        raise RuntimeError(f"weight must have shape [O,C,KH,KW], got {weight.shape}.")
    values = x.astype(mx.float32).transpose(0, 2, 3, 1)
    weights = weight.astype(mx.float32).transpose(0, 2, 3, 1)
    y = mx.conv2d(values, weights, padding=padding)
    y = y.transpose(0, 3, 1, 2)
    if bias is not None:
        y = y + bias.astype(mx.float32).reshape(1, -1, 1, 1)
    return y


def causal_conv3d_numpy(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    padding: tuple[int, int, int],
) -> np.ndarray:
    pad_t, pad_h, pad_w = padding
    padded = np.pad(x, ((0, 0), (0, 0), (2 * pad_t, 0), (pad_h, pad_h), (pad_w, pad_w)))
    return conv3d_numpy(padded, weight, bias)


def causal_conv3d_mlx(
    x,
    weight,
    bias=None,
    *,
    padding: tuple[int, int, int],
):
    import mlx.core as mx

    pad_t, pad_h, pad_w = padding
    padded = mx.pad(x, ((0, 0), (0, 0), (2 * pad_t, 0), (pad_h, pad_h), (pad_w, pad_w)))
    return conv3d_mlx(padded, weight, bias)


def silu_mlx(x):
    import mlx.core as mx

    values = x.astype(mx.float32)
    return values * mx.sigmoid(values)
