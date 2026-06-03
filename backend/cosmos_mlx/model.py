from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .layers import (
    AttentionProjections,
    Cosmos3DecoderLayer,
    Cosmos3LayerBlocks,
    Cosmos3TopLevelBlocks,
    mrope_cos_sin_numpy,
    silu_numpy,
)
from .q8_loader import Q8TensorStore


@dataclass(frozen=True)
class Cosmos3T2IConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    latent_channel: int
    latent_patch_size: int
    patch_latent_dim: int
    rope_theta: float
    rope_axes_dim: tuple[int, int, int]
    timestep_scale: float
    temporal_modality_margin: int
    latent_downsample_factor: int
    temporal_compression_factor: int
    rms_norm_eps: float

    @classmethod
    def from_model_config(cls, config: dict) -> "Cosmos3T2IConfig":
        text = config["text_config"]
        model_config = config["model"]["config"]
        diffusion = model_config["diffusion_expert_config"]
        tokenizer = model_config["tokenizer"]
        latent_patch_size = int(diffusion["patch_spatial"])
        latent_channel = int(model_config["state_ch"])
        rope_scaling = text.get("rope_scaling") or {}
        rope_axes_dim = tuple(int(value) for value in rope_scaling.get("mrope_section", [24, 20, 20]))
        if len(rope_axes_dim) != 3:
            raise RuntimeError(f"Expected three mRoPE axes, got {rope_axes_dim}.")
        return cls(
            hidden_size=int(text["hidden_size"]),
            intermediate_size=int(text["intermediate_size"]),
            num_hidden_layers=int(text["num_hidden_layers"]),
            num_attention_heads=int(text["num_attention_heads"]),
            num_key_value_heads=int(text["num_key_value_heads"]),
            head_dim=int(text["head_dim"]),
            vocab_size=int(text["vocab_size"]),
            latent_channel=latent_channel,
            latent_patch_size=latent_patch_size,
            patch_latent_dim=latent_channel * latent_patch_size * latent_patch_size,
            rope_theta=float(text["rope_theta"]),
            rope_axes_dim=rope_axes_dim,
            timestep_scale=float(model_config.get("timestep_scale", 0.001)),
            temporal_modality_margin=int(diffusion["unified_3d_mrope_temporal_modality_margin"]),
            latent_downsample_factor=int(model_config["latent_downsample_factor"]),
            temporal_compression_factor=int(tokenizer["temporal_compression_factor"]),
            rms_norm_eps=float(text["rms_norm_eps"]),
        )

    @classmethod
    def from_transformer_config(cls, config: dict) -> "Cosmos3T2IConfig":
        return cls.from_model_config(config)


@dataclass(frozen=True)
class TransformerForwardResult:
    und_hidden: np.ndarray
    gen_hidden: np.ndarray
    pred_patch_tokens: np.ndarray
    layers_run: int
    timestep: float


@dataclass(frozen=True)
class TextLayerContextMlx:
    key: Any
    value: Any


@dataclass(frozen=True)
class TextContextMlx:
    layer_contexts: tuple[TextLayerContextMlx, ...]
    und_len: int
    layers_run: int


class Cosmos3T2IModel:
    """Image-only Cosmos3 transformer wrapper for Q8 weights.

    The explicit NumPy/MLX helper methods mirror the Diffusers
    Cosmos3OmniTransformer path for num_frames=1 and enable_sound=False.
    ``__call__`` is still disabled so callers cannot mistake probe-level pieces
    for a production generator.
    """

    def __init__(self, config: Cosmos3T2IConfig, weights: Q8TensorStore | None = None):
        self.config = config
        self.weights = weights
        self._token_embedding_mlx_cache: dict[tuple[int, ...], object] = {}
        self._rotary_mlx_cache: dict[tuple[tuple[int, ...], str, bytes], tuple[object, object]] = {}

    @classmethod
    def from_q8_model_dir(cls, model_dir: str | Path) -> "Cosmos3T2IModel":
        weights = Q8TensorStore(model_dir)
        return cls(Cosmos3T2IConfig.from_model_config(weights.manifest["model_config"]), weights)

    def __call__(self, *args, **kwargs):
        raise NotImplementedError("Use the explicit forward_text_vision_* methods or the gated generate pipeline.")

    def layer_blocks(self, layer_idx: int) -> Cosmos3LayerBlocks:
        if layer_idx < 0 or layer_idx >= self.config.num_hidden_layers:
            raise ValueError(f"layer_idx out of range: {layer_idx}")
        return Cosmos3LayerBlocks(layer_idx=layer_idx, rms_norm_eps=self.config.rms_norm_eps)

    def attention_projections(self, layer_idx: int, path: str = "gen") -> AttentionProjections:
        if layer_idx < 0 or layer_idx >= self.config.num_hidden_layers:
            raise ValueError(f"layer_idx out of range: {layer_idx}")
        if path not in {"und", "gen"}:
            raise ValueError(f"path must be 'und' or 'gen', got {path!r}")
        return AttentionProjections(
            layer_idx=layer_idx,
            path=path,
            num_attention_heads=self.config.num_attention_heads,
            num_key_value_heads=self.config.num_key_value_heads,
            head_dim=self.config.head_dim,
            rms_norm_eps=self.config.rms_norm_eps,
        )

    def decoder_layer(self, layer_idx: int) -> Cosmos3DecoderLayer:
        if layer_idx < 0 or layer_idx >= self.config.num_hidden_layers:
            raise ValueError(f"layer_idx out of range: {layer_idx}")
        return Cosmos3DecoderLayer(
            layer_idx=layer_idx,
            num_attention_heads=self.config.num_attention_heads,
            num_key_value_heads=self.config.num_key_value_heads,
            head_dim=self.config.head_dim,
            rms_norm_eps=self.config.rms_norm_eps,
        )

    def decoder_layer_numpy(
        self,
        layer_idx: int,
        und_seq: np.ndarray,
        gen_seq: np.ndarray,
        *,
        rotary_und: tuple[np.ndarray, np.ndarray],
        rotary_gen: tuple[np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        return self.decoder_layer(layer_idx).forward_numpy(
            self.weights,
            und_seq,
            gen_seq,
            rotary_und=rotary_und,
            rotary_gen=rotary_gen,
        )

    def decoder_layer_mlx(
        self,
        layer_idx: int,
        und_seq,
        gen_seq,
        *,
        rotary_und: tuple,
        rotary_gen: tuple,
    ):
        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        return self.decoder_layer(layer_idx).forward_mlx(
            self.weights,
            und_seq,
            gen_seq,
            rotary_und=rotary_und,
            rotary_gen=rotary_gen,
        )

    def token_embeddings_numpy(self, input_ids: list[int] | np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        return self.weights.get_rows("embed_tokens.weight", ids).astype(np.float32)[None, :, :]

    def token_embeddings_mlx(self, input_ids: list[int] | np.ndarray):
        import mlx.core as mx

        ids = tuple(int(value) for value in np.asarray(input_ids, dtype=np.int64).reshape(-1))
        if ids not in self._token_embedding_mlx_cache:
            self._token_embedding_mlx_cache[ids] = mx.array(self.token_embeddings_numpy(np.asarray(ids, dtype=np.int64)))
        return self._token_embedding_mlx_cache[ids]

    def rotary_embeddings_numpy(self, position_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return mrope_cos_sin_numpy(
            position_ids,
            head_dim=self.config.head_dim,
            rope_theta=self.config.rope_theta,
            rope_axes_dim=self.config.rope_axes_dim,
        )

    def rotary_embeddings_mlx(self, position_ids: np.ndarray):
        import mlx.core as mx

        positions = np.ascontiguousarray(position_ids)
        key = (tuple(int(dim) for dim in positions.shape), str(positions.dtype), positions.tobytes())
        if key not in self._rotary_mlx_cache:
            cos, sin = self.rotary_embeddings_numpy(positions)
            self._rotary_mlx_cache[key] = (mx.array(cos), mx.array(sin))
        return self._rotary_mlx_cache[key]

    def gen_attention_projection_shapes_numpy(
        self,
        layer_idx: int,
        x: np.ndarray,
        rotary: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[tuple[int, ...], ...]:
        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        q, k, v = self.attention_projections(layer_idx, "gen").project_qkv_numpy(self.weights, x, rotary=rotary)
        return q.shape, k.shape, v.shape

    def gen_mlp_numpy(self, layer_idx: int, x: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        return self.layer_blocks(layer_idx).gen_mlp.forward_numpy(self.weights, x)

    def forward_text_vision_numpy(
        self,
        *,
        input_ids: list[int] | np.ndarray,
        patch_tokens: np.ndarray,
        position_ids: np.ndarray,
        timestep: float,
        layer_start: int = 0,
        layer_count: int | None = None,
    ) -> TransformerForwardResult:
        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        if patch_tokens.ndim != 3:
            raise RuntimeError(f"patch_tokens must have shape [B, N, D], got {patch_tokens.shape}.")
        if patch_tokens.shape[0] != 1:
            raise RuntimeError("This image-only Cosmos3 port currently supports batch size 1.")
        sequence_length = ids.shape[0] + patch_tokens.shape[1]
        if position_ids.shape != (3, sequence_length):
            raise RuntimeError(f"position_ids must have shape (3, {sequence_length}), got {position_ids.shape}.")
        if layer_start < 0 or layer_start > self.config.num_hidden_layers:
            raise ValueError(f"layer_start out of range: {layer_start}")
        if layer_count is None:
            layer_count = self.config.num_hidden_layers - layer_start
        if layer_count < 0 or layer_start + layer_count > self.config.num_hidden_layers:
            raise ValueError(f"layer_count out of range: {layer_count}")

        und_hidden = self.token_embeddings_numpy(ids)
        gen_hidden = self.project_in_numpy(patch_tokens)
        time_embedding = self.time_embedding_numpy(np.array([float(timestep)], dtype=np.float32))
        gen_hidden = gen_hidden + time_embedding[:, None, :]

        und_len = int(ids.shape[0])
        rotary_und = self.rotary_embeddings_numpy(position_ids[:, :und_len])
        rotary_gen = self.rotary_embeddings_numpy(position_ids[:, und_len:])
        for layer_idx in range(layer_start, layer_start + layer_count):
            und_hidden, gen_hidden = self.decoder_layer_numpy(
                layer_idx,
                und_hidden,
                gen_hidden,
                rotary_und=rotary_und,
                rotary_gen=rotary_gen,
            )
        pred_patch_tokens = self.predict_patch_tokens_numpy(gen_hidden)
        return TransformerForwardResult(
            und_hidden=und_hidden,
            gen_hidden=gen_hidden,
            pred_patch_tokens=pred_patch_tokens,
            layers_run=layer_count,
            timestep=float(timestep),
        )

    def forward_text_vision_mlx(
        self,
        *,
        input_ids: list[int] | np.ndarray,
        patch_tokens,
        position_ids: np.ndarray,
        timestep: float,
        layer_start: int = 0,
        layer_count: int | None = None,
    ):
        import mlx.core as mx

        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        if layer_count is None:
            layer_count = self.config.num_hidden_layers - layer_start
        und_hidden = self.token_embeddings_mlx(ids)
        gen_hidden = self.project_in_mlx(patch_tokens)
        time_embedding = mx.array(self.time_embedding_numpy(np.array([float(timestep)], dtype=np.float32)))
        gen_hidden = gen_hidden + time_embedding[:, None, :]
        und_len = int(ids.shape[0])
        rotary_und = self.rotary_embeddings_mlx(position_ids[:, :und_len])
        rotary_gen = self.rotary_embeddings_mlx(position_ids[:, und_len:])
        for layer_idx in range(layer_start, layer_start + layer_count):
            und_hidden, gen_hidden = self.decoder_layer_mlx(
                layer_idx,
                und_hidden,
                gen_hidden,
                rotary_und=rotary_und,
                rotary_gen=rotary_gen,
            )
        return self.predict_patch_tokens_mlx(gen_hidden)

    def precompute_text_context_mlx(
        self,
        *,
        input_ids: list[int] | np.ndarray,
        position_ids: np.ndarray,
        layer_start: int = 0,
        layer_count: int | None = None,
    ) -> TextContextMlx:
        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        if layer_count is None:
            layer_count = self.config.num_hidden_layers - layer_start
        if layer_start < 0 or layer_start > self.config.num_hidden_layers:
            raise ValueError(f"layer_start out of range: {layer_start}")
        if layer_count < 0 or layer_start + layer_count > self.config.num_hidden_layers:
            raise ValueError(f"layer_count out of range: {layer_count}")
        if position_ids.shape[1] < ids.shape[0]:
            raise RuntimeError(f"position_ids must include {ids.shape[0]} text positions, got {position_ids.shape}.")

        import mlx.core as mx

        und_hidden = self.token_embeddings_mlx(ids)
        rotary_und = self.rotary_embeddings_mlx(position_ids[:, : ids.shape[0]])
        contexts: list[TextLayerContextMlx] = []
        for layer_idx in range(layer_start, layer_start + layer_count):
            und_hidden, text_k, text_v = self.decoder_layer(layer_idx).forward_und_context_mlx(
                self.weights,
                und_hidden,
                rotary_und=rotary_und,
            )
            contexts.append(TextLayerContextMlx(key=text_k, value=text_v))
        arrays = [array for context in contexts for array in (context.key, context.value)]
        if arrays:
            mx.eval(*arrays)
        return TextContextMlx(
            layer_contexts=tuple(contexts),
            und_len=int(ids.shape[0]),
            layers_run=layer_count,
        )

    def forward_vision_with_text_context_mlx(
        self,
        *,
        patch_tokens,
        position_ids: np.ndarray,
        timestep: float,
        text_context: TextContextMlx,
        layer_start: int = 0,
    ):
        import mlx.core as mx

        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        if len(patch_tokens.shape) != 3:
            raise RuntimeError(f"patch_tokens must have shape [B, N, D], got {patch_tokens.shape}.")
        if position_ids.shape[1] != text_context.und_len + int(patch_tokens.shape[1]):
            raise RuntimeError(
                "position_ids length must match cached text length plus patch tokens: "
                f"{position_ids.shape[1]} vs {text_context.und_len}+{int(patch_tokens.shape[1])}."
            )
        gen_hidden = self.project_in_mlx(patch_tokens)
        time_embedding = mx.array(self.time_embedding_numpy(np.array([float(timestep)], dtype=np.float32)))
        gen_hidden = gen_hidden + time_embedding[:, None, :]
        rotary_gen = self.rotary_embeddings_mlx(position_ids[:, text_context.und_len :])
        for offset, context in enumerate(text_context.layer_contexts):
            gen_hidden = self.decoder_layer(layer_start + offset).forward_gen_with_context_mlx(
                self.weights,
                gen_hidden,
                text_k=context.key,
                text_v=context.value,
                rotary_gen=rotary_gen,
            )
        return self.predict_patch_tokens_mlx(gen_hidden)

    @property
    def top_blocks(self) -> Cosmos3TopLevelBlocks:
        return Cosmos3TopLevelBlocks()

    def project_in_numpy(self, patch_tokens: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        return self.top_blocks.proj_in.forward_numpy(self.weights, patch_tokens)

    def project_in_mlx(self, patch_tokens):
        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        return self.top_blocks.proj_in.forward_mlx(self.weights, patch_tokens)

    def project_out_numpy(self, hidden_tokens: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        return self.top_blocks.proj_out.forward_numpy(self.weights, hidden_tokens)

    def project_out_mlx(self, hidden_tokens):
        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        return self.top_blocks.proj_out.forward_mlx(self.weights, hidden_tokens)

    def final_norm_numpy(self, und_seq: np.ndarray, gen_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        return (
            self.top_blocks.norm.forward_numpy(self.weights, und_seq),
            self.top_blocks.norm_moe_gen.forward_numpy(self.weights, gen_seq),
        )

    def predict_patch_tokens_numpy(self, gen_seq: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        normed = self.top_blocks.norm_moe_gen.forward_numpy(self.weights, gen_seq)
        return self.project_out_numpy(normed)

    def predict_patch_tokens_mlx(self, gen_seq):
        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        normed = self.top_blocks.norm_moe_gen.forward_mlx(self.weights, gen_seq)
        return self.project_out_mlx(normed)

    def timestep_embedding_numpy(self, timesteps: np.ndarray, dim: int = 256, max_period: int = 10000) -> np.ndarray:
        values = timesteps.astype(np.float32).reshape(-1) * self.config.timestep_scale
        half = dim // 2
        freqs = np.exp(-np.log(max_period) * np.arange(half, dtype=np.float32) / half)
        args = values[:, None] * freqs[None]
        emb = np.concatenate([np.cos(args), np.sin(args)], axis=-1)
        if dim % 2:
            emb = np.pad(emb, ((0, 0), (0, 1)))
        return emb.astype(np.float32)

    def time_embedding_numpy(self, timesteps: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Model was created without weights.")
        emb = self.timestep_embedding_numpy(timesteps)
        hidden = self.top_blocks.time_linear_1.forward_numpy(self.weights, emb)
        return self.top_blocks.time_linear_2.forward_numpy(self.weights, silu_numpy(hidden))

    def summary(self) -> dict:
        data = {
            "hidden_size": self.config.hidden_size,
            "intermediate_size": self.config.intermediate_size,
            "num_hidden_layers": self.config.num_hidden_layers,
            "num_attention_heads": self.config.num_attention_heads,
            "num_key_value_heads": self.config.num_key_value_heads,
            "head_dim": self.config.head_dim,
            "latent_downsample_factor": self.config.latent_downsample_factor,
            "latent_patch_size": self.config.latent_patch_size,
            "patch_latent_dim": self.config.patch_latent_dim,
            "rope_theta": self.config.rope_theta,
            "rope_axes_dim": self.config.rope_axes_dim,
            "rms_norm_eps": self.config.rms_norm_eps,
            "timestep_scale": self.config.timestep_scale,
        }
        if self.weights:
            data["weights"] = self.weights.summary()
        return data
