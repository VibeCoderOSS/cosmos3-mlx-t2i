from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .q8_loader import Q8TensorStore


def silu_numpy(x: np.ndarray) -> np.ndarray:
    values = x.astype(np.float32, copy=False)
    out = np.empty_like(values, dtype=np.float32)
    positive = values >= 0
    out[positive] = values[positive] / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    out[~positive] = values[~positive] * exp_values / (1.0 + exp_values)
    return out


def silu_mlx(x):
    import mlx.core as mx

    values = x.astype(mx.float32)
    return values * mx.sigmoid(values)


def rms_norm_numpy(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    values = x.astype(np.float32, copy=False)
    normed = values * np.reciprocal(np.sqrt(np.mean(values * values, axis=-1, keepdims=True) + eps))
    return normed * weight.astype(np.float32)


def softmax_numpy(x: np.ndarray, axis: int = -1) -> np.ndarray:
    values = x.astype(np.float32, copy=False)
    values = values - np.max(values, axis=axis, keepdims=True)
    exp_values = np.exp(values)
    return exp_values / np.sum(exp_values, axis=axis, keepdims=True)


def split_heads_numpy(x: np.ndarray, num_heads: int, head_dim: int) -> np.ndarray:
    batch, seq_len, width = (int(dim) for dim in x.shape)
    expected = num_heads * head_dim
    if width != expected:
        raise RuntimeError(f"Cannot split width {width} into {num_heads} heads of {head_dim}.")
    return x.reshape(batch, seq_len, num_heads, head_dim)


def merge_heads_numpy(x: np.ndarray) -> np.ndarray:
    batch, seq_len, num_heads, head_dim = (int(dim) for dim in x.shape)
    return x.reshape(batch, seq_len, num_heads * head_dim)


def split_heads_mlx(x, num_heads: int, head_dim: int):
    batch, seq_len, width = (int(dim) for dim in x.shape)
    expected = num_heads * head_dim
    if width != expected:
        raise RuntimeError(f"Cannot split width {width} into {num_heads} heads of {head_dim}.")
    return x.reshape(batch, seq_len, num_heads, head_dim)


def merge_heads_mlx(x):
    batch, seq_len, num_heads, head_dim = (int(dim) for dim in x.shape)
    return x.reshape(batch, seq_len, num_heads * head_dim)


def repeat_kv_numpy(x: np.ndarray, repeats: int) -> np.ndarray:
    if repeats == 1:
        return x
    return np.repeat(x, repeats, axis=2)


def repeat_kv_mlx(x, repeats: int):
    if repeats == 1:
        return x
    import mlx.core as mx

    return mx.repeat(x, repeats, axis=2)


def rotate_half_numpy(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate((-x[..., half:], x[..., :half]), axis=-1)


def rotate_half_mlx(x):
    import mlx.core as mx

    half = int(x.shape[-1]) // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def mrope_cos_sin_numpy(
    position_ids: np.ndarray,
    *,
    head_dim: int,
    rope_theta: float,
    rope_axes_dim: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    positions = np.asarray(position_ids, dtype=np.float32)
    squeeze_batch = False
    if positions.ndim == 2:
        positions = positions[:, None, :]
        squeeze_batch = True
    if positions.shape[0] != 3 or positions.ndim != 3:
        raise RuntimeError(f"mRoPE position_ids must have shape (3, seq) or (3, batch, seq), got {position_ids.shape}.")

    inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    freqs = positions[:, :, :, None] * inv_freq[None, None, None, :]
    interleaved = freqs[0].copy()
    half_dim = head_dim // 2
    for dim, offset in ((1, 1), (2, 2)):
        end = min(rope_axes_dim[dim] * 3, half_dim)
        if offset < end:
            idx = slice(offset, end, 3)
            interleaved[..., idx] = freqs[dim, ..., idx]
    emb = np.concatenate([interleaved, interleaved], axis=-1).astype(np.float32)
    cos = np.cos(emb).astype(np.float32)
    sin = np.sin(emb).astype(np.float32)
    if squeeze_batch:
        return cos[0], sin[0]
    return cos, sin


def apply_rotary_numpy(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    cos_values = np.asarray(cos, dtype=np.float32)
    sin_values = np.asarray(sin, dtype=np.float32)
    if cos_values.ndim == 2:
        cos_values = cos_values[None, :, None, :]
        sin_values = sin_values[None, :, None, :]
    elif cos_values.ndim == 3:
        cos_values = cos_values[:, :, None, :]
        sin_values = sin_values[:, :, None, :]
    else:
        raise RuntimeError(f"rotary cos/sin must have shape (seq, dim) or (batch, seq, dim), got {cos.shape}.")
    return x.astype(np.float32) * cos_values + rotate_half_numpy(x.astype(np.float32)) * sin_values


def apply_rotary_mlx(x, cos, sin):
    import mlx.core as mx

    cos_values = cos.astype(mx.float32)
    sin_values = sin.astype(mx.float32)
    if len(cos_values.shape) == 2:
        cos_values = mx.expand_dims(mx.expand_dims(cos_values, 0), 2)
        sin_values = mx.expand_dims(mx.expand_dims(sin_values, 0), 2)
    elif len(cos_values.shape) == 3:
        cos_values = mx.expand_dims(cos_values, 2)
        sin_values = mx.expand_dims(sin_values, 2)
    else:
        raise RuntimeError(f"rotary cos/sin must have shape (seq, dim) or (batch, seq, dim), got {cos.shape}.")
    values = x.astype(mx.float32)
    return values * cos_values + rotate_half_mlx(values) * sin_values


def scaled_dot_product_attention_numpy(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    causal: bool = False,
    scale: float | None = None,
) -> np.ndarray:
    if scale is None:
        scale = float(q.shape[-1]) ** -0.5
    scores = np.einsum("bqhd,bkhd->bhqk", q.astype(np.float32), k.astype(np.float32)) * scale
    if causal:
        q_len = scores.shape[-2]
        k_len = scores.shape[-1]
        mask = np.triu(np.ones((q_len, k_len), dtype=bool), k=1 + max(0, k_len - q_len))
        scores = np.where(mask[None, None, :, :], -np.inf, scores)
    probs = softmax_numpy(scores, axis=-1)
    return np.einsum("bhqk,bkhd->bqhd", probs, v.astype(np.float32))


def scaled_dot_product_attention_mlx(
    q,
    k,
    v,
    *,
    causal: bool = False,
    scale: float | None = None,
):
    import mlx.core as mx

    if scale is None:
        scale = float(q.shape[-1]) ** -0.5
    scores = mx.einsum("bqhd,bkhd->bhqk", q.astype(mx.float32), k.astype(mx.float32)) * scale
    if causal:
        q_len = int(scores.shape[-2])
        k_len = int(scores.shape[-1])
        mask = mx.triu(mx.ones((q_len, k_len), dtype=mx.bool_), k=1 + max(0, k_len - q_len))
        scores = mx.where(mask[None, None, :, :], -mx.inf, scores)
    probs = mx.softmax(scores, axis=-1)
    return mx.einsum("bhqk,bkhd->bqhd", probs, v.astype(mx.float32))


@dataclass(frozen=True)
class RMSNorm:
    weight_name: str
    eps: float = 1e-6

    def forward_numpy(self, store: Q8TensorStore, x: np.ndarray) -> np.ndarray:
        return rms_norm_numpy(x, store.get_array(self.weight_name), self.eps)

    def forward_mlx(self, store: Q8TensorStore, x):
        import mlx.core as mx

        weight = store.get_mlx_array(self.weight_name)
        values = x.astype(mx.float32)
        normed = values * mx.rsqrt(mx.mean(values * values, axis=-1, keepdims=True) + self.eps)
        return normed * weight


@dataclass(frozen=True)
class Q8Linear:
    weight_name: str
    bias_name: str | None = None

    def forward_numpy(self, store: Q8TensorStore, x: np.ndarray) -> np.ndarray:
        y = store.linear_numpy(x, self.weight_name)
        if self.bias_name:
            y = y + store.get_array(self.bias_name).astype(np.float32)
        return y

    def forward_mlx(self, store: Q8TensorStore, x):
        y = store.quantized_linear_mlx(x, self.weight_name)
        if self.bias_name:
            y = y + store.get_mlx_array(self.bias_name)
        return y


@dataclass(frozen=True)
class DenseLinear:
    weight_name: str
    bias_name: str | None = None

    def forward_numpy(self, store: Q8TensorStore, x: np.ndarray) -> np.ndarray:
        weight = store.get_array(self.weight_name).astype(np.float32)
        y = x.astype(np.float32) @ weight.T
        if self.bias_name:
            y = y + store.get_array(self.bias_name).astype(np.float32)
        return y

    def forward_mlx(self, store: Q8TensorStore, x):
        weight = store.get_mlx_array(self.weight_name)
        y = x @ weight.T
        if self.bias_name:
            y = y + store.get_mlx_array(self.bias_name)
        return y


@dataclass(frozen=True)
class GatedMLP:
    prefix: str

    @property
    def gate(self) -> Q8Linear:
        return Q8Linear(f"{self.prefix}.gate_proj.weight")

    @property
    def up(self) -> Q8Linear:
        return Q8Linear(f"{self.prefix}.up_proj.weight")

    @property
    def down(self) -> Q8Linear:
        return Q8Linear(f"{self.prefix}.down_proj.weight")

    def forward_numpy(self, store: Q8TensorStore, x: np.ndarray) -> np.ndarray:
        gate = self.gate.forward_numpy(store, x)
        up = self.up.forward_numpy(store, x)
        return self.down.forward_numpy(store, silu_numpy(gate) * up)

    def forward_mlx(self, store: Q8TensorStore, x):
        gate = self.gate.forward_mlx(store, x)
        up = self.up.forward_mlx(store, x)
        return self.down.forward_mlx(store, silu_mlx(gate) * up)


@dataclass(frozen=True)
class Cosmos3LayerBlocks:
    layer_idx: int
    rms_norm_eps: float = 1e-6

    @property
    def und_input_norm(self) -> RMSNorm:
        return RMSNorm(f"layers.{self.layer_idx}.input_layernorm.weight", self.rms_norm_eps)

    @property
    def gen_input_norm(self) -> RMSNorm:
        return RMSNorm(f"layers.{self.layer_idx}.input_layernorm_moe_gen.weight", self.rms_norm_eps)

    @property
    def und_post_attention_norm(self) -> RMSNorm:
        return RMSNorm(f"layers.{self.layer_idx}.post_attention_layernorm.weight", self.rms_norm_eps)

    @property
    def gen_post_attention_norm(self) -> RMSNorm:
        return RMSNorm(f"layers.{self.layer_idx}.post_attention_layernorm_moe_gen.weight", self.rms_norm_eps)

    @property
    def und_mlp(self) -> GatedMLP:
        return GatedMLP(f"layers.{self.layer_idx}.mlp")

    @property
    def gen_mlp(self) -> GatedMLP:
        return GatedMLP(f"layers.{self.layer_idx}.mlp_moe_gen")


@dataclass(frozen=True)
class AttentionProjections:
    layer_idx: int
    path: str
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6

    def _prefix(self, suffix: str) -> str:
        return f"layers.{self.layer_idx}.self_attn.{suffix}"

    @property
    def q_proj(self) -> Q8Linear:
        name = "to_q" if self.path == "und" else "add_q_proj"
        return Q8Linear(self._prefix(f"{name}.weight"))

    @property
    def k_proj(self) -> Q8Linear:
        name = "to_k" if self.path == "und" else "add_k_proj"
        return Q8Linear(self._prefix(f"{name}.weight"))

    @property
    def v_proj(self) -> Q8Linear:
        name = "to_v" if self.path == "und" else "add_v_proj"
        return Q8Linear(self._prefix(f"{name}.weight"))

    @property
    def out_proj(self) -> Q8Linear:
        name = "to_out" if self.path == "und" else "to_add_out"
        return Q8Linear(self._prefix(f"{name}.weight"))

    @property
    def q_norm(self) -> RMSNorm:
        name = "norm_q" if self.path == "und" else "norm_added_q"
        return RMSNorm(self._prefix(f"{name}.weight"), self.rms_norm_eps)

    @property
    def k_norm(self) -> RMSNorm:
        name = "norm_k" if self.path == "und" else "norm_added_k"
        return RMSNorm(self._prefix(f"{name}.weight"), self.rms_norm_eps)

    def project_qkv_numpy(
        self,
        store: Q8TensorStore,
        x: np.ndarray,
        rotary: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = split_heads_numpy(self.q_proj.forward_numpy(store, x), self.num_attention_heads, self.head_dim)
        k = split_heads_numpy(self.k_proj.forward_numpy(store, x), self.num_key_value_heads, self.head_dim)
        v = split_heads_numpy(self.v_proj.forward_numpy(store, x), self.num_key_value_heads, self.head_dim)
        q = self.q_norm.forward_numpy(store, q)
        k = self.k_norm.forward_numpy(store, k)
        if rotary is not None:
            q = apply_rotary_numpy(q, rotary[0], rotary[1])
            k = apply_rotary_numpy(k, rotary[0], rotary[1])
        repeat = self.num_attention_heads // self.num_key_value_heads
        return q, repeat_kv_numpy(k, repeat), repeat_kv_numpy(v, repeat)

    def project_qkv_mlx(
        self,
        store: Q8TensorStore,
        x,
        rotary: tuple | None = None,
        *,
        repeat_kv_output: bool = True,
    ):
        q = split_heads_mlx(self.q_proj.forward_mlx(store, x), self.num_attention_heads, self.head_dim)
        k = split_heads_mlx(self.k_proj.forward_mlx(store, x), self.num_key_value_heads, self.head_dim)
        v = split_heads_mlx(self.v_proj.forward_mlx(store, x), self.num_key_value_heads, self.head_dim)
        q = self.q_norm.forward_mlx(store, q)
        k = self.k_norm.forward_mlx(store, k)
        if rotary is not None:
            q = apply_rotary_mlx(q, rotary[0], rotary[1])
            k = apply_rotary_mlx(k, rotary[0], rotary[1])
        repeat = self.num_attention_heads // self.num_key_value_heads
        if repeat_kv_output:
            return q, repeat_kv_mlx(k, repeat), repeat_kv_mlx(v, repeat)
        return q, k, v

    def self_attention_numpy(
        self,
        store: Q8TensorStore,
        x: np.ndarray,
        *,
        causal: bool = False,
        rotary: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        q, k, v = self.project_qkv_numpy(store, x, rotary=rotary)
        attended = scaled_dot_product_attention_numpy(q, k, v, causal=causal)
        return self.out_proj.forward_numpy(store, merge_heads_numpy(attended))

    def self_attention_mlx(
        self,
        store: Q8TensorStore,
        x,
        *,
        causal: bool = False,
        rotary: tuple | None = None,
    ):
        q, k, v = self.project_qkv_mlx(store, x, rotary=rotary)
        attended = scaled_dot_product_attention_mlx(q, k, v, causal=causal)
        return self.out_proj.forward_mlx(store, merge_heads_mlx(attended))


@dataclass(frozen=True)
class Cosmos3DecoderLayer:
    layer_idx: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6

    @property
    def blocks(self) -> Cosmos3LayerBlocks:
        return Cosmos3LayerBlocks(layer_idx=self.layer_idx, rms_norm_eps=self.rms_norm_eps)

    @property
    def und_attention(self) -> AttentionProjections:
        return AttentionProjections(
            layer_idx=self.layer_idx,
            path="und",
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            rms_norm_eps=self.rms_norm_eps,
        )

    @property
    def gen_attention(self) -> AttentionProjections:
        return AttentionProjections(
            layer_idx=self.layer_idx,
            path="gen",
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            rms_norm_eps=self.rms_norm_eps,
        )

    def forward_numpy(
        self,
        store: Q8TensorStore,
        und_seq: np.ndarray,
        gen_seq: np.ndarray,
        *,
        rotary_und: tuple[np.ndarray, np.ndarray],
        rotary_gen: tuple[np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        und_norm = self.blocks.und_input_norm.forward_numpy(store, und_seq)
        gen_norm = self.blocks.gen_input_norm.forward_numpy(store, gen_seq)

        q_und, k_und, v_und = self.und_attention.project_qkv_numpy(store, und_norm, rotary=rotary_und)
        q_gen, k_gen, v_gen = self.gen_attention.project_qkv_numpy(store, gen_norm, rotary=rotary_gen)

        und_attended = scaled_dot_product_attention_numpy(q_und, k_und, v_und, causal=True)
        und_attn_out = self.und_attention.out_proj.forward_numpy(store, merge_heads_numpy(und_attended))

        all_k = np.concatenate([k_und, k_gen], axis=1)
        all_v = np.concatenate([v_und, v_gen], axis=1)
        gen_attended = scaled_dot_product_attention_numpy(q_gen, all_k, all_v, causal=False)
        gen_attn_out = self.gen_attention.out_proj.forward_numpy(store, merge_heads_numpy(gen_attended))

        residual_und = und_seq.astype(np.float32) + und_attn_out
        residual_gen = gen_seq.astype(np.float32) + gen_attn_out
        und_mlp = self.blocks.und_mlp.forward_numpy(
            store,
            self.blocks.und_post_attention_norm.forward_numpy(store, residual_und),
        )
        gen_mlp = self.blocks.gen_mlp.forward_numpy(
            store,
            self.blocks.gen_post_attention_norm.forward_numpy(store, residual_gen),
        )
        return residual_und + und_mlp, residual_gen + gen_mlp

    def forward_mlx(
        self,
        store: Q8TensorStore,
        und_seq,
        gen_seq,
        *,
        rotary_und: tuple,
        rotary_gen: tuple,
    ):
        import mlx.core as mx

        und_norm = self.blocks.und_input_norm.forward_mlx(store, und_seq)
        gen_norm = self.blocks.gen_input_norm.forward_mlx(store, gen_seq)

        q_und, k_und, v_und = self.und_attention.project_qkv_mlx(store, und_norm, rotary=rotary_und)
        q_gen, k_gen, v_gen = self.gen_attention.project_qkv_mlx(store, gen_norm, rotary=rotary_gen)

        und_attended = scaled_dot_product_attention_mlx(q_und, k_und, v_und, causal=True)
        und_attn_out = self.und_attention.out_proj.forward_mlx(store, merge_heads_mlx(und_attended))

        all_k = mx.concatenate([k_und, k_gen], axis=1)
        all_v = mx.concatenate([v_und, v_gen], axis=1)
        gen_attended = scaled_dot_product_attention_mlx(q_gen, all_k, all_v, causal=False)
        gen_attn_out = self.gen_attention.out_proj.forward_mlx(store, merge_heads_mlx(gen_attended))

        residual_und = und_seq.astype(mx.float32) + und_attn_out
        residual_gen = gen_seq.astype(mx.float32) + gen_attn_out
        und_mlp = self.blocks.und_mlp.forward_mlx(
            store,
            self.blocks.und_post_attention_norm.forward_mlx(store, residual_und),
        )
        gen_mlp = self.blocks.gen_mlp.forward_mlx(
            store,
            self.blocks.gen_post_attention_norm.forward_mlx(store, residual_gen),
        )
        return residual_und + und_mlp, residual_gen + gen_mlp

    def forward_und_context_mlx(
        self,
        store: Q8TensorStore,
        und_seq,
        *,
        rotary_und: tuple,
    ):
        import mlx.core as mx

        und_norm = self.blocks.und_input_norm.forward_mlx(store, und_seq)
        q_und, k_und, v_und = self.und_attention.project_qkv_mlx(store, und_norm, rotary=rotary_und)
        und_attended = scaled_dot_product_attention_mlx(q_und, k_und, v_und, causal=True)
        und_attn_out = self.und_attention.out_proj.forward_mlx(store, merge_heads_mlx(und_attended))
        residual_und = und_seq.astype(mx.float32) + und_attn_out
        und_mlp = self.blocks.und_mlp.forward_mlx(
            store,
            self.blocks.und_post_attention_norm.forward_mlx(store, residual_und),
        )
        return residual_und + und_mlp, k_und, v_und

    def forward_gen_with_context_mlx(
        self,
        store: Q8TensorStore,
        gen_seq,
        *,
        text_k,
        text_v,
        rotary_gen: tuple,
    ):
        import mlx.core as mx

        gen_norm = self.blocks.gen_input_norm.forward_mlx(store, gen_seq)
        q_gen, k_gen, v_gen = self.gen_attention.project_qkv_mlx(store, gen_norm, rotary=rotary_gen)
        all_k = mx.concatenate([text_k, k_gen], axis=1)
        all_v = mx.concatenate([text_v, v_gen], axis=1)
        gen_attended = scaled_dot_product_attention_mlx(q_gen, all_k, all_v, causal=False)
        gen_attn_out = self.gen_attention.out_proj.forward_mlx(store, merge_heads_mlx(gen_attended))
        residual_gen = gen_seq.astype(mx.float32) + gen_attn_out
        gen_mlp = self.blocks.gen_mlp.forward_mlx(
            store,
            self.blocks.gen_post_attention_norm.forward_mlx(store, residual_gen),
        )
        return residual_gen + gen_mlp


@dataclass(frozen=True)
class Cosmos3TopLevelBlocks:
    @property
    def norm(self) -> RMSNorm:
        return RMSNorm("norm.weight", 1e-6)

    @property
    def proj_in(self) -> Q8Linear:
        return Q8Linear("proj_in.weight", "proj_in.bias")

    @property
    def proj_out(self) -> Q8Linear:
        return Q8Linear("proj_out.weight", "proj_out.bias")

    @property
    def norm_moe_gen(self) -> RMSNorm:
        return RMSNorm("norm_moe_gen.weight", 1e-6)

    @property
    def time_linear_1(self) -> DenseLinear:
        return DenseLinear("time_embedder.linear_1.weight", "time_embedder.linear_1.bias")

    @property
    def time_linear_2(self) -> DenseLinear:
        return DenseLinear("time_embedder.linear_2.weight", "time_embedder.linear_2.bias")
