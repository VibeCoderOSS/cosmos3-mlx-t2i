from __future__ import annotations

import numpy as np

from cosmos_mlx.layers import AttentionProjections, merge_heads_numpy, mrope_cos_sin_numpy, scaled_dot_product_attention_numpy
from cosmos_mlx.q8_loader import Q8TensorStore


def main() -> int:
    with Q8TensorStore("/private/tmp/cosmos3_converter_fixture_q8") as store:
        x = np.linspace(-0.25, 0.25, 3 * 64, dtype=np.float32).reshape(1, 3, 64)
        attn = AttentionProjections(
            layer_idx=0,
            path="gen",
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=64,
        )
        q, k, v = attn.project_qkv_numpy(store, x)
        assert q.shape == (1, 3, 4, 64)
        assert k.shape == (1, 3, 4, 64)
        assert v.shape == (1, 3, 4, 64)
        expected = attn.out_proj.forward_numpy(store, merge_heads_numpy(scaled_dot_product_attention_numpy(q, k, v)))
        actual = attn.self_attention_numpy(store, x)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

        rotary = mrope_cos_sin_numpy(
            np.array([[10, 11, 12], [0, 1, 2], [0, 1, 2]], dtype=np.float32),
            head_dim=64,
            rope_theta=5_000_000.0,
            rope_axes_dim=(12, 10, 10),
        )
        q_rot, k_rot, v_rot = attn.project_qkv_numpy(store, x, rotary=rotary)
        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape
        assert v_rot.shape == v.shape
        assert not np.allclose(q_rot, q)
        actual_rot = attn.self_attention_numpy(store, x, rotary=rotary)
        assert actual_rot.shape == actual.shape
        assert np.isfinite(actual_rot).all()
    print("attention block checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
