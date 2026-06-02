from __future__ import annotations

import numpy as np

from cosmos_mlx.layers import Cosmos3DecoderLayer, mrope_cos_sin_numpy
from cosmos_mlx.q8_loader import Q8TensorStore


def main() -> int:
    with Q8TensorStore("/private/tmp/cosmos3_converter_fixture_q8") as store:
        layer = Cosmos3DecoderLayer(
            layer_idx=0,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=64,
        )
        und_seq = np.linspace(-0.01, 0.01, 1 * 2 * 64, dtype=np.float32).reshape(1, 2, 64)
        gen_seq = np.linspace(0.02, -0.02, 1 * 3 * 64, dtype=np.float32).reshape(1, 3, 64)
        rotary_und = mrope_cos_sin_numpy(
            np.array([[0, 1], [0, 1], [0, 1]], dtype=np.float32),
            head_dim=64,
            rope_theta=5_000_000.0,
            rope_axes_dim=(12, 10, 10),
        )
        rotary_gen = mrope_cos_sin_numpy(
            np.array([[10, 11, 12], [0, 1, 2], [0, 1, 2]], dtype=np.float32),
            head_dim=64,
            rope_theta=5_000_000.0,
            rope_axes_dim=(12, 10, 10),
        )
        und_out, gen_out = layer.forward_numpy(
            store,
            und_seq,
            gen_seq,
            rotary_und=rotary_und,
            rotary_gen=rotary_gen,
        )
        assert und_out.shape == und_seq.shape
        assert gen_out.shape == gen_seq.shape
        assert np.isfinite(und_out).all()
        assert np.isfinite(gen_out).all()
        assert not np.allclose(und_out, und_seq)
        assert not np.allclose(gen_out, gen_seq)
    print("decoder layer checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
