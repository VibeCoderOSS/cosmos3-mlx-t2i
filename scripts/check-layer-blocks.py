from __future__ import annotations

import numpy as np

from cosmos_mlx.layers import Cosmos3LayerBlocks, rms_norm_numpy, silu_numpy
from cosmos_mlx.q8_loader import Q8TensorStore


def main() -> int:
    with Q8TensorStore("/private/tmp/cosmos3_converter_fixture_q8") as store:
        blocks = Cosmos3LayerBlocks(layer_idx=0, rms_norm_eps=1e-6)
        x = np.linspace(-0.5, 0.5, 2 * 64, dtype=np.float32).reshape(2, 64)
        normed = blocks.gen_input_norm.forward_numpy(store, x)
        np.testing.assert_allclose(normed, rms_norm_numpy(x, np.ones((64,), dtype=np.float32)), rtol=1e-6, atol=1e-6)

        gate_w = store.get_quantized_weight("layers.0.mlp_moe_gen.gate_proj.weight").dequantize_numpy()
        up_w = store.get_quantized_weight("layers.0.mlp_moe_gen.up_proj.weight").dequantize_numpy()
        down_w = store.get_quantized_weight("layers.0.mlp_moe_gen.down_proj.weight").dequantize_numpy()
        expected = (silu_numpy(x @ gate_w.T) * (x @ up_w.T)) @ down_w.T
        actual = blocks.gen_mlp.forward_numpy(store, x)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    print("layer block checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
