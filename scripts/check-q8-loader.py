from __future__ import annotations

import numpy as np

from cosmos_mlx.q8_loader import Q8TensorStore


def main() -> int:
    with Q8TensorStore("/private/tmp/cosmos3_converter_fixture_q8") as store:
        summary = store.summary()
        assert summary["weight_files"] == 1
        assert summary["quantization"]["bits"] == 8
        assert summary["quantized_tensors"] == 14
        name = "layers.0.self_attn.to_q.weight"
        qweight = store.get_quantized_weight(name)
        assert qweight.qweight.shape == (256, 16)
        assert store.cache_mlx_quantized is False
        store.set_cache_mlx_quantized(True)
        assert store.cache_mlx_quantized is True
        store.set_cache_mlx_quantized(False)
        assert store.cache_mlx_quantized is False
        x = np.linspace(-1.0, 1.0, 2 * 64, dtype=np.float32).reshape(2, 64)
        y = store.linear_numpy(x, name)
        reference = x @ qweight.dequantize_numpy().T
        assert y.shape == (2, 256)
        np.testing.assert_allclose(y, reference, rtol=1e-5, atol=1e-5)
        rows = store.get_rows("embed_tokens.weight", [3, 1])
        assert rows.shape == (2, 64)
        expected_rows = np.stack(
            [
                np.arange(3 * 64, 4 * 64, dtype=np.float32) / 100,
                np.arange(1 * 64, 2 * 64, dtype=np.float32) / 100,
            ],
            axis=0,
        )
        np.testing.assert_allclose(rows.astype(np.float32), expected_rows, rtol=1e-3, atol=1e-3)
    print("q8 loader checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
