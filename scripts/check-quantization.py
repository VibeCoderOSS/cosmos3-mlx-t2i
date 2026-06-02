from __future__ import annotations

import numpy as np

from cosmos_mlx.quantization import dequantize_affine_numpy, quantize_affine_numpy


def main() -> int:
    rng = np.random.default_rng(7)
    weight = rng.normal(size=(5, 64)).astype(np.float32)
    qweight, scales, biases = quantize_affine_numpy(weight, group_size=64, bits=8)
    restored = dequantize_affine_numpy(
        qweight,
        original_shape=weight.shape,
        scales=scales,
        biases=biases,
        group_size=64,
        bits=8,
    )
    max_scale = float(np.max(scales))
    max_error = float(np.max(np.abs(weight - restored)))
    assert qweight.shape == (5, 16)
    assert qweight.dtype == np.uint32
    assert scales.shape == (5, 1)
    assert biases.shape == (5, 1)
    assert max_error <= max_scale + 1e-6
    print("quantization checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
