from __future__ import annotations

import numpy as np

from cosmos_mlx.layers import apply_rotary_numpy, mrope_cos_sin_numpy


def main() -> int:
    rope_theta = 5_000_000.0
    positions = np.array([[10, 11], [20, 21], [30, 31]], dtype=np.float32)
    cos, sin = mrope_cos_sin_numpy(
        positions,
        head_dim=128,
        rope_theta=rope_theta,
        rope_axes_dim=(24, 20, 20),
    )
    assert cos.shape == (2, 128)
    assert sin.shape == (2, 128)

    inv_freq = 1.0 / (rope_theta ** (np.arange(0, 128, 2, dtype=np.float32) / 128))
    np.testing.assert_allclose(cos[0, 0], np.cos(positions[0, 0] * inv_freq[0]), rtol=1e-6)
    np.testing.assert_allclose(cos[0, 1], np.cos(positions[1, 0] * inv_freq[1]), rtol=1e-6)
    np.testing.assert_allclose(cos[0, 2], np.cos(positions[2, 0] * inv_freq[2]), rtol=1e-6)
    np.testing.assert_allclose(cos[0, 60], np.cos(positions[0, 0] * inv_freq[60]), rtol=1e-6)
    np.testing.assert_allclose(sin[0, 65], np.sin(positions[1, 0] * inv_freq[1]), rtol=1e-6)

    x = np.linspace(-1.0, 1.0, 1 * 2 * 3 * 128, dtype=np.float32).reshape(1, 2, 3, 128)
    zero_cos, zero_sin = mrope_cos_sin_numpy(
        np.zeros((3, 2), dtype=np.float32),
        head_dim=128,
        rope_theta=rope_theta,
        rope_axes_dim=(24, 20, 20),
    )
    np.testing.assert_allclose(apply_rotary_numpy(x, zero_cos, zero_sin), x, rtol=1e-6, atol=1e-6)

    rotated = apply_rotary_numpy(x, cos, sin)
    assert rotated.shape == x.shape
    assert np.isfinite(rotated).all()
    assert not np.allclose(rotated, x)
    print("mrope checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
