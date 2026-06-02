from __future__ import annotations

import numpy as np

from cosmos_mlx.latents import patchify_latents, prepare_image_latents, unpatchify_latents


def main() -> int:
    latents = prepare_image_latents(height=720, width=1280, seed=11)
    patched = patchify_latents(latents.values, patch_size=2)
    assert patched.tokens.shape == (1, 920, 192)
    restored = unpatchify_latents(patched)
    np.testing.assert_allclose(restored, latents.values)

    odd = np.arange(1 * 3 * 1 * 3 * 5, dtype=np.float32).reshape(1, 3, 1, 3, 5)
    odd_patched = patchify_latents(odd, patch_size=2)
    assert odd_patched.tokens.shape == (1, 6, 12)
    np.testing.assert_allclose(unpatchify_latents(odd_patched), odd)
    print("latent patchify checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
