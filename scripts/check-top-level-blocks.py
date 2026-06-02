from __future__ import annotations

import numpy as np

from cosmos_mlx.latents import patchify_latents, prepare_image_latents
from cosmos_mlx.model import Cosmos3T2IModel


def main() -> int:
    model = Cosmos3T2IModel.from_q8_model_dir("models/cosmos3-super-q8")
    try:
        latents = prepare_image_latents(height=720, width=1280, seed=21)
        patched = patchify_latents(latents.values, patch_size=model.config.latent_patch_size)
        small_tokens = patched.tokens[:, :2, :]
        hidden = model.project_in_numpy(small_tokens)
        assert hidden.shape == (1, 2, 5120)
        projected = model.project_out_numpy(hidden)
        assert projected.shape == (1, 2, 192)
        und_normed, gen_normed = model.final_norm_numpy(hidden, hidden)
        assert und_normed.shape == hidden.shape
        assert gen_normed.shape == hidden.shape
        assert np.isfinite(und_normed).all()
        assert np.isfinite(gen_normed).all()
        pred_patch = model.predict_patch_tokens_numpy(hidden)
        assert pred_patch.shape == (1, 2, 192)
        assert np.isfinite(pred_patch).all()

        time_emb = model.time_embedding_numpy(np.array([0.0, 500.0], dtype=np.float32))
        assert time_emb.shape == (2, 5120)
        assert np.isfinite(time_emb).all()
        assert model.summary()["timestep_scale"] == 0.001
    finally:
        model.weights.close()
    print("top-level block checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
