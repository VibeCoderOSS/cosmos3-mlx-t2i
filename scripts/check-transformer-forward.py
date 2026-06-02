from __future__ import annotations

import numpy as np

from cosmos_mlx.latents import patchify_latents, prepare_image_latents
from cosmos_mlx.model import Cosmos3T2IModel
from cosmos_mlx.prompt import pack_prompt


def main() -> int:
    model = Cosmos3T2IModel.from_q8_model_dir("models/cosmos3-super-q8")
    try:
        packed = pack_prompt(
            "models/cosmos3-super-q8",
            "A clean robotics laboratory with a metallic robot arm.",
            height=720,
            width=1280,
        )
        latents = prepare_image_latents(height=720, width=1280, seed=123)
        patched = patchify_latents(latents.values, patch_size=model.config.latent_patch_size)
        text_len = 2
        patch_len = 2
        gen_start = packed.cond_packed.text.und_len
        position_ids = np.concatenate(
            [
                packed.cond_packed.position_ids[:, :text_len],
                packed.cond_packed.position_ids[:, gen_start : gen_start + patch_len],
            ],
            axis=1,
        )
        output_no_layers = model.forward_text_vision_numpy(
            input_ids=packed.tokens.cond_input_ids[:text_len],
            patch_tokens=patched.tokens[:, :patch_len, :],
            position_ids=position_ids,
            timestep=995.0,
            layer_count=0,
        )
        assert output_no_layers.layers_run == 0
        assert output_no_layers.und_hidden.shape == (1, text_len, 5120)
        assert output_no_layers.gen_hidden.shape == (1, patch_len, 5120)
        assert output_no_layers.pred_patch_tokens.shape == (1, patch_len, 192)

        output_one_layer = model.forward_text_vision_numpy(
            input_ids=packed.tokens.cond_input_ids[:text_len],
            patch_tokens=patched.tokens[:, :patch_len, :],
            position_ids=position_ids,
            timestep=995.0,
            layer_count=1,
        )
        assert output_one_layer.layers_run == 1
        assert output_one_layer.und_hidden.shape == output_no_layers.und_hidden.shape
        assert output_one_layer.gen_hidden.shape == output_no_layers.gen_hidden.shape
        assert output_one_layer.pred_patch_tokens.shape == output_no_layers.pred_patch_tokens.shape
        assert np.isfinite(output_one_layer.pred_patch_tokens).all()
        assert not np.allclose(output_one_layer.pred_patch_tokens, output_no_layers.pred_patch_tokens)
    finally:
        model.weights.close()
    print("transformer forward checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
