from __future__ import annotations

import numpy as np

from cosmos_mlx.denoising import denoise_image_loop_numpy, denoise_image_step_numpy
from cosmos_mlx.latents import prepare_image_latents
from cosmos_mlx.model import Cosmos3T2IModel
from cosmos_mlx.prompt import pack_prompt
from cosmos_mlx.scheduler import Cosmos3UniPCScheduler


def main() -> int:
    model_path = "models/cosmos3-super-q8"
    model = Cosmos3T2IModel.from_q8_model_dir(model_path)
    try:
        packed_prompt = pack_prompt(
            model_path,
            "A clean robotics laboratory with a metallic robot arm.",
            height=64,
            width=64,
        )
        latents = prepare_image_latents(height=64, width=64, seed=123)
        scheduler = Cosmos3UniPCScheduler.from_model_dir(model_path)
        schedule = scheduler.set_timesteps(2)
        state = scheduler.init_state()
        result = denoise_image_step_numpy(
            model=model,
            input_ids=packed_prompt.tokens.cond_input_ids,
            packed=packed_prompt.cond_packed,
            latents=latents.values,
            scheduler=scheduler,
            schedule=schedule,
            state=state,
            timestep=float(schedule.timesteps[0]),
            layer_count=0,
        )
        assert result.latents.shape == latents.values.shape
        assert result.velocity_latents.shape == latents.values.shape
        assert result.patch_tokens.shape == (1, 4, 192)
        assert result.pred_patch_tokens.shape == (1, 4, 192)
        assert result.transformer.layers_run == 0
        assert result.scheduler_step == 1
        assert np.isfinite(result.latents).all()
        assert np.isfinite(result.velocity_latents).all()
        assert not np.allclose(result.latents, latents.values)

        loop = denoise_image_loop_numpy(
            model=model,
            packed_prompt=packed_prompt,
            latents=latents.values,
            scheduler=scheduler,
            schedule=schedule,
            guidance=4.0,
            layer_count=0,
        )
        assert loop.latents.shape == latents.values.shape
        assert loop.scheduler_step == 2
        assert len(loop.steps) == 2
        assert loop.steps[0].uncond is not None
        assert loop.steps[0].guidance == 4.0
        assert loop.steps[0].velocity_latents.shape == latents.values.shape
        assert loop.steps[1].scheduler_step == 2
        assert np.isfinite(loop.latents).all()
        assert not np.allclose(loop.latents, latents.values)
    finally:
        model.weights.close()
    print("denoising step checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
