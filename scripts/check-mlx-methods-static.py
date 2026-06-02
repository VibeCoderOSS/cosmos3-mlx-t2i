from __future__ import annotations

import inspect

from cosmos_mlx.denoising import denoise_image_cfg_step_mlx, denoise_image_loop_mlx, predict_image_velocity_mlx
from cosmos_mlx.latents import patchify_latents_mlx, unpatchify_latents_mlx
from cosmos_mlx.layers import AttentionProjections, Cosmos3DecoderLayer
from cosmos_mlx.model import Cosmos3T2IModel
from cosmos_mlx.scheduler import Cosmos3UniPCScheduler
from cosmos_mlx.vae import (
    WanVAEStore,
    causal_conv3d_mlx,
    conv2d_mlx,
    conv3d_mlx,
    nearest_2d_upsample_mlx,
    save_vae_image_mlx,
    unpatchify_video_mlx,
    vae_rms_norm_mlx,
    vae_video_frame_to_uint8_mlx,
)


def main() -> int:
    for cls, method_names in (
        (
            AttentionProjections,
            (
                "project_qkv_mlx",
                "self_attention_mlx",
            ),
        ),
        (
            Cosmos3DecoderLayer,
            (
                "forward_mlx",
            ),
        ),
        (
            Cosmos3T2IModel,
            (
                "token_embeddings_mlx",
                "rotary_embeddings_mlx",
                "project_in_mlx",
                "project_out_mlx",
                "decoder_layer_mlx",
                "predict_patch_tokens_mlx",
                "forward_text_vision_mlx",
            ),
        ),
        (
            Cosmos3UniPCScheduler,
            (
                "convert_flow_prediction_mlx",
                "first_order_step_mlx",
                "step_mlx",
            ),
        ),
        (
            WanVAEStore,
            (
                "get_mlx_array",
                "denormalize_latents_mlx",
                "post_quant_conv_mlx",
                "decoder_conv_in_mlx",
                "decode_initial_mlx",
                "residual_block_mlx",
                "decoder_mid_block_mlx",
                "residual_up_block_mlx",
                "decoder_output_head_mlx",
                "unpatchify_output_mlx",
                "postprocess_image_mlx",
                "decode_partial_mlx",
                "decode_mlx",
            ),
        ),
    ):
        for method_name in method_names:
            method = getattr(cls, method_name, None)
            assert callable(method), f"missing {cls.__name__}.{method_name}"
    for function in (
        patchify_latents_mlx,
        unpatchify_latents_mlx,
        predict_image_velocity_mlx,
        denoise_image_cfg_step_mlx,
        denoise_image_loop_mlx,
        conv2d_mlx,
        conv3d_mlx,
        causal_conv3d_mlx,
        nearest_2d_upsample_mlx,
        unpatchify_video_mlx,
        vae_rms_norm_mlx,
        vae_video_frame_to_uint8_mlx,
        save_vae_image_mlx,
    ):
        assert callable(function), f"missing {function.__name__}"
    assert "patchify_latents_mlx" in inspect.getsource(predict_image_velocity_mlx)
    assert "model.forward_text_vision_mlx" in inspect.getsource(predict_image_velocity_mlx)
    assert "scheduler.step_mlx" in inspect.getsource(denoise_image_cfg_step_mlx)
    assert "decode_partial_mlx" in inspect.getsource(WanVAEStore.decode_mlx)
    assert "decoder_output_head_mlx" in inspect.getsource(WanVAEStore.decode_mlx)
    assert "unpatchify_output_mlx" in inspect.getsource(WanVAEStore.decode_mlx)
    assert "mx.conv3d" in inspect.getsource(conv3d_mlx)
    assert "mx.conv2d" in inspect.getsource(conv2d_mlx)
    assert "vae_video_frame_to_uint8_mlx" in inspect.getsource(save_vae_image_mlx)
    print("mlx method static checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
