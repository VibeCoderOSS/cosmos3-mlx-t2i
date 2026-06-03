from __future__ import annotations

from pathlib import Path

import numpy as np

from cosmos_mlx.vae import WanVAEStore, save_vae_image_numpy, vae_rms_norm_numpy, vae_video_frame_to_uint8_numpy


def main() -> int:
    vae = WanVAEStore("models/cosmos3-super-q8")
    summary = vae.summary()
    assert summary["z_dim"] == 48
    assert summary["out_channels"] == 12
    assert summary["decoder_base_dim"] == 256
    assert summary["scale_factor_spatial"] == 16
    assert summary["scale_factor_temporal"] == 4
    assert summary["latents_mean"] == 48
    assert summary["latents_std"] == 48
    assert summary["tensors"] == 196
    assert summary["decoder_tensors"] == 108
    assert summary["encoder_tensors"] == 84
    assert summary["has_post_quant_conv"] is True
    assert summary["has_decoder"] is True
    vae.validate_decoder_structure()
    post_quant_weight = vae.get_array("post_quant_conv.weight")
    decoder_in_weight = vae.get_array("decoder.conv_in.weight")
    assert post_quant_weight.shape == (48, 48, 1, 1, 1)
    assert decoder_in_weight.shape == (1024, 48, 3, 3, 3)
    assert post_quant_weight.dtype == np.float32
    assert decoder_in_weight.dtype == np.float32

    latents = np.ones((1, 48, 1, 4, 4), dtype=np.float32)
    denormalized = vae.denormalize_latents_numpy(latents)
    assert denormalized.shape == latents.shape
    assert np.isfinite(denormalized).all()
    assert not np.allclose(denormalized, latents)
    projected = vae.post_quant_conv_numpy(denormalized)
    assert projected.shape == latents.shape
    assert np.isfinite(projected).all()
    decoded_start = vae.decoder_conv_in_numpy(projected)
    assert decoded_start.shape == (1, 1024, 1, 4, 4)
    assert np.isfinite(decoded_start).all()
    decoded_start_from_helper = vae.decode_initial_numpy(latents)
    np.testing.assert_allclose(decoded_start_from_helper, decoded_start, rtol=1e-5, atol=1e-5)

    tiny_latents = np.ones((1, 48, 1, 1, 1), dtype=np.float32)
    tiny_start = vae.decode_initial_numpy(tiny_latents)
    assert tiny_start.shape == (1, 1024, 1, 1, 1)
    normed = vae_rms_norm_numpy(tiny_start, vae.get_array("decoder.mid_block.resnets.0.norm1.gamma"))
    assert normed.shape == tiny_start.shape
    assert np.isfinite(normed).all()
    mid_resnet = vae.decoder_mid_resnet_numpy(tiny_start, 0)
    assert mid_resnet.shape == tiny_start.shape
    assert np.isfinite(mid_resnet).all()
    assert not np.allclose(mid_resnet, tiny_start)
    mid_attn = vae.decoder_mid_attention_numpy(mid_resnet, 0)
    assert mid_attn.shape == mid_resnet.shape
    assert np.isfinite(mid_attn).all()
    assert not np.allclose(mid_attn, mid_resnet)
    mid_resnet_1 = vae.decoder_mid_resnet_numpy(mid_attn, 1)
    assert mid_resnet_1.shape == mid_attn.shape
    assert np.isfinite(mid_resnet_1).all()
    assert not np.allclose(mid_resnet_1, mid_attn)
    mid_from_helper = vae.decoder_mid_block_numpy(tiny_start)
    np.testing.assert_allclose(mid_from_helper, mid_resnet_1, rtol=1e-5, atol=1e-5)
    up0 = vae.residual_up_block_numpy(mid_resnet_1, 0, first_chunk=False)
    assert up0.shape == (1, 1024, 2, 2, 2)
    assert np.isfinite(up0).all()
    assert not np.allclose(up0[:, :, :1, :1, :1], mid_resnet_1)
    up0_first = vae.residual_up_block_numpy(mid_resnet_1, 0, first_chunk=True)
    assert up0_first.shape == (1, 1024, 1, 2, 2)
    assert np.isfinite(up0_first).all()
    partial = vae.decode_partial_numpy(tiny_latents, up_blocks=1, first_chunk=True)
    assert partial.shape == up0_first.shape
    np.testing.assert_allclose(partial, up0_first, rtol=1e-5, atol=1e-5)
    full_partial = vae.decode_partial_numpy(tiny_latents, up_blocks=4, first_chunk=True)
    assert full_partial.shape == (1, 256, 1, 8, 8)
    up1 = vae.residual_up_block_numpy(np.ones((1, 1024, 1, 1, 1), dtype=np.float32), 1, first_chunk=False)
    assert up1.shape == (1, 1024, 2, 2, 2)
    assert np.isfinite(up1).all()
    up2 = vae.residual_up_block_numpy(np.ones((1, 1024, 1, 1, 1), dtype=np.float32), 2)
    assert up2.shape == (1, 512, 1, 2, 2)
    assert np.isfinite(up2).all()
    up3 = vae.residual_up_block_numpy(np.ones((1, 512, 1, 1, 1), dtype=np.float32), 3)
    assert up3.shape == (1, 256, 1, 1, 1)
    assert np.isfinite(up3).all()
    tiny_head_input = np.ones((1, 256, 1, 1, 1), dtype=np.float32)
    tiny_head = vae.decoder_output_head_numpy(tiny_head_input)
    assert tiny_head.shape == (1, 12, 1, 1, 1)
    assert np.isfinite(tiny_head).all()
    unpatched = vae.unpatchify_output_numpy(tiny_head)
    assert unpatched.shape == (1, 3, 1, 2, 2)
    assert np.isfinite(unpatched).all()
    postprocess_fixture = np.array(
        [
            [
                [[[-1.0, 0.0], [1.0, 2.0]]],
                [[[-0.5, 0.5], [0.0, 1.0]]],
                [[[0.25, -1.5], [0.75, -0.25]]],
            ]
        ],
        dtype=np.float32,
    )
    frame = vae_video_frame_to_uint8_numpy(postprocess_fixture)
    assert frame.shape == (2, 2, 3)
    assert frame.dtype == np.uint8
    np.testing.assert_array_equal(frame[0, 0], np.array([0, 64, 159], dtype=np.uint8))
    np.testing.assert_array_equal(frame[0, 1], np.array([128, 191, 0], dtype=np.uint8))
    np.testing.assert_array_equal(frame[1, 0], np.array([255, 128, 223], dtype=np.uint8))
    np.testing.assert_array_equal(frame[1, 1], np.array([255, 255, 96], dtype=np.uint8))
    np.testing.assert_array_equal(vae.postprocess_image_numpy(postprocess_fixture), frame)
    saved = Path(save_vae_image_numpy(postprocess_fixture, "/private/tmp/cosmos3-vae-postprocess-check.png"))
    assert saved.exists()

    shape = vae.decode_shape(latents)
    assert shape.latent_shape == (1, 48, 1, 4, 4)
    assert shape.raw_decoder_shape == (1, 12, 1, 32, 32)
    assert shape.output_video_shape == (1, 3, 1, 64, 64)
    print("vae structure checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
