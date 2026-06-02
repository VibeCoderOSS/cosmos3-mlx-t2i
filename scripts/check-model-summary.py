from __future__ import annotations

from cosmos_mlx.model import Cosmos3T2IModel


def main() -> int:
    model = Cosmos3T2IModel.from_q8_model_dir("models/cosmos3-super-q8")
    summary = model.summary()
    assert summary["hidden_size"] == 5120
    assert summary["num_hidden_layers"] == 64
    assert summary["num_attention_heads"] == 64
    assert summary["num_key_value_heads"] == 8
    assert summary["latent_downsample_factor"] == 16
    assert summary["latent_patch_size"] == 2
    assert summary["rope_theta"] == 5000000.0
    assert summary["rope_axes_dim"] == (24, 20, 20)
    assert summary["weights"]["layer_count"] == 64
    assert summary["weights"]["quantized_tensors"] == 900
    model.weights.close()
    print("model summary checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
