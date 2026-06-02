from __future__ import annotations

from cosmos_mlx.model import Cosmos3T2IModel


def main() -> int:
    model = Cosmos3T2IModel.from_q8_model_dir("models/cosmos3-super-q8")
    try:
        assert model.weights.tensor_info(model.top_blocks.norm.weight_name)["quantized"] is False
        assert model.weights.tensor_info(model.top_blocks.norm_moe_gen.weight_name)["quantized"] is False
        for layer_idx in (0, 1, 63):
            blocks = model.layer_blocks(layer_idx)
            for tensor_name in (
                blocks.und_input_norm.weight_name,
                blocks.gen_input_norm.weight_name,
                blocks.und_post_attention_norm.weight_name,
                blocks.gen_post_attention_norm.weight_name,
            ):
                assert model.weights.tensor_info(tensor_name)["quantized"] is False
            for tensor_name in (
                blocks.und_mlp.gate.weight_name,
                blocks.und_mlp.up.weight_name,
                blocks.und_mlp.down.weight_name,
                blocks.gen_mlp.gate.weight_name,
                blocks.gen_mlp.up.weight_name,
                blocks.gen_mlp.down.weight_name,
            ):
                assert model.weights.tensor_info(tensor_name)["quantized"] is True
            for path in ("und", "gen"):
                attn = model.attention_projections(layer_idx, path)
                for tensor_name in (
                    attn.q_proj.weight_name,
                    attn.k_proj.weight_name,
                    attn.v_proj.weight_name,
                    attn.out_proj.weight_name,
                ):
                    assert model.weights.tensor_info(tensor_name)["quantized"] is True
                for tensor_name in (attn.q_norm.weight_name, attn.k_norm.weight_name):
                    assert model.weights.tensor_info(tensor_name)["quantized"] is False
        print("super layer structure checks ok")
    finally:
        model.weights.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
