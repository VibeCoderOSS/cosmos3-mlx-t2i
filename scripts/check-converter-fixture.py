from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from cosmos_mlx.converter import ConvertOptions, convert_model


def write_fixture(root: Path) -> None:
    if root.exists():
        shutil.rmtree(root)
    (root / "transformer").mkdir(parents=True)
    (root / "model_index.json").write_text(json.dumps({"_class_name": "Cosmos3OmniDiffusersPipeline"}))
    (root / "config.json").write_text(json.dumps({"model_type": "cosmos3_omni"}))
    weight_map = {
        "embed_tokens.weight": "transformer/test.safetensors",
        "layers.0.self_attn.to_q.weight": "transformer/test.safetensors",
        "layers.0.self_attn.to_k.weight": "transformer/test.safetensors",
        "layers.0.self_attn.to_v.weight": "transformer/test.safetensors",
        "layers.0.self_attn.to_out.weight": "transformer/test.safetensors",
        "layers.0.self_attn.add_q_proj.weight": "transformer/test.safetensors",
        "layers.0.self_attn.add_k_proj.weight": "transformer/test.safetensors",
        "layers.0.self_attn.add_v_proj.weight": "transformer/test.safetensors",
        "layers.0.self_attn.to_add_out.weight": "transformer/test.safetensors",
        "layers.0.self_attn.norm_q.weight": "transformer/test.safetensors",
        "layers.0.self_attn.norm_k.weight": "transformer/test.safetensors",
        "layers.0.self_attn.norm_added_q.weight": "transformer/test.safetensors",
        "layers.0.self_attn.norm_added_k.weight": "transformer/test.safetensors",
        "layers.0.mlp.gate_proj.weight": "transformer/test.safetensors",
        "layers.0.mlp.up_proj.weight": "transformer/test.safetensors",
        "layers.0.mlp.down_proj.weight": "transformer/test.safetensors",
        "layers.0.mlp_moe_gen.gate_proj.weight": "transformer/test.safetensors",
        "layers.0.mlp_moe_gen.up_proj.weight": "transformer/test.safetensors",
        "layers.0.mlp_moe_gen.down_proj.weight": "transformer/test.safetensors",
        "layers.0.input_layernorm.weight": "transformer/test.safetensors",
        "layers.0.input_layernorm_moe_gen.weight": "transformer/test.safetensors",
        "layers.0.post_attention_layernorm.weight": "transformer/test.safetensors",
        "layers.0.post_attention_layernorm_moe_gen.weight": "transformer/test.safetensors",
    }
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}))
    save_file(
        {
            "embed_tokens.weight": np.arange(5 * 64, dtype=np.float32).reshape(5, 64) / 100,
            "layers.0.self_attn.to_q.weight": np.arange(256 * 64, dtype=np.float32).reshape(256, 64) / 64,
            "layers.0.self_attn.to_k.weight": np.arange(64 * 64, dtype=np.float32).reshape(64, 64) / 128,
            "layers.0.self_attn.to_v.weight": np.arange(64 * 64, dtype=np.float32).reshape(64, 64) / 256,
            "layers.0.self_attn.to_out.weight": np.arange(64 * 256, dtype=np.float32).reshape(64, 256) / 512,
            "layers.0.self_attn.add_q_proj.weight": np.arange(256 * 64, dtype=np.float32).reshape(256, 64) / 1024,
            "layers.0.self_attn.add_k_proj.weight": np.arange(64 * 64, dtype=np.float32).reshape(64, 64) / 2048,
            "layers.0.self_attn.add_v_proj.weight": np.arange(64 * 64, dtype=np.float32).reshape(64, 64) / 4096,
            "layers.0.self_attn.to_add_out.weight": np.arange(64 * 256, dtype=np.float32).reshape(64, 256) / 8192,
            "layers.0.self_attn.norm_q.weight": np.ones((64,), dtype=np.float32),
            "layers.0.self_attn.norm_k.weight": np.ones((64,), dtype=np.float32),
            "layers.0.self_attn.norm_added_q.weight": np.ones((64,), dtype=np.float32),
            "layers.0.self_attn.norm_added_k.weight": np.ones((64,), dtype=np.float32),
            "layers.0.mlp.gate_proj.weight": np.arange(128 * 64, dtype=np.float32).reshape(128, 64) / 512,
            "layers.0.mlp.up_proj.weight": np.arange(128 * 64, dtype=np.float32).reshape(128, 64) / 1024,
            "layers.0.mlp.down_proj.weight": np.arange(64 * 128, dtype=np.float32).reshape(64, 128) / 2048,
            "layers.0.mlp_moe_gen.gate_proj.weight": np.arange(128 * 64, dtype=np.float32).reshape(128, 64) / 4096,
            "layers.0.mlp_moe_gen.up_proj.weight": np.arange(128 * 64, dtype=np.float32).reshape(128, 64) / 8192,
            "layers.0.mlp_moe_gen.down_proj.weight": np.arange(64 * 128, dtype=np.float32).reshape(64, 128) / 16384,
            "layers.0.input_layernorm.weight": np.ones((64,), dtype=np.float32),
            "layers.0.input_layernorm_moe_gen.weight": np.ones((64,), dtype=np.float32),
            "layers.0.post_attention_layernorm.weight": np.ones((64,), dtype=np.float32),
            "layers.0.post_attention_layernorm_moe_gen.weight": np.ones((64,), dtype=np.float32),
        },
        str(root / "transformer/test.safetensors"),
    )


def main() -> int:
    source = Path("/private/tmp/cosmos3_converter_fixture_source")
    output = Path("/private/tmp/cosmos3_converter_fixture_q8")
    if output.exists():
        shutil.rmtree(output)
    write_fixture(source)

    events: list[dict] = []
    convert_model(
        ConvertOptions(
            model_id="fixture/cosmos",
            source=str(source),
            output=str(output),
            cache_dir=None,
            bits=8,
            group_size=64,
            include_vae=False,
        ),
        events.append,
    )

    manifest = json.loads((output / "mlx_manifest.json").read_text())
    tensor = manifest["tensors"]["layers.0.self_attn.to_q.weight"]
    assert tensor["quantized"] is True
    assert manifest["quantization"]["backend"] == "numpy"
    shard = output / tensor["file"]
    with safe_open(shard, framework="np") as handle:
        assert handle.get_tensor(tensor["qweight"]).shape == (256, 16)
        assert handle.get_tensor(tensor["scales"]).shape == (256, 1)
        assert handle.get_tensor(tensor["biases"]).shape == (256, 1)
        assert handle.get_tensor("layers.0.input_layernorm.weight").shape == (64,)
    assert any(event.get("stage") == "done" for event in events)
    print("converter fixture checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
