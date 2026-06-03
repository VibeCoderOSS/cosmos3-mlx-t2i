from __future__ import annotations

import os

from cosmos_mlx.prompt import pack_prompt, tokenize_prompt


def main() -> int:
    model_dir = os.environ.get("COSMOS_TEST_MODEL_DIR", "models/cosmos3-super-q8")
    prompt = "A clean robotics laboratory with a metallic robot arm."
    tokens = tokenize_prompt(model_dir, prompt, height=720, width=1280, num_frames=1)
    explicit_no_system = tokenize_prompt(model_dir, prompt, height=720, width=1280, num_frames=1, use_system_prompt=False)
    explicit_system = tokenize_prompt(model_dir, prompt, height=720, width=1280, num_frames=1, use_system_prompt=True)
    assert tokens.cond_input_ids == explicit_no_system.cond_input_ids
    assert tokens.cond_input_ids != explicit_system.cond_input_ids
    assert tokens.cond_input_ids[-2] == tokens.eos_token_id
    assert tokens.cond_input_ids[-1] == tokens.start_of_generation_id
    assert tokens.uncond_input_ids[-2] == tokens.eos_token_id
    assert tokens.uncond_input_ids[-1] == tokens.start_of_generation_id
    assert "This image is of 720x1280 resolution." in tokens.cond_text
    assert "This image is not of 720x1280 resolution." in tokens.uncond_text

    packed = pack_prompt(model_dir, prompt, height=720, width=1280)
    assert packed.cond_packed.sequence_length == len(tokens.cond_input_ids) + 920
    assert packed.uncond_packed.sequence_length == len(tokens.uncond_input_ids) + 920
    assert packed.cond_packed.position_ids.shape[0] == 3

    json_prompt = '{"comprehensive_t2i_caption":"A clean robotics laboratory.","resolution":{"H":720,"W":1280}}'
    json_tokens = tokenize_prompt(model_dir, json_prompt, height=720, width=1280, num_frames=1)
    assert json_tokens.cond_text == json_prompt
    assert json_tokens.uncond_text == ""
    assert "This image is of 720x1280 resolution." not in json_tokens.cond_text
    assert json_tokens.cond_input_ids[-2] == json_tokens.eos_token_id
    assert json_tokens.cond_input_ids[-1] == json_tokens.start_of_generation_id
    print("prompt pack checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
