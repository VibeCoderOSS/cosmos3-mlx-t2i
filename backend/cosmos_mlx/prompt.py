from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .packing import PackedT2ISequence, pack_t2i_sequence


SYSTEM_PROMPT_IMAGE = "You are a helpful assistant who will generate images from a give prompt."


@dataclass(frozen=True)
class TokenizedPrompt:
    cond_input_ids: list[int]
    uncond_input_ids: list[int]
    cond_text: str
    uncond_text: str
    eos_token_id: int
    start_of_generation_id: int


@dataclass(frozen=True)
class PackedPrompt:
    tokens: TokenizedPrompt
    cond_packed: PackedT2ISequence
    uncond_packed: PackedT2ISequence


def load_text_tokenizer(model_dir: str | Path):
    from transformers import AutoTokenizer

    model_path = Path(model_dir).expanduser().resolve()
    tokenizer_dir = model_path / "text_tokenizer"
    if not tokenizer_dir.exists():
        tokenizer_dir = model_path
    return AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)


def append_sentence(base: str, addition: str) -> str:
    base = base.rstrip(".")
    return f"{base}. {addition}" if base else addition


def is_json_prompt(text: str) -> bool:
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return False
    try:
        json.loads(stripped)
    except json.JSONDecodeError:
        return False
    return True


def prompt_with_templates(
    text: str,
    *,
    height: int,
    width: int,
    num_frames: int = 1,
    fps: float = 24.0,
    is_negative: bool = False,
    add_resolution_template: bool = True,
    add_duration_template: bool = True,
) -> str:
    is_image = num_frames == 1
    if not is_image and add_duration_template:
        if is_negative:
            text = append_sentence(text, f"The video is not {num_frames / fps:.1f} seconds long and is not of {fps:.0f} FPS.")
        else:
            text = append_sentence(text, f"The video is {num_frames / fps:.1f} seconds long and is of {fps:.0f} FPS.")
    if add_resolution_template:
        if is_image:
            addition = f"This image is {'not ' if is_negative else ''}of {height}x{width} resolution."
        else:
            addition = f"This video is {'not ' if is_negative else ''}of {height}x{width} resolution."
        text = append_sentence(text, addition)
    return text


def tokenize_prompt(
    model_dir: str | Path,
    prompt: str,
    *,
    negative_prompt: str | None = None,
    height: int = 1024,
    width: int = 1024,
    num_frames: int = 1,
    fps: float = 24.0,
    use_system_prompt: bool = False,
    add_resolution_template: bool = True,
    add_duration_template: bool = True,
) -> TokenizedPrompt:
    tokenizer = load_text_tokenizer(model_dir)
    if negative_prompt is None:
        negative_prompt = ""
    start_of_generation_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    eos_token_id = int(tokenizer.eos_token_id)
    if start_of_generation_id is None or start_of_generation_id < 0:
        raise RuntimeError("Tokenizer is missing <|vision_start|>.")
    cond_is_json = is_json_prompt(prompt)
    uncond_is_json = is_json_prompt(negative_prompt)
    use_cond_templates = not cond_is_json
    use_uncond_templates = not (cond_is_json or uncond_is_json)

    def encode(text: str) -> list[int]:
        conversations = []
        if use_system_prompt:
            conversations.append({"role": "system", "content": SYSTEM_PROMPT_IMAGE})
        conversations.append({"role": "user", "content": text})
        encoding = tokenizer.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            add_vision_id=False,
            return_dict=True,
        )
        return list(encoding.input_ids) + [eos_token_id, int(start_of_generation_id)]

    cond_text = prompt_with_templates(
        prompt,
        height=height,
        width=width,
        num_frames=num_frames,
        fps=fps,
        is_negative=False,
        add_resolution_template=add_resolution_template and use_cond_templates,
        add_duration_template=add_duration_template and use_cond_templates,
    )
    uncond_text = prompt_with_templates(
        negative_prompt,
        height=height,
        width=width,
        num_frames=num_frames,
        fps=fps,
        is_negative=True,
        add_resolution_template=add_resolution_template and use_uncond_templates,
        add_duration_template=add_duration_template and use_uncond_templates,
    )
    return TokenizedPrompt(
        cond_input_ids=encode(cond_text),
        uncond_input_ids=encode(uncond_text),
        cond_text=cond_text,
        uncond_text=uncond_text,
        eos_token_id=eos_token_id,
        start_of_generation_id=int(start_of_generation_id),
    )


def pack_prompt(
    model_dir: str | Path,
    prompt: str,
    *,
    negative_prompt: str | None = None,
    height: int = 1024,
    width: int = 1024,
    num_frames: int = 1,
    fps: float = 24.0,
) -> PackedPrompt:
    if num_frames != 1:
        raise RuntimeError("This MLX port currently supports image-only num_frames=1.")
    tokens = tokenize_prompt(
        model_dir,
        prompt,
        negative_prompt=negative_prompt,
        height=height,
        width=width,
        num_frames=num_frames,
        fps=fps,
    )
    return PackedPrompt(
        tokens=tokens,
        cond_packed=pack_t2i_sequence(tokens.cond_input_ids, height=height, width=width),
        uncond_packed=pack_t2i_sequence(tokens.uncond_input_ids, height=height, width=width),
    )
