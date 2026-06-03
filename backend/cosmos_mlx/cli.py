from __future__ import annotations

import argparse
import json
import sys

from .converter import ConvertOptions, convert_model
from .env import collect_status
from .inference import GenerateOptions, generate_image
from .model import Cosmos3T2IModel
from .prompt import pack_prompt


def emit(message: dict) -> None:
    print(json.dumps(message, ensure_ascii=True), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cosmos_mlx")
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser("status")
    status.add_argument("--json", action="store_true", help="Emit machine-readable status.")

    convert = sub.add_parser("convert")
    convert.add_argument("--model-id", default="nvidia/Cosmos3-Super-Text2Image")
    convert.add_argument("--source", default=None, help="Local Hugging Face snapshot folder.")
    convert.add_argument("--output", required=True, help="Destination folder for MLX weights.")
    convert.add_argument("--cache-dir", default="models/hf-cache", help="Workspace-local Hugging Face cache.")
    convert.add_argument("--bits", type=int, default=8, help=argparse.SUPPRESS)
    convert.add_argument("--group-size", type=int, default=64)
    convert.add_argument("--include-vae", action="store_true")

    generate = sub.add_parser("generate")
    generate.add_argument("--model-path", required=True)
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--negative-prompt", default=None)
    generate.add_argument("--output", required=True)
    generate.add_argument("--height", type=int, default=1024)
    generate.add_argument("--width", type=int, default=1024)
    generate.add_argument("--steps", type=int, default=60)
    generate.add_argument("--guidance", type=float, default=4.0)
    generate.add_argument("--seed", type=int, default=1143)
    generate.add_argument("--enable-mlx-generation", action="store_true", dest="enable_mlx_generation")
    generate.add_argument("--enable-experimental-mlx", action="store_true", dest="enable_mlx_generation", help=argparse.SUPPRESS)
    generate.add_argument("--layer-count", type=int, default=None)
    generate.add_argument("--preflight-only", action="store_true")
    generate.add_argument(
        "--cache-qweights",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep quantized MLX weight arrays resident across denoising steps.",
    )

    inspect = sub.add_parser("inspect")
    inspect.add_argument("--model-path", default="models/cosmos3-super-q8")

    prompt_pack = sub.add_parser("prompt-pack")
    prompt_pack.add_argument("--model-path", default="models/cosmos3-super-q8")
    prompt_pack.add_argument("--prompt", required=True)
    prompt_pack.add_argument("--negative-prompt", default=None)
    prompt_pack.add_argument("--height", type=int, default=1024)
    prompt_pack.add_argument("--width", type=int, default=1024)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "status":
        status = collect_status()
        if args.json:
            print(json.dumps(status, ensure_ascii=True, indent=2))
        else:
            print(json.dumps(status, ensure_ascii=True))
        return 0 if status["backend_ok"] else 2

    if args.command == "convert":
        options = ConvertOptions(
            model_id=args.model_id,
            source=args.source,
            output=args.output,
            cache_dir=args.cache_dir,
            bits=args.bits,
            group_size=args.group_size,
            include_vae=args.include_vae,
        )
        try:
            convert_model(options, emit)
        except Exception as exc:
            emit({"type": "log", "level": "error", "message": str(exc)})
            return 1
        return 0

    if args.command == "generate":
        options = GenerateOptions(
            model_path=args.model_path,
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            output=args.output,
            height=args.height,
            width=args.width,
            steps=args.steps,
            guidance=args.guidance,
            seed=args.seed,
            enable_mlx_generation=args.enable_mlx_generation,
            layer_count=args.layer_count,
            preflight_only=args.preflight_only,
            cache_qweights=args.cache_qweights,
        )
        try:
            image_path = generate_image(options, emit)
        except Exception as exc:
            emit({"type": "log", "level": "error", "message": str(exc)})
            return 1
        emit({"type": "image", "path": image_path})
        return 0

    if args.command == "inspect":
        model = Cosmos3T2IModel.from_q8_model_dir(args.model_path)
        try:
            print(json.dumps(model.summary(), ensure_ascii=True, indent=2))
        finally:
            if model.weights:
                model.weights.close()
        return 0

    if args.command == "prompt-pack":
        packed = pack_prompt(
            args.model_path,
            args.prompt,
            negative_prompt=args.negative_prompt,
            height=args.height,
            width=args.width,
        )
        print(
            json.dumps(
                {
                    "cond_tokens": len(packed.tokens.cond_input_ids),
                    "uncond_tokens": len(packed.tokens.uncond_input_ids),
                    "cond_sequence_length": packed.cond_packed.sequence_length,
                    "uncond_sequence_length": packed.uncond_packed.sequence_length,
                    "vision_tokens": packed.cond_packed.vision.num_vision_tokens,
                    "cond_text": packed.tokens.cond_text,
                    "uncond_text": packed.tokens.uncond_text,
                },
                ensure_ascii=True,
                indent=2,
            )
        )
        return 0

    parser.print_help(sys.stderr)
    return 2
