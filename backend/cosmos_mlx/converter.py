from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .hf_layout import load_weight_index, read_json, resolve_source, unique_weight_files, validate_source
from .quantization import quantize_affine_numpy
from .safetensor_reader import iter_safetensor_records


Emit = Callable[[dict], None]


@dataclass(frozen=True)
class ConvertOptions:
    model_id: str
    source: str | None
    output: str
    cache_dir: str | None = "models/hf-cache"
    bits: int = 8
    group_size: int = 64
    include_vae: bool = True


def ensure_conversion_dependencies() -> None:
    missing = []
    for module in ("safetensors", "numpy"):
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    if missing:
        raise RuntimeError(
            "Missing conversion dependencies: "
            + ", ".join(missing)
            + ". Install backend/requirements.txt in a Python virtual environment."
        )


def validate_q8_options(options: ConvertOptions) -> None:
    if options.bits != 8:
        raise RuntimeError("Only Q8 conversion is supported for this port.")
    if options.group_size != 64:
        raise RuntimeError("Only Q8 group_size=64 is supported for this port.")


def is_quantizable_weight(name: str, shape: tuple[int, ...], group_size: int) -> bool:
    if len(shape) != 2:
        return False
    if shape[-1] % group_size != 0:
        return False
    if not name.endswith(".weight"):
        return False
    if "embed" in name:
        return False
    return any(
        marker in name
        for marker in (
            "self_attn",
            "mlp",
            "proj",
            "to_q",
            "to_k",
            "to_v",
            "to_out",
            "to_add_out",
            "gate_proj",
            "up_proj",
            "down_proj",
        )
    )


def copy_small_repo_files(source: Path, output: Path, include_vae: bool) -> None:
    for name in (
        "model_index.json",
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ):
        src = source / name
        if src.exists():
            shutil.copy2(src, output / name)

    for folder in ("scheduler", "text_tokenizer"):
        src = source / folder
        if src.exists():
            shutil.copytree(src, output / folder, dirs_exist_ok=True)

    if include_vae:
        src = source / "vae"
        if src.exists():
            shutil.copytree(src, output / "vae", dirs_exist_ok=True)


def convert_model(options: ConvertOptions, emit: Emit) -> None:
    validate_q8_options(options)
    ensure_conversion_dependencies()

    from safetensors.numpy import save_file

    source = resolve_source(options.model_id, options.source, options.cache_dir)
    validate_source(source)
    output = Path(options.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    emit({"type": "progress", "stage": "layout", "message": f"Using source {source}"})
    copy_small_repo_files(source, output, options.include_vae)

    weight_index = load_weight_index(source)
    include_prefixes = ("transformer/", "vae/") if options.include_vae else ("transformer/",)
    files = unique_weight_files(weight_index, include_prefixes=include_prefixes)
    if not files:
        raise RuntimeError(f"No matching safetensors shards found for prefixes: {', '.join(include_prefixes)}")
    skipped_files = sorted(set(unique_weight_files(weight_index)) - set(files))
    manifest = {
        "format": "cosmos3-mlx-qweight",
        "version": 1,
        "model_id": options.model_id,
        "source": str(source),
        "quantization": {
            "mode": "affine",
            "bits": options.bits,
            "group_size": options.group_size,
            "scope": "linear_weights_only",
            "backend": "numpy",
        },
        "model_config": read_json(source / "config.json"),
        "weight_files": [],
        "skipped_weight_files": skipped_files,
        "tensors": {},
        "inference_ready": True,
        "inference_note": (
            "Q8 MLX generation path is enabled. Quality defaults use 1024x1024, "
            "60 steps, guidance 4 on M4 Max; lower-step preview runs are faster but noisy."
        ),
    }

    for index, relative_file in enumerate(files, start=1):
        src_file = source / relative_file
        if not src_file.exists():
            raise RuntimeError(f"Missing shard: {src_file}")
        shard_name = f"model-{index:05d}-of-{len(files):05d}.safetensors"
        dst_file = output / shard_name
        emit({"type": "progress", "stage": "convert", "message": f"{relative_file} -> {shard_name}"})
        converted = {}
        for record in iter_safetensor_records(src_file):
            name = record.name
            array = record.array
            shape = record.shape
            if is_quantizable_weight(name, shape, options.group_size):
                q_weight, scales, biases = quantize_affine_numpy(
                    array,
                    group_size=options.group_size,
                    bits=options.bits,
                )
                converted[f"{name}.qweight"] = q_weight
                converted[f"{name}.scales"] = scales
                converted[f"{name}.biases"] = biases
                manifest["tensors"][name] = {
                    "file": shard_name,
                    "shape": shape,
                    "source_dtype": record.dtype,
                    "quantized": True,
                    "qweight": f"{name}.qweight",
                    "scales": f"{name}.scales",
                    "biases": f"{name}.biases",
                }
            else:
                converted[name] = normalize_unquantized_tensor(array)
                manifest["tensors"][name] = {
                    "file": shard_name,
                    "shape": shape,
                    "source_dtype": record.dtype,
                    "quantized": False,
                }
        save_file(converted, str(dst_file))
        manifest["weight_files"].append(shard_name)

    with (output / "mlx_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=True, indent=2)

    emit({"type": "progress", "stage": "done", "message": f"Wrote MLX manifest to {output / 'mlx_manifest.json'}"})


def normalize_unquantized_tensor(array):
    if array.dtype == "float32":
        return array.astype("float16")
    return array
