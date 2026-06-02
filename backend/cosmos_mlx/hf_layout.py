from __future__ import annotations

import json
from pathlib import Path


REQUIRED_REPO_FILES = [
    "model_index.json",
    "config.json",
    "model.safetensors.index.json",
]


def resolve_source(model_id: str, source: str | None, cache_dir: str | None = None) -> Path:
    if source:
        return Path(source).expanduser().resolve()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required when no local --source folder is provided.") from exc

    cache = Path(cache_dir).expanduser().resolve() if cache_dir else None
    return Path(
        snapshot_download(
            model_id,
            cache_dir=str(cache) if cache else None,
            allow_patterns=[
                "*.json",
                "*.txt",
                "tokenizer*",
                "merges.txt",
                "vocab.json",
                "scheduler/*",
                "text_tokenizer/*",
                "transformer/*.json",
                "transformer/*.safetensors",
                "vae/*.json",
                "vae/*.safetensors",
            ],
            ignore_patterns=[
                "vision_encoder/*",
                "sound_tokenizer/*",
            ],
        )
    ).resolve()


def validate_source(source: Path) -> None:
    missing = [name for name in REQUIRED_REPO_FILES if not (source / name).exists()]
    if missing:
        raise RuntimeError(f"Model source is missing required files: {', '.join(missing)}")


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_weight_index(source: Path) -> dict:
    return read_json(source / "model.safetensors.index.json")


def unique_weight_files(weight_index: dict, include_prefixes: tuple[str, ...] | None = None) -> list[str]:
    weight_map = weight_index.get("weight_map", {})
    files = set(weight_map.values())
    if include_prefixes:
        files = {name for name in files if name.startswith(include_prefixes)}
    return sorted(files)
