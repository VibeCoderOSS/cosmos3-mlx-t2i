from __future__ import annotations

import json
import sys
from pathlib import Path

from safetensors import safe_open


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv[1:]
    model_dir = Path(argv[0] if argv else "models/cosmos3-super-q8")
    manifest_path = model_dir / "mlx_manifest.json"
    if not manifest_path.exists():
        print(f"missing manifest: {manifest_path}", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text())
    weight_files = manifest.get("weight_files", [])
    missing = [name for name in weight_files if not (model_dir / name).exists()]
    if missing:
        print(f"missing converted shards: {missing[:5]}", file=sys.stderr)
        return 1

    quantized = sum(1 for item in manifest["tensors"].values() if item.get("quantized"))
    non_quantized = sum(1 for item in manifest["tensors"].values() if not item.get("quantized"))

    first_quantized = next(name for name, item in manifest["tensors"].items() if item.get("quantized"))
    first_info = manifest["tensors"][first_quantized]
    with safe_open(model_dir / first_info["file"], framework="np") as handle:
        q_shape = handle.get_tensor(first_info["qweight"]).shape
        scales_shape = handle.get_tensor(first_info["scales"]).shape
        biases_shape = handle.get_tensor(first_info["biases"]).shape

    print(json.dumps({
        "model_dir": str(model_dir),
        "weight_files": len(weight_files),
        "quantized_tensors": quantized,
        "non_quantized_tensors": non_quantized,
        "first_quantized_tensor": first_quantized,
        "first_qweight_shape": q_shape,
        "first_scales_shape": scales_shape,
        "first_biases_shape": biases_shape,
        "skipped_weight_files": manifest.get("skipped_weight_files", []),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
