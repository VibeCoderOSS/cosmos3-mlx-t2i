from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from .quantization import dequantize_affine_numpy


@dataclass(frozen=True)
class QuantizedWeight:
    name: str
    shape: tuple[int, ...]
    qweight: np.ndarray
    scales: np.ndarray
    biases: np.ndarray
    group_size: int
    bits: int

    def dequantize_numpy(self) -> np.ndarray:
        return dequantize_affine_numpy(
            self.qweight,
            original_shape=self.shape,
            scales=self.scales,
            biases=self.biases,
            group_size=self.group_size,
            bits=self.bits,
        )


class Q8TensorStore:
    def __init__(self, model_dir: str | Path, *, cache_mlx_quantized: bool = False):
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.manifest_path = self.model_dir / "mlx_manifest.json"
        if not self.manifest_path.exists():
            raise RuntimeError(f"Missing MLX manifest: {self.manifest_path}")
        self.manifest = json.loads(self.manifest_path.read_text())
        self.quantization = self.manifest.get("quantization", {})
        self._validate_q8()
        self.tensor_index: dict[str, dict[str, Any]] = self.manifest.get("tensors", {})
        self._open_shards: dict[str, Any] = {}
        self._array_cache: dict[str, np.ndarray] = {}
        self._quantized_cache: dict[str, QuantizedWeight] = {}
        self._mlx_array_cache: dict[str, Any] = {}
        self._mlx_quantized_cache: dict[str, tuple[Any, Any, Any]] = {}
        self.cache_mlx_quantized = cache_mlx_quantized

    def close(self) -> None:
        for shard in self._open_shards.values():
            shard.__exit__(None, None, None)
        self._open_shards.clear()
        self._array_cache.clear()
        self._quantized_cache.clear()
        self._mlx_array_cache.clear()
        self._mlx_quantized_cache.clear()

    def __enter__(self) -> "Q8TensorStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _validate_q8(self) -> None:
        if self.quantization.get("mode") != "affine":
            raise RuntimeError("Expected affine quantization manifest.")
        if int(self.quantization.get("bits", 0)) != 8:
            raise RuntimeError("Only Q8 manifests are supported.")
        if int(self.quantization.get("group_size", 0)) != 64:
            raise RuntimeError("Only group_size=64 manifests are supported.")

    @property
    def bits(self) -> int:
        return int(self.quantization["bits"])

    @property
    def group_size(self) -> int:
        return int(self.quantization["group_size"])

    def tensor_info(self, name: str) -> dict[str, Any]:
        try:
            return self.tensor_index[name]
        except KeyError as exc:
            raise KeyError(f"Tensor not found in manifest: {name}") from exc

    def _shard(self, filename: str):
        if filename not in self._open_shards:
            path = self.model_dir / filename
            if not path.exists():
                raise RuntimeError(f"Missing shard: {path}")
            opener = safe_open(path, framework="np")
            self._open_shards[filename] = opener.__enter__()
        return self._open_shards[filename]

    def get_array(self, name: str) -> np.ndarray:
        info = self.tensor_info(name)
        if info.get("quantized"):
            raise RuntimeError(f"Tensor is quantized; use get_quantized_weight: {name}")
        if name not in self._array_cache:
            self._array_cache[name] = np.array(self._shard(info["file"]).get_tensor(name), copy=False)
        return self._array_cache[name]

    def get_mlx_array(self, name: str):
        import mlx.core as mx

        if name not in self._mlx_array_cache:
            self._mlx_array_cache[name] = mx.array(self.get_array(name))
        return self._mlx_array_cache[name]

    def set_cache_mlx_quantized(self, enabled: bool) -> None:
        self.cache_mlx_quantized = enabled
        if not enabled:
            self._mlx_quantized_cache.clear()

    def get_rows(self, name: str, row_indices: np.ndarray | list[int]) -> np.ndarray:
        info = self.tensor_info(name)
        if info.get("quantized"):
            raise RuntimeError(f"Tensor is quantized; use get_quantized_weight: {name}")
        if len(info.get("shape", [])) < 2:
            raise RuntimeError(f"Tensor is not row-addressable: {name}")
        rows = np.asarray(row_indices, dtype=np.int64).reshape(-1)
        shape = tuple(int(dim) for dim in info["shape"])
        if rows.size == 0:
            return np.empty((0, *shape[1:]), dtype=np.float32)
        if np.any(rows < 0) or np.any(rows >= shape[0]):
            raise IndexError(f"Row index out of range for {name}: shape={shape}, rows={rows.tolist()}")
        tensor_slice = self._shard(info["file"]).get_slice(name)
        return np.concatenate([np.array(tensor_slice[int(row) : int(row) + 1], copy=False) for row in rows], axis=0)

    def get_quantized_weight(self, name: str) -> QuantizedWeight:
        info = self.tensor_info(name)
        if not info.get("quantized"):
            raise RuntimeError(f"Tensor is not quantized: {name}")
        if name in self._quantized_cache:
            return self._quantized_cache[name]
        shard = self._shard(info["file"])
        weight = QuantizedWeight(
            name=name,
            shape=tuple(int(dim) for dim in info["shape"]),
            qweight=np.array(shard.get_tensor(info["qweight"]), copy=False),
            scales=np.array(shard.get_tensor(info["scales"]), copy=False),
            biases=np.array(shard.get_tensor(info["biases"]), copy=False),
            group_size=self.group_size,
            bits=self.bits,
        )
        self._quantized_cache[name] = weight
        return weight

    def linear_numpy(self, x: np.ndarray, weight_name: str) -> np.ndarray:
        weight = self.get_quantized_weight(weight_name).dequantize_numpy()
        return x.astype(np.float32) @ weight.astype(np.float32).T

    def quantized_linear_mlx(self, x, weight_name: str):
        import mlx.core as mx

        weight = self.get_quantized_weight(weight_name)
        if self.cache_mlx_quantized:
            if weight_name not in self._mlx_quantized_cache:
                self._mlx_quantized_cache[weight_name] = (
                    mx.array(weight.qweight),
                    mx.array(weight.scales),
                    mx.array(weight.biases),
                )
            qweight, scales, biases = self._mlx_quantized_cache[weight_name]
        else:
            qweight = mx.array(weight.qweight)
            scales = mx.array(weight.scales)
            biases = mx.array(weight.biases)
        return mx.quantized_matmul(
            x,
            qweight,
            scales,
            biases,
            transpose=True,
            group_size=weight.group_size,
            bits=weight.bits,
            mode="affine",
        )

    def layer_count(self) -> int:
        layer_ids = set()
        for name in self.tensor_index:
            if not name.startswith("layers."):
                continue
            parts = name.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                layer_ids.add(int(parts[1]))
        return max(layer_ids) + 1 if layer_ids else 0

    def summary(self) -> dict[str, Any]:
        quantized = sum(1 for info in self.tensor_index.values() if info.get("quantized"))
        non_quantized = len(self.tensor_index) - quantized
        return {
            "model_dir": str(self.model_dir),
            "weight_files": len(self.manifest.get("weight_files", [])),
            "tensors": len(self.tensor_index),
            "quantized_tensors": quantized,
            "non_quantized_tensors": non_quantized,
            "layer_count": self.layer_count(),
            "quantization": self.quantization,
            "skipped_weight_files": self.manifest.get("skipped_weight_files", []),
        }
