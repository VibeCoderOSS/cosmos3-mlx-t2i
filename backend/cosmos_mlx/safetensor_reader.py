from __future__ import annotations

import json
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class TensorRecord:
    name: str
    dtype: str
    shape: tuple[int, ...]
    array: np.ndarray


@dataclass(frozen=True)
class TensorMetadata:
    name: str
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]


NUMPY_DTYPES = {
    "F64": np.dtype("<f8"),
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "I8": np.dtype("i1"),
    "U8": np.dtype("u1"),
    "BOOL": np.dtype("?"),
}


def read_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as handle:
        header_size_bytes = handle.read(8)
        if len(header_size_bytes) != 8:
            raise RuntimeError(f"Invalid safetensors file: {path}")
        header_size = struct.unpack("<Q", header_size_bytes)[0]
        header = json.loads(handle.read(header_size))
    return header_size, header


def bf16_to_float32(raw: memoryview, shape: tuple[int, ...]) -> np.ndarray:
    values = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
    values = values << np.uint32(16)
    return values.view(np.float32).reshape(shape)


def materialize_tensor(raw: memoryview, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    if dtype == "BF16":
        return bf16_to_float32(raw, shape)
    if dtype not in NUMPY_DTYPES:
        raise RuntimeError(f"Unsupported safetensors dtype: {dtype}")
    array = np.frombuffer(raw, dtype=NUMPY_DTYPES[dtype]).reshape(shape)
    return np.array(array, copy=True)


def read_tensor_metadata(path: Path) -> dict[str, TensorMetadata]:
    _, header = read_header(path)
    metadata = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        metadata[name] = TensorMetadata(
            name=name,
            dtype=info["dtype"],
            shape=tuple(int(dim) for dim in info["shape"]),
            data_offsets=tuple(int(offset) for offset in info["data_offsets"]),
        )
    return metadata


def read_safetensor_tensor(path: Path, name: str) -> TensorRecord:
    header_size, header = read_header(path)
    if name not in header:
        raise KeyError(f"Tensor not found in safetensors file: {name}")
    info = header[name]
    dtype = info["dtype"]
    shape = tuple(int(dim) for dim in info["shape"])
    start, end = (int(offset) for offset in info["data_offsets"])
    data_start = 8 + header_size
    with path.open("rb") as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            raw = memoryview(mapped)[data_start + start : data_start + end]
            try:
                array = materialize_tensor(raw, dtype, shape)
            finally:
                raw.release()
    return TensorRecord(name=name, dtype=dtype, shape=shape, array=array)


def iter_safetensor_records(path: Path) -> Iterator[TensorRecord]:
    header_size, header = read_header(path)
    data_start = 8 + header_size
    with path.open("rb") as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                dtype = info["dtype"]
                shape = tuple(int(dim) for dim in info["shape"])
                start, end = (int(offset) for offset in info["data_offsets"])
                raw = memoryview(mapped)[data_start + start : data_start + end]
                try:
                    array = materialize_tensor(raw, dtype, shape)
                finally:
                    raw.release()
                yield TensorRecord(name=name, dtype=dtype, shape=shape, array=array)
