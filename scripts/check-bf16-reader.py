from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from cosmos_mlx.safetensor_reader import iter_safetensor_records, read_safetensor_tensor, read_tensor_metadata


def write_bf16_safetensor(path: Path, name: str, array: np.ndarray) -> None:
    bf16 = (array.astype(np.float32).view(np.uint32) >> np.uint32(16)).astype("<u2")
    data = bf16.tobytes()
    header = {
        name: {
            "dtype": "BF16",
            "shape": list(array.shape),
            "data_offsets": [0, len(data)],
        }
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(data)


def main() -> int:
    path = Path("/private/tmp/cosmos3_bf16_reader.safetensors")
    source = np.array([[1.0, -2.5, 3.25], [0.125, 64.0, -0.0]], dtype=np.float32)
    write_bf16_safetensor(path, "test.weight", source)
    records = list(iter_safetensor_records(path))
    assert len(records) == 1
    metadata = read_tensor_metadata(path)
    assert metadata["test.weight"].shape == source.shape
    assert metadata["test.weight"].dtype == "BF16"
    direct = read_safetensor_tensor(path, "test.weight")
    np.testing.assert_allclose(direct.array, source, rtol=0, atol=0)
    record = records[0]
    assert record.name == "test.weight"
    assert record.dtype == "BF16"
    assert record.shape == source.shape
    np.testing.assert_allclose(record.array, source, rtol=0, atol=0)
    print("bf16 reader checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
