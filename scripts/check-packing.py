from __future__ import annotations

from cosmos_mlx.packing import pack_t2i_sequence


def main() -> int:
    packed = pack_t2i_sequence([1, 2, 3, 4], height=720, width=1280)
    assert packed.text.und_len == 4
    assert packed.vision.vision_token_shapes == [(1, 23, 40)]
    assert packed.vision.num_vision_tokens == 920
    assert packed.sequence_length == 924
    assert packed.position_ids.shape == (3, 924)
    assert packed.vision.vision_sequence_indexes[0] == 4
    assert packed.vision.vision_sequence_indexes[-1] == 923
    print("packing checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
