"""A corrupt tile-compressed image names the problem and the tile."""

from __future__ import annotations

import struct


import pytest
import torch

import torchfits

BLOCK = 2880


def _hdu1_data_start(raw: bytes) -> int:
    """Byte offset of HDU 1's data (primary has no data)."""
    pos = 0
    for _ in range(2):  # primary header, then HDU 1's header
        while True:
            block = raw[pos : pos + BLOCK]
            pos += BLOCK
            if any(block[i : i + 8] == b"END     " for i in range(0, BLOCK, 80)):
                break
    return pos


def _rice_file(tmp_path) -> tuple[str, bytearray, int]:
    path = str(tmp_path / "rice.fits")
    data = torch.arange(64, dtype=torch.int16).reshape(8, 8)
    torchfits.write(path, data, compress="RICE_1")
    assert torchfits.read_header(path, 1, decompress=False)["TFORM1"].startswith("1P")
    raw = bytearray(open(path, "rb").read())
    return path, raw, _hdu1_data_start(bytes(raw))


READS = {
    "read": lambda p: torchfits.read(p, hdu=1),
    "read_tensor": lambda p: torchfits.read_tensor(p, hdu=1),
    "subset": lambda p: torchfits.read_subset(p, 1, 0, 0, 4, 4),
}


@pytest.mark.parametrize("reader", sorted(READS))
def test_missing_tile_reports_truncated_or_corrupt(tmp_path, reader):
    path, raw, start = _rice_file(tmp_path)
    # Row 0's descriptor (int32 count, int32 heap offset): no bytes at all.
    raw[start : start + 4] = struct.pack(">i", 0)
    open(path, "wb").write(bytes(raw))
    torchfits.clear_file_cache()
    with pytest.raises(RuntimeError) as info:
        READS[reader](path)
    assert "compressed tile data is truncated or corrupt" in str(info.value)
    assert "tile 0" in str(info.value)


def test_short_tile_reports_truncated_or_corrupt(tmp_path):
    path, raw, start = _rice_file(tmp_path)
    # Row 0 now claims a single heap byte: the Rice stream ends early.
    raw[start : start + 4] = struct.pack(">i", 1)
    open(path, "wb").write(bytes(raw))
    torchfits.clear_file_cache()
    with pytest.raises(RuntimeError) as info:
        torchfits.read(path, hdu=1)
    assert "compressed tile data is truncated or corrupt" in str(info.value)
    assert "tile 0" in str(info.value)
