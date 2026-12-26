"""BZIP2_1 tile compression.

- Float tiles >= 149 px wide failed to write: the output buffer size used the
  signed zbitpix (-32/-64), so it went negative (status 113) or too small.
- A tile whose bzip2 stream decoded to fewer bytes than the tile was accepted,
  returning uninitialized heap memory as pixels.
"""

import bz2

import pytest
import torch

import torchfits


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("width", [8, 256])
def test_bzip2_float_images_write(tmp_path, dtype, width):
    path = str(tmp_path / "f.fits")
    data = torch.linspace(0, 1, width * width, dtype=dtype).reshape(width, width)
    torchfits.write(path, data, compress="BZIP2_1", overwrite=True)
    got = torchfits.read(path, hdu=1)
    assert got.shape == data.shape
    assert torch.allclose(got.to(torch.float64), data.to(torch.float64), atol=0.05)


def test_bzip2_short_tile_is_rejected(tmp_path):
    path = str(tmp_path / "s.fits")
    data = (torch.arange(64 * 64).reshape(64, 64) % 1000 + 7).to(torch.int16)
    torchfits.write(path, data, compress="BZIP2_1", overwrite=True)
    assert torch.equal(torchfits.read(path, hdu=1), data)

    raw = bytearray(open(path, "rb").read())
    row0 = data[0].numpy().astype(">i2").tobytes()
    # The first tile is the first stream in the file.
    at = raw.find(b"BZh9")
    unpacker = bz2.BZ2Decompressor()
    assert unpacker.decompress(bytes(raw[at:])) == row0
    size = len(raw) - at - len(unpacker.unused_data)
    short = bz2.compress(row0[:8], 9)
    assert at > 0 and len(short) <= size
    raw[at : at + len(short)] = short
    open(path, "wb").write(bytes(raw))

    with pytest.raises(
        RuntimeError, match="compressed tile data is truncated or corrupt"
    ):
        torchfits.read(path, hdu=1)
