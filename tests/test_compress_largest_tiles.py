"""What `write` makes of an image with very long rows, it can read again.

An image with one axis is one tile by default, whatever its length is. torchfits wrote
tiles with more pixels, or more bytes, than its own reader takes.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits

LARGEST = 1 << 28  # pixels of a tile of HCOMPRESS_1 or BZIP2_1
COLUMNS = 1 << 25  # of a tile, unless somebody asks for more


@pytest.mark.parametrize("codec", ["HCOMPRESS_1", "BZIP2_1"])
def test_a_tile_that_nobody_could_read_is_refused(tmp_path, codec):
    path = tmp_path / "large.fits"
    shape, tile = (16_400, 16_400), (-1, -1)
    options = {"compress": codec, "tile_shape": tile}
    with pytest.raises(ValueError, match=f"at most {LARGEST} pixels"):
        torchfits.image.writer(str(path), shape, torch.uint8, **options)
    with pytest.raises(ValueError, match=f"at most {LARGEST} pixels"):
        data = np.broadcast_to(np.uint8(0), shape)
        torchfits.write(str(path), data, **options)
    assert not path.exists()


@pytest.mark.parametrize("codec", ["RICE_1", "GZIP_1", "BZIP2_1"])
@pytest.mark.parametrize("length", [COLUMNS - 1, COLUMNS, COLUMNS + 1, 9 * COLUMNS])
def test_default_tile_of_an_image_with_one_axis(tmp_path, codec, length):
    path = str(tmp_path / "long.fits")
    out = torchfits.image.writer(path, (length,), torch.int32, compress=codec)
    assert out.tile_rows == min(length, COLUMNS)
    out.abort()


def test_default_tile_of_long_rows_in_hcompress(tmp_path):
    path = str(tmp_path / "long.fits")
    data = np.broadcast_to(np.int32(70_000), (4, (1 << 23) + 8))
    torchfits.write(path, data, compress="HCOMPRESS_1")
    header = torchfits.read_header(path, 1, decompress=False)
    assert (header["ZTILE1"], header["ZTILE2"]) == (2_796_206, 4)
    assert np.array_equal(torchfits.read(path, hdu=1).numpy(), data)


@pytest.mark.performance
@pytest.mark.parametrize("codec", ["RICE_1", "GZIP_1", "GZIP_2", "PLIO_1"])
def test_a_larger_tile_of_the_other_codecs(tmp_path, codec):
    path = str(tmp_path / "large.fits")
    data = torch.zeros(16_400, 16_400, dtype=torch.uint8)
    data[5, 7], data[-1, -1] = 9, 3
    torchfits.write(path, data, compress=codec, tile_shape=(-1, -1))
    assert torch.equal(torchfits.read(path, hdu=1), data)
