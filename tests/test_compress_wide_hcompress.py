"""HCOMPRESS_1 keeps the 8- and 16-bit pixels of very wide images.

CFITSIO adds up such pixels in 32 bits, which are enough for tiles with sides
of up to 2^15 pixels (2^22 for 8 bits). The default tiles were 16 whole rows,
so in an image of 70,000 columns every pixel of a tile with values around
10,000 came back as another number, without an error. Astropy writes tiles of
that length correctly, with 64 bits; they were misread.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits.cli.main import main

_WIDE = 70_001


def _images(dtype: str, width: int) -> list[np.ndarray]:
    limits = np.iinfo(dtype)
    rng = np.random.default_rng(width)
    middle = rng.integers(9_000, 16_000, (20, width)).astype(dtype)
    halves = np.where(np.arange(width) < width // 2, limits.min, limits.max)
    return [
        np.tile(halves.astype(dtype), (20, 1)),
        np.full((20, width), limits.max, dtype),
        np.full((20, width), limits.min, dtype),
        np.tile(np.linspace(0, limits.max, width).astype(dtype), (20, 1)),
        middle,
    ]


@pytest.mark.parametrize("dtype", ["int16", "uint16"])
@pytest.mark.parametrize(
    ("width", "tile"),
    [
        (32768, 32768),
        (32769, 10923),
        (_WIDE, 14001),
    ],
)
def test_default_tiles_keep_the_pixels(tmp_path, dtype, width, tile):
    path = str(tmp_path / "wide.fits")
    for data in _images(dtype, width):
        torchfits.write(path, data, compress="HCOMPRESS_1", overwrite=True)
        header = torchfits.read_header(path, 1, decompress=False)
        # 20 rows leave a last tile of 4, which HCOMPRESS_1 can hold.
        assert (header["ZTILE1"], header["ZTILE2"]) == (tile, 16)
        assert np.array_equal(torchfits.read(path, hdu=1).numpy(), data)


def test_default_tiles_of_bytes(tmp_path):
    path = str(tmp_path / "wide.fits")
    data = np.full((4, (1 << 22) + 1), 255, "uint8")
    torchfits.write(path, data, compress="HCOMPRESS_1")
    assert torchfits.read_header(path, 1, decompress=False)["ZTILE1"] == 1_398_102
    assert np.array_equal(torchfits.read(path, hdu=1).numpy(), data)


def test_stream_keeps_the_pixels(tmp_path):
    path = str(tmp_path / "wide.fits")
    data = _images("uint16", _WIDE)[0]
    with torchfits.image.writer(
        path, data.shape, torch.uint16, compress="HCOMPRESS_1"
    ) as out:
        out.write(data[:16])
        out.write(data[16:])
    assert np.array_equal(torchfits.read(path, hdu=1).numpy(), data)


@pytest.mark.parametrize(
    ("shape", "tile"),
    [
        ((16, 40_000), (16, -1)),
        ((16, 40_000), (16, 32_769)),
        ((40_000, 16), (-1, 16)),
        # A last tile of 2 pixels: CFITSIO makes the others longer.
        ((16, 65_538), (16, 32_768)),
    ],
)
def test_longer_tiles_are_refused(tmp_path, shape, tile):
    path = tmp_path / "wide.fits"
    data = np.broadcast_to(np.int16(0), shape)
    match = "loses integers of 16 bits in tiles with a side of more than 32768"
    with pytest.raises(ValueError, match=match):
        torchfits.write(str(path), data, compress="HCOMPRESS_1", tile_shape=tile)
    with pytest.raises(ValueError, match=match):
        torchfits.image.writer(
            str(path), shape, torch.int16, compress="HCOMPRESS_1", tile_shape=tile
        )
    assert not path.exists()


def test_other_pixels_and_codecs_take_longer_tiles(tmp_path):
    path = str(tmp_path / "wide.fits")
    data = np.tile(np.arange(40_000), (16, 1))
    for dtype, codec in (("int32", "HCOMPRESS_1"), ("uint16", "RICE_1")):
        pixels = data.astype(dtype)
        torchfits.write(
            path, pixels, compress=codec, tile_shape=(16, -1), overwrite=True
        )
        assert torchfits.read_header(path, 1, decompress=False)["ZTILE1"] == 40_000
        assert np.array_equal(torchfits.read(path, hdu=1).numpy(), pixels)


def test_command_line_refuses_longer_tiles(tmp_path, capsys):
    source = str(tmp_path / "plain.fits")
    target = tmp_path / "wide.fits"
    torchfits.write(source, np.zeros((16, 40_000), "int16"))
    arguments = ["compress", source, str(target), "--algorithm", "HCOMPRESS_1"]
    assert main([*arguments, "--tile", "40000,16"]) != 0
    assert "more than 32768 pixels" in capsys.readouterr().err
    assert not target.exists()


@pytest.mark.parametrize("dtype", ["int16", "uint16"])
def test_long_tiles_of_astropy_are_read(tmp_path, dtype):
    fits = pytest.importorskip("astropy.io.fits")
    path = str(tmp_path / "astropy.fits")
    for data in _images(dtype, _WIDE):
        hdu = fits.CompImageHDU(
            data, compression_type="HCOMPRESS_1", tile_shape=(20, _WIDE)
        )
        hdu.writeto(path, overwrite=True)
        header = torchfits.read_header(path, 1, decompress=False)
        assert header["ZTILE1"] == _WIDE
        assert np.array_equal(torchfits.read(path, hdu=1).numpy(), data)
        part = torchfits.read_subset(path, 1, 69_000, 3, 69_100, 17)
        assert np.array_equal(part.numpy(), data[3:17, 69_000:69_100])
