"""HCOMPRESS_1 keeps 16-bit pixels in tiles of 8193 to 32768 columns.

The default tiles are 16 whole rows. CFITSIO's encoder misread the highest
bits of its coefficients, which 16-bit pixels reach in tiles of more than 8192
columns whose halves differ by much: it read outside of a table, and pixels
came back as others, or the process crashed.
"""

from __future__ import annotations

import numpy as np
import pytest

import torchfits


@pytest.mark.parametrize("dtype", ["int16", "uint16"])
@pytest.mark.parametrize("width", [8192, 8193, 16384, 16385, 20_000, 32768])
def test_halves_that_differ_keep_their_pixels(tmp_path, dtype, width):
    path = str(tmp_path / "wide.fits")
    limits = np.iinfo(dtype)
    columns = np.arange(width)
    for row in (
        np.where(columns < width // 2, limits.min, limits.max),
        np.linspace(limits.min, limits.max, width),
        np.linspace(limits.max, 0, width),
    ):
        data = np.tile(row.astype(dtype), (20, 1))
        torchfits.write(path, data, compress="HCOMPRESS_1", overwrite=True)
        assert torchfits.read_header(path, 1, decompress=False)["ZTILE1"] == width
        assert np.array_equal(torchfits.read(path, hdu=1).numpy(), data)
