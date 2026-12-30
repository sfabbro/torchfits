"""HCOMPRESS_1 takes images of any height of at least 4 rows by default.

A default tile has 16 rows. CFITSIO makes it longer, once, when fewer than 4
rows would be left for the last one, and failed with status 413 where that is
not enough: for 513 rows, for example, or for 2721.
"""

from __future__ import annotations

import numpy as np
import pytest

import torchfits


@pytest.mark.parametrize(
    ("height", "rows"),
    [
        (4, 4),
        (17, 17),
        (20, 16),
        (33, 17),
        (35, 18),
        (241, 25),
        (257, 24),
        (513, 24),
        (2049, 17),
        (2721, 24),
    ],
)
def test_default_tiles(tmp_path, height, rows):
    path = str(tmp_path / "image.fits")
    data = np.random.default_rng(height).integers(0, 9999, (height, 9), "int16")
    torchfits.write(path, data, compress="HCOMPRESS_1")
    header = torchfits.read_header(path, 1, decompress=False)
    assert (header["ZTILE1"], header["ZTILE2"]) == (9, rows)
    assert np.array_equal(torchfits.read(path, hdu=1).numpy(), data)
