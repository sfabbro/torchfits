"""image.writer writes each HCOMPRESS_1 tile once, whatever its height is.

CFITSIO makes tiles longer than asked when fewer than 4 rows would be left for
the last one: 17 rows instead of 16 for an image of 2049. The writer went on
in bands of 16 rows, so CFITSIO read tiles back, changed a part of them, and
compressed them again. The pixels of float images lost precision twice, and
the file kept the bytes of each first try.
"""

from __future__ import annotations

import numpy as np
import pytest

import torchfits

_OPTIONS = {"compress": "HCOMPRESS_1", "dither_seed": 7}


def _image(height: int) -> np.ndarray:
    pixels = np.random.default_rng(height).normal(100, 5, (height, 60))
    return pixels.astype("float32")


def _stream(path: str, data: np.ndarray, bands: list[int], **options) -> int:
    with torchfits.image.writer(
        path, data.shape, data.dtype, overwrite=True, **_OPTIONS, **options
    ) as out:
        first = 0
        for rows in bands:
            assert out.rows_written == first
            out.write(data[first : first + rows])
            first += rows
        out.write(data[first:])
        return out.tile_rows


@pytest.mark.parametrize(
    ("height", "tile"), [(33, 17), (35, 18), (67, 17), (513, 24), (2049, 17)]
)
def test_file_is_that_of_write(tmp_path, height, tile):
    whole, stream = str(tmp_path / "whole.fits"), str(tmp_path / "stream.fits")
    data = _image(height)
    torchfits.write(whole, data, **_OPTIONS)
    expected = (tmp_path / "whole.fits").read_bytes()
    for bands in ([16] * (height // 16), [tile] * (height // tile), [16, tile]):
        bands = bands[: (height - 1) // max(16, tile)]
        assert _stream(stream, data, bands) == tile
        assert (tmp_path / "stream.fits").read_bytes() == expected


def test_explicit_tiles_that_grow(tmp_path):
    whole, stream = str(tmp_path / "whole.fits"), str(tmp_path / "stream.fits")
    data = _image(101)
    torchfits.write(whole, data, tile_shape=(20, 30), **_OPTIONS)
    assert _stream(stream, data, [40, 20, 20], tile_shape=(20, 30)) == 21
    assert (tmp_path / "stream.fits").read_bytes() == (
        tmp_path / "whole.fits"
    ).read_bytes()


def test_other_bands_are_refused(tmp_path):
    path = str(tmp_path / "stream.fits")
    with pytest.raises(ValueError, match="whole tile rows"):
        _stream(path, _image(33), [10])
