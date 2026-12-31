"""Quantized tiles whose steps are finer than their floats keep their pixels.

CFITSIO derives the zero point of a tile from its lowest pixel. With steps
finer than the spacing of the floats there (values of 1e13 in steps of 1e-5),
it is rounded by many steps, and the lowest pixels got the integer of an
undefined pixel or of an exact zero: they came back as NaN or 0. Close to the
largest number of the type, pixels came back as infinite or NaN. Such tiles
are stored losslessly now.
"""

from __future__ import annotations

import numpy as np
import pytest

import torchfits

_METHODS = ("no_dither", "subtractive_dither_1", "subtractive_dither_2")


def _round_trip(path: str, data: np.ndarray, method: str, level: float) -> np.ndarray:
    seed = None if method == "no_dither" else 5
    torchfits.write(
        path,
        data,
        compress="RICE_1",
        quantize_level=level,
        quantize_method=method,
        dither_seed=seed,
        overwrite=True,
    )
    return torchfits.read(path, hdu=1).numpy()


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("base", [0, 1e3, 1e9, 1e13, 1e15, 1e16, 1e17, -1e13, -1e17])
def test_lowest_pixels_stay(tmp_path, base, method):
    path = str(tmp_path / "fine.fits")
    data = base + np.round(np.random.default_rng(3).normal(0, 1, (8, 300)))
    data[4:, ::7] = np.nan
    for level in (4, 1e3, 1e5, 1e7):
        out = _round_trip(path, data, method, level)
        assert np.array_equal(np.isnan(out), np.isnan(data)), level
        # Half a step (the noise is close to 1), plus the digits of the floats.
        most = 1.0 / level + 4 * np.spacing(abs(base) + 5)
        assert np.nanmax(np.abs(out - data)) <= most, level


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("method", _METHODS)
def test_largest_pixels_stay_finite(tmp_path, dtype, method):
    path = str(tmp_path / "large.fits")
    largest = float(np.finfo(dtype).max)
    rng = np.random.default_rng(4)
    data = (largest * (1 - 1e-3 * rng.random((8, 300)))).astype(dtype)
    data[4:] *= -1
    data[2:6, ::7] = np.nan
    out = _round_trip(path, data, method, 4)
    assert np.array_equal(np.isnan(out), np.isnan(data))
    assert np.nanmax(np.abs(out / largest - data / largest)) < 1e-3
    assert not np.isinf(out).any()
