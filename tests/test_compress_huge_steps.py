"""Undefined pixels of a float32 image stay NaN with steps of 1.6e29 and more.

An image with quantized and lossless tiles is read twice, to tell undefined
pixels (an integer code) from infinite ones. The code of an undefined pixel
times such a step is infinite as a float32, so in files of astropy they came
back as -inf.
"""

from __future__ import annotations

import numpy as np
import pytest

import torchfits


def _image() -> np.ndarray:
    rng = np.random.default_rng(5)
    data = (2e30 * rng.random((40, 300)) - 1e30).astype("float32")
    data[:, ::9] = np.nan
    data[3] = 7.0  # no noise: a lossless tile
    data[5, 5:9] = np.inf, -np.inf, -0.0, np.nan  # and one more
    return data


def _check(out: np.ndarray, data: np.ndarray) -> None:
    assert np.array_equal(np.isnan(out), np.isnan(data))
    assert np.array_equal(out[[3, 5]], data[[3, 5]], equal_nan=True)
    assert np.isfinite(out[6:][np.isfinite(data[6:])]).all()


@pytest.mark.parametrize("codec", ["RICE_1", "GZIP_2"])
def test_undefined_pixels_stay_nan(tmp_path, codec):
    path = str(tmp_path / "huge.fits")
    data = _image()
    torchfits.write(path, data, compress=codec, quantize_level=4.0)
    raw = torchfits.table.read(path, hdu=1, columns=["ZSCALE"])
    assert max(raw["ZSCALE"].to_pylist()) > 1.6e29
    _check(torchfits.read(path, hdu=1).numpy(), data)
    _check(torchfits.read_subset(path, 1, 0, 0, 300, 40).numpy(), data)


def test_undefined_pixels_of_astropy_stay_nan(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    path = str(tmp_path / "huge.fits")
    data = _image()
    data[5, 5:9] = np.nan
    fits.CompImageHDU(data, compression_type="RICE_1", quantize_level=4.0).writeto(path)
    out = torchfits.read(path, hdu=1).numpy()
    assert np.array_equal(np.isnan(out), np.isnan(data))
    np.testing.assert_allclose(out, fits.getdata(path, 1), rtol=1e-6)
