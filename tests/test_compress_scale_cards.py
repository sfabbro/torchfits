"""ZSCALE and ZZERO in the caller's header do not scale a compressed image.

In a tile-compressed image, these two cards hold for the pixels of all tiles.
A caller's own (``header={"ZSCALE": 2.0}``) went into the file, and every
reader gave each pixel multiplied by it. In other images they mean nothing.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits

_HEADER = {"ZSCALE": 2.0, "HIERARCH ZZERO": 100.0, "ZNOTHING": 3}
_PIXELS = (np.arange(2000).reshape(40, 50) % 100).astype("int16")


def _check(path: str) -> None:
    assert np.array_equal(torchfits.read(path, hdu=1).numpy(), _PIXELS)
    header = torchfits.read_header(path, 1, decompress=False)
    assert header["ZCMPTYPE"]
    assert "ZSCALE" not in header and "ZZERO" not in header
    assert header["ZNOTHING"] == 3


@pytest.mark.parametrize(
    "codec", ["RICE_1", "GZIP_1", "GZIP_2", "HCOMPRESS_1", "PLIO_1", "BZIP2_1"]
)
def test_compressed_images_keep_their_pixels(tmp_path, codec):
    path = str(tmp_path / "scale.fits")
    torchfits.write(path, _PIXELS, header=_HEADER, compress=codec)
    _check(path)
    with torchfits.image.writer(
        path,
        _PIXELS.shape,
        torch.int16,
        header=_HEADER,
        compress=codec,
        overwrite=True,
    ) as out:
        out.write(_PIXELS)
    _check(path)
    torchfits.write(path, np.zeros((2, 2), "float32"), overwrite=True)
    torchfits.insert_hdu(path, _PIXELS, 1, header=_HEADER, compress=codec)
    _check(path)


def test_compressing_a_file_with_these_cards(tmp_path):
    path = str(tmp_path / "scale.fits")
    torchfits.write(path, np.zeros((2, 2), "float32"))
    torchfits.insert_hdu(path, _PIXELS, 1, header=_HEADER)
    torchfits.replace_hdu(path, 1, _PIXELS, compress="RICE_1")
    _check(path)


def test_other_images_keep_the_cards(tmp_path):
    path = str(tmp_path / "scale.fits")
    torchfits.write(path, _PIXELS, header=_HEADER)
    header = torchfits.read_header(path)
    assert (header["ZSCALE"], header["ZZERO"]) == (2.0, 100.0)
    assert np.array_equal(torchfits.read(path).numpy(), _PIXELS)
