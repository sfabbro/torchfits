"""TensorHDU.data.dtype must equal the dtype the readers actually return.

The DataView used a 1e-5 tolerance on BSCALE/BZERO while the native reader
compares exactly, so near-identity scales reported the raw integer dtype for
data that reads back as float.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

import torchfits


def _image(path, bitpix: int, cards: list[str]) -> None:
    dtype = {16: ">i2", 32: ">i4", 8: "u1"}[bitpix]
    header = [
        "SIMPLE  =                    T",
        f"BITPIX  = {bitpix:>20}",
        "NAXIS   =                    2",
        "NAXIS1  =                    2",
        "NAXIS2  =                    2",
        *cards,
        "END",
    ]
    raw = "".join(c.ljust(80) for c in header).ljust(2880).encode("ascii")
    data = np.arange(4, dtype=dtype).tobytes().ljust(2880, b"\0")
    path.write_bytes(raw + data)


CASES = [
    (32, ["BZERO   =             0.000001"]),
    (16, ["BSCALE  =             1.000001"]),
    (16, ["BZERO   =                32768", "BSCALE  =             1.000001"]),
    (32, ["BZERO   =           2147483648", "BSCALE  =           1.00000001"]),
    (16, ["BZERO   =                32768"]),
    (8, ["BZERO   =                 -128"]),
    (16, ["BSCALE  =                  2.0"]),
    (16, ["BLANK   =                    3"]),
    (16, ["BSCALE  =                  2.5"]),
]


@pytest.mark.parametrize("bitpix, cards", CASES)
def test_dataview_dtype_matches_read(tmp_path, bitpix, cards):
    path = tmp_path / "img.fits"
    _image(path, bitpix, cards)
    expected = torchfits.read(str(path)).dtype
    with torchfits.open(str(path)) as hdul:
        view = hdul[0].data
        assert view.dtype == expected
        assert view[0:2, 0:2].dtype == expected


@pytest.mark.parametrize("bitpix, cards", CASES)
def test_dtype_label_names_the_to_tensor_dtype(tmp_path, bitpix, cards):
    # The label was the BITPIX storage kind: int16 for BLANK, BSCALE 2.5 and
    # uint16 images, uint8 for int8 ones.
    path = tmp_path / "img.fits"
    _image(path, bitpix, cards)
    with torchfits.open(str(path)) as hdul:
        want = str(hdul[0].to_tensor().dtype).replace("torch.", "")
        assert hdul[0].dtype_str == want
        assert f"dtype={want})" in repr(hdul[0])
        out = io.StringIO()
        hdul.info(output=out)
        assert out.getvalue().splitlines()[-1].split()[-1] == want
