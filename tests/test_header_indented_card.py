"""A card whose name does not start in column 1 is not a keyword."""

from __future__ import annotations

import numpy as np

import torchfits
from torchfits import _native as core


def test_indented_bscale_is_not_a_keyword(tmp_path):
    cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                   16",
        "NAXIS   =                    1",
        "NAXIS1  =                    2",
        " BSCALE = 99.0",
        "BSCALE  =                  2.0",
        "END",
    ]
    raw = "".join(c.ljust(80) for c in cards).ljust(2880).encode("ascii")
    path = tmp_path / "indent.fits"
    path.write_bytes(raw + np.array([3, 4], ">i2").tobytes().ljust(2880, b"\0"))

    assert core.read_keys(str(path), 0, ["BSCALE"])["BSCALE"] == 2.0
    header = torchfits.read_header(str(path))
    assert header["BSCALE"] == 2.0
    assert [c.key for c in header.cards].count("BSCALE") == 1
    data, from_read = torchfits.read(str(path), return_header=True)
    assert from_read["BSCALE"] == 2.0
    assert " BSCALE" not in list(from_read)
    assert data.tolist() == [6.0, 8.0]
    with torchfits.open(str(path)) as hdul:
        assert hdul[0].header["BSCALE"] == 2.0
