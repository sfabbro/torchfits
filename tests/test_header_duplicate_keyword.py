"""A repeated keyword keeps its first value on every header read path."""

from __future__ import annotations

import numpy as np

import torchfits
from torchfits import _native as core
from torchfits.header_parser import fast_parse_header


def test_second_bscale_does_not_replace_the_first(tmp_path):
    cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                   16",
        "NAXIS   =                    1",
        "NAXIS1  =                    2",
        "BSCALE  =                  2.0",
        "BSCALE  =                 99.0",
        "HIERARCH ESO TEL TEMP = 12.5",
        "HIERARCH ESO TEL TEMP = 99.5",
        "END",
    ]
    raw = "".join(c.ljust(80) for c in cards).ljust(2880).encode("ascii")
    path = tmp_path / "dup.fits"
    path.write_bytes(raw + np.array([3, 4], ">i2").tobytes().ljust(2880, b"\0"))

    assert core.read_keys(str(path), 0, ["BSCALE"])["BSCALE"] == 2.0
    assert torchfits.read_header(str(path))["BSCALE"] == 2.0
    _data, from_read = torchfits.read(str(path), return_header=True)
    assert from_read["BSCALE"] == 2.0
    assert from_read["ESO TEL TEMP"] == 12.5
    parsed = fast_parse_header(core.read_header_string(str(path), 0))
    assert (parsed["BSCALE"], parsed["ESO TEL TEMP"]) == (2.0, 12.5)
