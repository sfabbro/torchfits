"""HIERARCH values are typed the same by read_header and read(return_header=True)."""

from __future__ import annotations

import numpy as np

import torchfits
from torchfits import _native as core


def test_hierarch_float_and_complex_on_both_read_paths(tmp_path):
    cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                   16",
        "NAXIS   =                    1",
        "NAXIS1  =                    2",
        # The long key starts with the string-typed TELESCOP.
        "HIERARCH TELESCOP X = 1.5",
        "HIERARCH FOO=(1.0, 2.0)",
        "END",
    ]
    raw = "".join(c.ljust(80) for c in cards).ljust(2880).encode("ascii")
    path = tmp_path / "hier.fits"
    path.write_bytes(raw + np.zeros(2, ">i2").tobytes().ljust(2880, b"\0"))

    header = torchfits.read_header(str(path))
    _data, from_read = torchfits.read(str(path), return_header=True)
    for got in (header, from_read):
        assert got["TELESCOP X"] == 1.5
        assert isinstance(got["TELESCOP X"], float)
        assert got["FOO"] == complex(1.0, 2.0)
    assert core.read_keys(str(path), 0, ["TELESCOP X"])["TELESCOP X"] == 1.5
