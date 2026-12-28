"""A complex value written with Fortran D exponents is complex, as with E."""

from __future__ import annotations

import numpy as np

import torchfits
from torchfits import _native as core
from torchfits.header_parser import fast_parse_header, fast_parse_header_cards


def test_complex_pair_with_d_exponent(tmp_path):
    cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                   16",
        "NAXIS   =                    1",
        "NAXIS1  =                    2",
        "CPLXE   = (1.0E0, -2.5E-1)",
        "CPLXD   = (1.0D0, -2.5D-1)",
        "END",
    ]
    raw = "".join(c.ljust(80) for c in cards).ljust(2880).encode("ascii")
    path = tmp_path / "cplx.fits"
    path.write_bytes(raw + np.zeros(2, ">i2").tobytes().ljust(2880, b"\0"))
    want = complex(1.0, -0.25)
    text = core.read_header_string(str(path), 0)

    assert torchfits.read_header(str(path))["CPLXD"] == want
    _data, header = torchfits.read(str(path), return_header=True)
    assert header["CPLXD"] == want
    assert fast_parse_header(text)["CPLXD"] == want
    cards_out = {k: v for k, v, _ in fast_parse_header_cards(text)}
    assert cards_out["CPLXD"] == want
    assert cards_out["CPLXE"] == want
