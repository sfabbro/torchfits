"""An unquoted ``+inf`` is not a FITS number: it stays text, as in read_keys."""

from __future__ import annotations

import numpy as np

import torchfits
from torchfits import _native as core
from torchfits.header_parser import fast_parse_header


def test_inf_token_stays_text(tmp_path):
    cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                   16",
        "NAXIS   =                    1",
        "NAXIS1  =                    2",
        "BSCALE  =                 +inf",
        "NANVAL  =                  nan",
        "END",
    ]
    raw = "".join(c.ljust(80) for c in cards).ljust(2880).encode("ascii")
    path = tmp_path / "inf.fits"
    path.write_bytes(raw + np.zeros(2, ">i2").tobytes().ljust(2880, b"\0"))

    assert core.read_keys(str(path), 0, ["BSCALE"])["BSCALE"] == "+inf"
    header = torchfits.read_header(str(path))
    assert header["BSCALE"] == "+inf"
    assert header["NANVAL"] == "nan"
    parsed = fast_parse_header(core.read_header_string(str(path), 0))
    assert (parsed["BSCALE"], parsed["NANVAL"]) == ("+inf", "nan")
