"""A negative GCOUNT is not a data size: the structure walk refuses it."""

from __future__ import annotations

import io

import numpy as np
import pytest

from torchfits._fits_structure import FitsStructureError, iter_fits_hdus


def _block(cards: list[str], data: bytes = b"") -> bytes:
    text = b"".join(c.encode("ascii").ljust(80) for c in [*cards, "END"])
    text += b" " * (-len(text) % 2880)
    return text + data + b"\0" * (-len(data) % 2880)


PRIMARY = _block(
    [
        "SIMPLE  =                    T",
        "BITPIX  =                    8",
        "NAXIS   =                    0",
        "EXTEND  =                    T",
    ]
)


def _image(gcount: int, name: str) -> bytes:
    return _block(
        [
            "XTENSION= 'IMAGE   '",
            "BITPIX  =                   16",
            "NAXIS   =                    1",
            "NAXIS1  =                    6",
            "PCOUNT  =                    0",
            f"GCOUNT  = {gcount:20d}",
            f"EXTNAME = '{name:<8}'",
        ],
        np.arange(6, dtype=">i2").tobytes(),
    )


def _sizes(blob: bytes) -> list[int]:
    return [e.data_size for e in iter_fits_hdus(io.BytesIO(blob), len(blob))]


def test_negative_gcount_raises():
    assert _sizes(PRIMARY + _image(1, "OK") + _image(1, "NEXT")) == [0, 12, 12]
    with pytest.raises(FitsStructureError, match="GCOUNT=-1"):
        _sizes(PRIMARY + _image(-1, "NEG") + _image(1, "NEXT"))
