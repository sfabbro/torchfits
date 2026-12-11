"""One byte after the last HDU is trailing junk, not a cut-off HDU header.

Only a whole ``XTENSION=`` (or ``SIMPLE  =``) starts another header; a
single trailing ``X`` or ``S`` used to count as one cut short.
"""

from __future__ import annotations

import io

import pytest

import torchfits
from torchfits._errors import TruncatedFITSError
from torchfits._fits_structure import FitsStructureError, walk_fits_hdus


def _block(cards: list[str], data: bytes = b"") -> bytes:
    text = b"".join(c.encode("ascii").ljust(80) for c in [*cards, "END"])
    text += b" " * (-len(text) % 2880)
    return text + data + b"\0" * (-len(data) % 2880)


PRIMARY = _block(
    [
        "SIMPLE  =                    T",
        "BITPIX  =                    8",
        "NAXIS   =                    1",
        "NAXIS1  =                    4",
        "EXTEND  =                    T",
    ],
    b"\x01\x02\x03\x04",
)


def test_every_single_trailing_byte_is_one_hdu(tmp_path):
    wrong = []
    for byte in range(256):
        blob = PRIMARY + bytes([byte])
        path = tmp_path / f"trail_{byte:02x}.fits"
        path.write_bytes(blob)
        try:
            counts = (
                torchfits.read_num_hdus(str(path)),
                walk_fits_hdus(io.BytesIO(blob), len(blob)),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            counts = (type(exc).__name__,)
        if counts != (1, 1):
            wrong.append((bytes([byte]), counts))
    assert not wrong
    assert torchfits.read(str(tmp_path / "trail_58.fits")).tolist() == [1, 2, 3, 4]


def test_a_header_cut_after_xtension_is_still_truncation(tmp_path):
    extension = _block(
        [
            "XTENSION= 'IMAGE   '",
            "BITPIX  =                   16",
            "NAXIS   =                    1",
            "NAXIS1  =                    8",
            "PCOUNT  =                    0",
            "GCOUNT  =                    1",
        ]
    )
    blob = PRIMARY + extension[:120]
    path = tmp_path / "cut.fits"
    path.write_bytes(blob)
    with pytest.raises(TruncatedFITSError):
        torchfits.read_num_hdus(str(path))
    with pytest.raises(FitsStructureError, match="before END"):
        walk_fits_hdus(io.BytesIO(blob), len(blob))
