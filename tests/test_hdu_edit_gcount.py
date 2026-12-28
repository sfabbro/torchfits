"""HDU moves keep the one PCOUNT/GCOUNT that sizes a data unit.

CFITSIO sizes any HDU's data with GCOUNT (the last copy wins). Converting a
header between primary and IMAGE extension must keep exactly one copy of a
non-default count, or the byte walk and CFITSIO disagree on the HDU count.
"""

from __future__ import annotations

import io

import numpy as np
import torch

import torchfits
from torchfits import _native as core
from torchfits._fits_structure import iter_fits_hdus


def _block(cards: list[str], data: bytes = b"") -> bytes:
    text = b"".join(c.encode("ascii").ljust(80) for c in [*cards, "END"])
    text += b" " * (-len(text) % 2880)
    return text + data + b"\0" * (-len(data) % 2880)


def _nines() -> bytes:
    return _block(
        [
            "XTENSION= 'IMAGE   '",
            "BITPIX  =                   16",
            "NAXIS   =                    1",
            "NAXIS1  =                    4",
            "PCOUNT  =                    0",
            "GCOUNT  =                    1",
            "EXTNAME = 'ERR     '",
        ],
        np.full(4, 9, ">i2").tobytes(),
    )


def _walk(path) -> int:
    blob = open(path, "rb").read()
    return len(list(iter_fits_hdus(io.BytesIO(blob), len(blob))))


def _gcount_cards(path, hdu: int) -> list[str]:
    raw = core.read_header_string(str(path), hdu)
    cards = [raw[i : i + 80] for i in range(0, len(raw), 80)]
    return [c[:30] for c in cards if c.startswith("GCOUNT  =")]


def test_delete_primary_keeps_the_next_images_gcount(tmp_path):
    primary = _block(
        [
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    0",
            "EXTEND  =                    T",
        ]
    )
    sci = _block(
        [
            "XTENSION= 'IMAGE   '",
            "BITPIX  =                   16",
            "NAXIS   =                    2",
            "NAXIS1  =                   40",
            "NAXIS2  =                   40",
            "PCOUNT  =                    0",
            "GCOUNT  =                    2",
            "EXTNAME = 'SCI     '",
        ],
        np.zeros(2 * 40 * 40, ">i2").tobytes(),
    )
    path = tmp_path / "g2.fits"
    path.write_bytes(primary + sci + _nines())
    assert torchfits.read_num_hdus(str(path)) == 3

    torchfits.delete_hdu(str(path), 0)
    assert torchfits.read_num_hdus(str(path)) == 2 == _walk(path)
    assert torchfits.read_header(str(path))["GCOUNT"] == 2
    assert torchfits.read(str(path), hdu=1).tolist() == [9, 9, 9, 9]


def test_insert_before_a_gcount_primary_writes_one_gcount(tmp_path):
    primary = _block(
        [
            "SIMPLE  =                    T",
            "BITPIX  =                   16",
            "NAXIS   =                    1",
            "NAXIS1  =                    4",
            "EXTEND  =                    T",
            "GCOUNT  =                    2",
        ],
        np.arange(8, dtype=">i2").tobytes(),
    )
    path = tmp_path / "ins2.fits"
    path.write_bytes(primary + _nines())
    assert torchfits.read_num_hdus(str(path)) == 2 == _walk(path)

    torchfits.insert_hdu(str(path), torch.zeros(5), index=0)
    assert torchfits.read_num_hdus(str(path)) == 3 == _walk(path)
    assert _gcount_cards(path, 1) == ["GCOUNT  =                    2"]
    assert torchfits.read_header(str(path), hdu=1)["GCOUNT"] == 2
    torchfits.delete_hdu(str(path), 2)
    assert torchfits.read_num_hdus(str(path)) == 2
