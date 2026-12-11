"""BSCALE/BZERO card text in the image metadata the read policy uses.

``BSCALE = F`` used to become ``float(False) == 0.0`` while the reader returned
the stored integers unscaled, and ``BSCALE = 2.5D0`` from ``read_header_dict``
fell back to 1.0 because ``float()`` rejects a D exponent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import torchfits
import torchfits._C as cpp
from torchfits._io_engine.image_meta import _parse_image_meta, get_image_meta
from torchfits.hdu import Header


def _int16_image(path: Path, cards: list[str], values: list[int]) -> str:
    head = [
        "SIMPLE  =                    T",
        "BITPIX  =                   16",
        "NAXIS   =                    2",
        "NAXIS1  =                    2",
        "NAXIS2  =                    2",
        *cards,
        "END",
    ]
    text = "".join(card.ljust(80) for card in head).encode("ascii")
    text += b" " * (-len(text) % 2880)
    data = np.array(values, dtype=">i2").tobytes()
    path.write_bytes(text + data + b"\0" * (-len(data) % 2880))
    return str(path)


def test_logical_bscale_is_not_a_zero_scale(tmp_path: Path) -> None:
    path = _int16_image(
        tmp_path / "f.fits",
        ["BSCALE  =                    F", "BZERO   =                  5.0"],
        [1, 2, 3, 4],
    )
    with pytest.warns(UserWarning, match="BSCALE = F is not a number"):
        meta = get_image_meta(path, 0)
    assert meta is not None
    # The reader leaves these pixels unscaled; the metadata says the same.
    assert meta[3:5] == (1.0, 0.0)
    pixels = torchfits.read(path, mmap=False, use_cache=False)
    assert pixels.tolist() == [[1, 2], [3, 4]]


def test_d_exponent_scale_is_a_fits_float(tmp_path: Path) -> None:
    path = _int16_image(
        tmp_path / "d.fits",
        [
            "BSCALE  =                2.5D0",
            "BZERO   =                1.0D1",
            "BLANK   =                 -999",
        ],
        [1, 2, 3, -999],
    )
    meta = _parse_image_meta(Header(cpp.read_header_dict(path, 0)))
    assert meta[3:5] == (2.5, 10.0)
    pixels = torchfits.read(path, use_cache=False).flatten().tolist()
    assert pixels[:3] == [12.5, 15.0, 17.5]
