"""A byte >= 0x80 in a card is blanked in place, never removed.

Removing it shortened that 80-column card and slid every later card left:
``OBJECT = 'Jose'`` with an accented last letter followed by
``EXPTIME = 12.5`` read back as a keyword ``XPTIME``.
"""

from __future__ import annotations

import numpy as np
import pytest

import torchfits
import torchfits._C as C
import torchfits._core as core


def _card(text: str) -> bytes:
    return text.encode("ascii").ljust(80)


def _write(path, cards: list[bytes], data: bytes = b"") -> str:
    raw = b"".join(cards) + _card("END")
    raw += b" " * (-len(raw) % 2880)
    raw += data + b"\0" * (-len(data) % 2880)
    path.write_bytes(raw)
    return str(path)


PRIMARY = [
    _card("SIMPLE  =                    T"),
    _card("BITPIX  =                    8"),
    _card("NAXIS   =                    0"),
]


@pytest.mark.parametrize("where", ["value", "comment"])
def test_accented_object_keeps_exptime(tmp_path, where):
    card = "OBJECT  = 'Jose'" if where == "value" else "OBJECT  = 'M31' / Jose"
    raw = bytearray(_card(card))
    raw[raw.find(b"Jose") + 3] = 0xE9
    path = _write(
        tmp_path / f"{where}.fits",
        [*PRIMARY, bytes(raw), _card("EXPTIME =                 12.5")],
    )
    # Six whole cards with END: the bad byte is blanked, not removed.
    assert len(core.read_header_string(path, 0)) == 480
    assert len(C.read_header_string(C.FITSFile(path, 0), 0)) == 480
    header = torchfits.read_header(path)
    assert header["EXPTIME"] == 12.5
    assert "XPTIME" not in header and "XPTIME =" not in header
    assert header["OBJECT"] == ("Jos" if where == "value" else "M31")
    with torchfits.open(path) as hdul:
        assert hdul[0].header["EXPTIME"] == 12.5


def test_simple_card_ending_in_ff_keeps_bitpix(tmp_path):
    simple = b"SIMPLE  =                    T / ok".ljust(79) + bytes([0xFF])
    path = _write(
        tmp_path / "ff.fits",
        [
            simple,
            _card("BITPIX  =                   16"),
            _card("NAXIS   =                    1"),
            _card("NAXIS1  =                    4"),
        ],
        np.array([1, 2, 3, 4], dtype=">i2").tobytes(),
    )
    header = torchfits.read_header(path)
    assert list(header.keys())[:4] == ["SIMPLE", "BITPIX", "NAXIS", "NAXIS1"]
    assert (header["BITPIX"], header["NAXIS1"]) == (16, 4)
    assert torchfits.read(path).tolist() == [1, 2, 3, 4]
