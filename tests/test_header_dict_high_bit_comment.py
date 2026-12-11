"""A byte >= 0x80 in a comment does not make read_header_dict raise.

Values were already sanitized; comments went to Python as they were, and
nanobind's UTF-8 conversion raised UnicodeDecodeError on byte 0xe9.
"""

from __future__ import annotations

import torchfits._C as C
import torchfits._core as core


def _card(text: str) -> bytes:
    return text.encode("ascii").ljust(80)


def test_accented_comment_reads_as_text(tmp_path):
    comment = bytearray(_card("OBJECT  = 'M31' / Jose"))
    comment[comment.find(b"Jose") + 3] = 0xE9
    blank = bytearray(_card("        note Jose"))
    blank[blank.find(b"Jose") + 3] = 0xE9
    raw = b"".join(
        [
            _card("SIMPLE  =                    T"),
            _card("BITPIX  =                    8"),
            _card("NAXIS   =                    0"),
            bytes(comment),
            bytes(blank),
            _card("EXPTIME =                 12.5"),
            _card("END"),
        ]
    )
    path = tmp_path / "comment_e9.fits"
    path.write_bytes(raw + b" " * (-len(raw) % 2880))

    for cards in (
        core.read_header_dict(str(path), 0),
        C.read_header_dict(str(path), 0),
        C.FITSFile(str(path), 0).read_header(0),
    ):
        by_key = {k: (v, c) for k, v, c in cards}
        assert by_key["OBJECT"] == ("M31", "Jos")
        assert by_key["EXPTIME"][0] == "12.5"
        assert ("", "note Jos", "") in cards
