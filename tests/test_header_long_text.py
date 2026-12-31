"""Texts in a header that just do not fit on one card.

A card with a long name (a HIERARCH card) has less room than one with a short
name, and a quote takes two characters. CFITSIO cuts what is over the end of the
card without an error, so such a text has to go on in CONTINUE cards.
"""

from __future__ import annotations

import pytest
import torch

import torchfits

NAMES = ["TEXT", "ESO DET6 X", "ESO TEL AMBI TEMP NAMEX", "A.B"]


def _texts():
    for size in range(40, 75):
        yield "".join(chr(ord("a") + i % 26) for i in range(size))
        yield "it's '" + "x" * (size - 8) + "z'"


@pytest.mark.parametrize("name", NAMES)
def test_every_length_reads_back(tmp_path, name):
    path = tmp_path / "h.fits"
    for text in _texts():
        torchfits.write(path, torch.zeros(1), header={name: text}, overwrite=True)
        assert torchfits.read_header(path, 0)[name] == text
        torchfits.write(path, torch.zeros(1), overwrite=True)
        torchfits.update_header(
            path, {f"HIERARCH {name}" if "." in name else name: text}
        )
        assert torchfits.read_header(path, 0)[name] == text


def test_a_name_that_leaves_no_room_is_refused(tmp_path):
    path = tmp_path / "h.fits"
    name = "ESO " + "LONG " * 11 + "NAME"
    torchfits.write(path, torch.zeros(1), header={name: "a"})
    assert torchfits.read_header(path, 0)[name] == "a"
    with pytest.raises((ValueError, RuntimeError), match="leaves no room for a text"):
        torchfits.write(path, torch.zeros(1), header={name: "ab" * 20}, overwrite=True)
