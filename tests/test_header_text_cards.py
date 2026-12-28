"""COMMENT, HISTORY and nameless cards: every line, as it is in the file."""

from __future__ import annotations

import pytest
import torch

import torchfits
from native_calls import IS_OLD
from torchfits.cli.main import main
from torchfits.header_parser import fast_parse_header_cards

LINES = ["step one", "  col1   col2", "     1      2", "", "end"]
CARDS = [
    *(f"HISTORY {line}" for line in LINES),
    *(f"COMMENT {line}" for line in LINES),
    *(f"        {line}" for line in LINES[:3]),
    "GAIN    =                  1.5 / electrons per count",
    "GAIN    =                  2.5 / of the other half",
]


def _write(path, *, table=False) -> str:
    """A file with the text cards CARDS, which no writer of torchfits has made."""
    if table:
        torchfits.table.write(str(path), {"A": [1, 2]})
    else:
        torchfits.write(str(path), torch.zeros(2, 2))
    raw = path.read_bytes()
    first = 2880 * int(table)
    text = raw[first : first + 2880].decode()
    cards = [text[i : i + 80] for i in range(0, 2880, 80)]
    end = cards.index("END".ljust(80))
    cards = [*cards[:end], *(card.ljust(80) for card in CARDS), "END"]
    block = "".join(cards)
    block = block.ljust(-(-len(block) // 2880) * 2880).encode()
    path.write_bytes(raw[:first] + block + raw[first + 2880 :])
    return str(path)


@pytest.mark.skipif(IS_OLD, reason="this bolide drops the blanks before a text")
def test_blanks_before_a_text_stay(tmp_path):
    path = _write(tmp_path / "in.fits")
    header = torchfits.read_header(path)
    assert header.get_history() == LINES
    assert header.get_comment()[-len(LINES) :] == LINES
    assert torchfits.read_keys(path, ["HISTORY"]) == {"HISTORY": "end"}

    copy = str(tmp_path / "copy.fits")
    torchfits.write(copy, torch.zeros(2, 2), header=header)
    copied = torchfits.read_header(copy)
    assert copied.get_history() == LINES
    assert copied.get_comment() == header.get_comment()

    # A card without a value, named or not, is a text as well.
    texts = "HIERARCH NOEQUALS".ljust(80) + "NOVALUE   text".ljust(80)
    assert fast_parse_header_cards(texts) == [
        ("HIERARCH", " NOEQUALS", ""),
        ("NOVALUE", "  text", ""),
    ]


@pytest.mark.parametrize("table", [False, True])
def test_the_header_of_read_has_every_card(tmp_path, table):
    path = _write(tmp_path / "in.fits", table=table)
    expected = torchfits.read_header(path, hdu=int(table))
    if table:
        data, header = torchfits.table.read_torch(path, hdu=1, return_header=True)
    else:
        data, header = torchfits.read(path, return_header=True)
    assert header.get_history() == expected.get_history()
    assert header.get_comment() == expected.get_comment()
    assert header["GAIN"] == 1.5
    assert header["GAIN_COMMENT"] == "electrons per count"
    assert header["HISTORY"] == "end"
    assert [value for key, value, _ in header.cards if key == "GAIN"] == [1.5, 2.5]

    if not table:
        copies = tmp_path / "a.fits", tmp_path / "b.fits"
        torchfits.write(str(copies[0]), data, header=header)
        torchfits.write(str(copies[1]), data, header=expected)
        assert copies[0].read_bytes() == copies[1].read_bytes()


def test_the_command_line_shows_text_cards_as_they_are(tmp_path, capsys):
    path = _write(tmp_path / "in.fits")
    assert main(["header", path]) == 0
    shown = capsys.readouterr().out.splitlines()
    for card in torchfits.read_header(path).cards:
        if card.key in ("HISTORY", "COMMENT", ""):
            assert f"{card.key:8}{card.value}".rstrip() in shown

    # Such lines are a template for setkey, which adds no blank to them.
    template = tmp_path / "cards.txt"
    template.write_text("\n".join(line for line in shown if line.startswith("HISTORY")))
    other = str(tmp_path / "other.fits")
    torchfits.write(other, torch.zeros(2, 2))
    assert main(["setkey", other, "--template", str(template)]) == 0
    assert (
        torchfits.read_header(other).get_history()
        == torchfits.read_header(path).get_history()
    )
