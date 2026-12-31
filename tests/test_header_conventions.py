"""HIERARCH / CONTINUE round trips, in-place header edits, big headers."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

import torchfits
from _sums import without_sums
from torchfits.hdu import HDUList, Header, TableHDU, TensorHDU
from torchfits._io_engine._header_space import (
    cards_needed,
    edit_header_safely,
    header_free_cards,
)
from torchfits.header_parser import fast_parse_header_cards


def _primary_cards(path) -> list[str]:
    blob = open(path, "rb").read()
    out = []
    for i in range(0, len(blob), 80):
        card = blob[i : i + 80].decode("ascii")
        out.append(card)
        if card.startswith("END     "):
            return out
    return out


# ---------------------------------------------------------------------------
# HIERARCH and CONTINUE on write
# ---------------------------------------------------------------------------


LONG = "a 'quoted' value " + "x" * 150 + " &tail"


def test_hierarch_and_long_strings_round_trip(tmp_path):
    path = tmp_path / "h.fits"
    header = {
        "HIERARCH ESO TEL AMBI TEMP": (12.5, "deg C"),
        "ESO DET CHIP NAME": "CCD-44",
        "LONGKEYWORD": 3,
        "LONGSTR": (LONG, "a long string"),
        "ESO OBS LONG NOTE": LONG,
    }
    torchfits.write(str(path), torch.zeros(2, 2), header=header, overwrite=True)
    cards = _primary_cards(path)
    assert any(c.startswith("HIERARCH ESO TEL AMBI TEMP = 12.5") for c in cards)
    assert any(c.startswith("HIERARCH ESO DET CHIP NAME = 'CCD-44") for c in cards)
    assert any(c.startswith("CONTINUE  '") for c in cards)
    # The long-string convention is declared once (fitsverify warns otherwise).
    assert sum(c.startswith("LONGSTRN= 'OGIP 1.0'") for c in cards) == 1

    got = torchfits.read_header(str(path))
    assert got["ESO TEL AMBI TEMP"] == 12.5
    assert got["ESO DET CHIP NAME"] == "CCD-44"
    assert got["LONGKEYWORD"] == 3
    assert got["LONGSTR"] == LONG
    assert got["ESO OBS LONG NOTE"] == LONG
    assert [c.comment for c in got.cards if c.key == "LONGSTR"] == ["a long string"]

    # Writing the header read back reproduces the same cards.
    again = tmp_path / "again.fits"
    torchfits.write(str(again), torch.zeros(2, 2), header=got, overwrite=True)
    assert _primary_cards(again) == cards
    assert torchfits.read_header(str(again)) == got


def test_long_string_in_a_table_header(tmp_path):
    import torchfits.table as T

    path = tmp_path / "t.fits"
    T.write(
        str(path),
        {"A": np.arange(3, dtype=np.int32)},
        header={"NOTE": LONG, "HIERARCH ESO PRO CATG": "CAT"},
        overwrite=True,
    )
    header = torchfits.read_header(str(path), 1)
    assert header["NOTE"] == LONG
    assert header["LONGSTRN"] == "OGIP 1.0"
    assert header["ESO PRO CATG"] == "CAT"


# ---------------------------------------------------------------------------
# In-place edits reuse header padding; a header that must grow is republished
# ---------------------------------------------------------------------------


def _card(key: str, value: object) -> str:
    text = str(value) if not isinstance(value, str) else f"'{value:<8}'"
    if isinstance(value, bool):
        text = "T" if value else "F"
    return f"{key:<8}= {text:>20}".ljust(80)


def _full_header_file(path, *, free: int, with_ext: bool = True) -> bytes:
    """Primary 4x4 int16 image whose header has exactly *free* blank cards."""
    cards = [
        _card("SIMPLE", True),
        _card("BITPIX", 16),
        _card("NAXIS", 2),
        _card("NAXIS1", 4),
        _card("NAXIS2", 4),
        _card("EXTEND", True),
    ]
    filler = 36 - len(cards) - 1 - free
    cards += [f"COMMENT filler {i}".ljust(80) for i in range(filler)]
    header = ("".join(cards) + "END".ljust(80)).encode("ascii")
    header += b" " * (-len(header) % 2880)
    assert len(header) == 2880
    data = np.arange(16, dtype=">i2").tobytes()
    blob = header + data + b"\0" * (2880 - len(data))
    if with_ext:
        ext_cards = [
            _card("XTENSION", "IMAGE"),
            _card("BITPIX", -32),
            _card("NAXIS", 1),
            _card("NAXIS1", 3),
            _card("PCOUNT", 0),
            _card("GCOUNT", 1),
        ]
        ext = ("".join(ext_cards) + "END".ljust(80)).encode("ascii")
        ext += b" " * (-len(ext) % 2880)
        payload = np.array([1, 2, 3], dtype=">f4").tobytes()
        blob += ext + payload + b"\0" * (2880 - len(payload))
    path.write_bytes(blob)
    return blob


def test_header_free_cards_counts_the_padding(tmp_path):
    path = tmp_path / "f.fits"
    _full_header_file(path, free=5)
    assert header_free_cards(str(path), 0) == 5
    assert header_free_cards(str(path), 1) == 36 - 6 - 1
    _full_header_file(path, free=0)
    assert header_free_cards(str(path), 0) == 0
    assert header_free_cards(str(tmp_path / "missing.fits"), 0) is None


def test_cards_needed_is_an_upper_bound():
    header = Header({"OBJECT": "M31", "EXPTIME": 1.0})
    assert cards_needed(header, [("OBJECT", "M33")]) == 0
    assert cards_needed(header, [("FILTER", "r")]) == 1
    assert cards_needed(header, [("NOTE", LONG)]) >= 4
    assert cards_needed(header, [("HISTORY", ["a", "b"])]) == 2


@pytest.mark.parametrize("checksum", [False, True])
@pytest.mark.parametrize("hdu", [0, 1, 2, 3])
def test_a_header_that_grows_ahead_of_its_data(tmp_path, monkeypatch, hdu, checksum):
    """Its data are copied once, behind the new header, and not moved after a
    copy of the whole file. Both ways give the same bytes."""
    from torchfits._io_engine import _header_space

    source = tmp_path / "source.fits"
    image = torch.arange(5000, dtype=torch.int16).reshape(50, 100)
    lists = {"A": np.arange(700), "B": [np.arange(i % 9) for i in range(700)]}
    hdus = [
        TensorHDU(image, header={"OBJECT": "M31", "ORIGIN": "here"}),
        TableHDU(lists),
        TensorHDU(torch.rand(30, 40)),
        TableHDU({"C": np.arange(1000.0)}),
    ]
    HDUList(hdus).write(str(source))
    if checksum:
        torchfits.write_checksums(str(source), hdu)
    answers = []
    for name in ("steps.fits", "whole.fits"):
        path = tmp_path / name
        path.write_bytes(source.read_bytes())
        torchfits.update_header(
            str(path),
            {**{f"NEW{i}": i / 8 for i in range(75)}, "LONGNOTE": LONG},
            hdu=hdu,
            delete=[] if hdu else ["OBJECT"],
            history=["one more line"],
        )
        answers.append(without_sums(path.read_bytes()))
        whole = _header_space.edit_header_safely
        monkeypatch.setattr(
            _header_space,
            "edit_header_safely",
            lambda path, needs, edit, *, in_steps: whole(path, needs, edit),
        )
    assert answers[0] == answers[1]
    assert len(answers[0]) > source.stat().st_size
    if checksum:
        sums = torchfits.verify_checksums(str(tmp_path / "steps.fits"), hdu)
        assert sums["datastatus"] == sums["hdustatus"] == 1


def _setkey(*args: str) -> None:
    subprocess.run(
        [sys.executable, "-m", "torchfits.cli", "setkey", *args],
        check=True,
        capture_output=True,
        text=True,
    )


def test_setkey_reuses_padding_in_place(tmp_path):
    path = tmp_path / "pad.fits"
    blob = _full_header_file(path, free=3)
    inode = os.stat(path).st_ino
    _setkey(str(path), "-k", "OBSERVER", "--value", "someone")
    _setkey(str(path), "-k", "HIERARCH ESO DET CHIP NAME", "--value", "CCD-44")
    after = path.read_bytes()
    assert os.stat(path).st_ino == inode  # edited in place, not replaced
    assert len(after) == len(blob)
    assert after[2880:] == blob[2880:]  # only header bytes changed
    header = torchfits.read_header(str(path))
    assert header["OBSERVER"] == "someone"
    assert header["ESO DET CHIP NAME"] == "CCD-44"


def test_setkey_republishes_when_the_header_must_grow(tmp_path):
    path = tmp_path / "full.fits"
    blob = _full_header_file(path, free=0)
    keep = tmp_path / "link.fits"
    os.link(path, keep)  # the original inode must never be shifted in place
    _setkey(str(path), "-k", "OBSERVER", "--value", "someone")
    after = path.read_bytes()
    assert keep.read_bytes() == blob  # old inode untouched
    assert len(after) == len(blob) + 2880
    assert after[2 * 2880 :] == blob[2880:]  # data units moved whole
    header = torchfits.read_header(str(path))
    assert header["OBSERVER"] == "someone"
    assert torchfits.read(str(path)).tolist() == np.arange(16).reshape(4, 4).tolist()
    assert torchfits.read(str(path), hdu=1).tolist() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("free", [2, 1])
def test_write_checksums_in_place_or_republished(tmp_path, free):
    path = tmp_path / "sum.fits"
    blob = _full_header_file(path, free=free)
    keep = tmp_path / "link.fits"
    os.link(path, keep)
    torchfits.write_checksums(str(path), 0)
    assert torchfits.verify_checksums(str(path), 0)["status"] == "ok"
    if free == 2:
        # CHECKSUM + DATASUM fit in the padding: same inode, same size.
        assert os.path.samefile(path, keep)
        assert len(path.read_bytes()) == len(blob)
    else:
        assert keep.read_bytes() == blob
        assert len(path.read_bytes()) == len(blob) + 2880


def test_failed_republish_leaves_the_file_untouched(tmp_path):
    path = tmp_path / "full.fits"
    blob = _full_header_file(path, free=0)

    def boom(target: str) -> None:
        torchfits.io._write_header_cards_if_supported(target, 0, {"OBSERVER": "x"})
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError, match="disk full"):
        edit_header_safely(str(path), {0: 1}, boom)
    assert path.read_bytes() == blob
    assert sorted(p.name for p in tmp_path.iterdir()) == ["full.fits"]


# ---------------------------------------------------------------------------
# Huge HISTORY / COMMENT blocks
# ---------------------------------------------------------------------------


def test_huge_history_block_round_trips(tmp_path):
    path = tmp_path / "hist.fits"
    header = Header({"OBJECT": "X"})
    header["HISTORY"] = [f"step {i}" for i in range(20_000)]
    header["COMMENT"] = [f"note {i}" for i in range(5_000)]
    torchfits.write(str(path), torch.zeros(2, 2), header=header, overwrite=True)
    got = torchfits.read_header(str(path))
    assert got.get_history() == [f"step {i}" for i in range(20_000)]
    assert got.get_comment()[-5_000:] == [f"note {i}" for i in range(5_000)]
    assert got["HISTORY"] == "step 19999"
    with torchfits.open(str(path)) as hdul:
        assert len(hdul[0].header.get_history()) == 20_000


def test_commentary_fast_path_keeps_parser_semantics():
    cards = [
        "LONG    = 'abc&'".ljust(80),
        "COMMENT a comment".ljust(80),
        "COMMENT = 'not a value card for CONTINUE'".ljust(80),
        "HISTORY a history".ljust(80),
        "END".ljust(80),
    ]
    parsed = fast_parse_header_cards("".join(cards))
    # The '&' that no CONTINUE continued is part of the value again.
    assert parsed[0] == ("LONG", "abc&", "")
    assert parsed[1] == ("COMMENT", "a comment", "")
    assert parsed[3] == ("HISTORY", "a history", "")


def test_a_header_of_an_old_file_can_be_written_again(tmp_path):
    """The names of its cards need not be what the standard allows."""
    path = str(tmp_path / "a.fits")
    names = ["ABC", "IPPS-B/P", "A*", "AB#", "A?C", "AB1", "ESO [X/Y] (MM)", "A+B"]
    header = torchfits.Header([(name, number, "") for number, name in enumerate(names)])
    torchfits.write(path, torch.zeros(3), header=header)
    fits = pytest.importorskip("astropy.io.fits")
    written = {card.keyword: card.value for card in fits.getheader(path).cards}
    assert {name: written[name] for name in names} == dict(header)
    # A name with a wildcard is only itself.
    torchfits.update_header(path, {"HIERARCH A*": 10}, delete=["HIERARCH AB#"])
    after = torchfits.read_header(path)
    assert "AB#" not in after
    assert [after[name] for name in ("ABC", "A*", "AB1")] == [0, 10, 5]
    # What somebody types is checked.
    with pytest.raises(ValueError, match="'X/Y' is not a valid FITS keyword"):
        torchfits.write(path, torch.zeros(3), header={"X/Y": 1}, overwrite=True)
    torchfits.write(path, torch.zeros(3), header={"HIERARCH X/Y": 1}, overwrite=True)
    assert torchfits.read_header(path)["X/Y"] == 1
