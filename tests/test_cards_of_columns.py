"""The cards that describe a column go with it when other columns come and go."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

import torchfits
from torchfits import table

# By the number of the column: what the standard has, also for a second coordinate
# system, and what VizieR and STILTS write.
STEMS = {
    "TUNIT": "m",
    "TDISP": "I7",
    "TLMIN": 0,
    "TLMAX": 99,
    "TDMIN": 1,
    "TDMAX": 8,
    "TCTYP": "RA---TAN",
    "TCUNI": "deg",
    "TCRPX": 5.5,
    "TCRVL": 10.25,
    "TCDLT": -0.5,
    "TCROT": 1.5,
    "TCRDE": 0.5,
    "TCSYE": 0.25,
    "TCNAM": "a name",
    "TRPOS": 2.5,
    "TCOMM": "what it is",
    "TUCD": "pos.eq.ra",
    "TUTYP": "a:b.c",
}
OF_OTHERS = {"TCTY2": "x", "TUCD": "y", "TUCD2AB": "z", "TIME2": 3, "TEMP2A": 4}


def cards_of(number: int) -> dict[str, object]:
    found = {f"{stem}{number}": value for stem, value in STEMS.items()}
    letters = ("TCTYP", "TCRPX", "TCRVL", "TCDLT", "TCNAM", "TCUNI", "TRPOS")
    return found | {f"{stem}{number}B": STEMS[stem] for stem in letters}


@pytest.fixture
def path(tmp_path) -> str:
    """Three columns. The one in the middle has all of these cards."""
    path = str(tmp_path / "t.fits")
    rows = {name: np.arange(4) for name in "ABC"}
    table.write(path, rows, header={**cards_of(2), **OF_OTHERS})
    check(path, 2)
    return path


def check(path: str, number: int | None) -> None:
    header = torchfits.read_header(path, 1)
    known = fits.getheader(path, 1)
    names = [header[f"TTYPE{n}"] for n in range(1, header["TFIELDS"] + 1)]
    assert number is None or names[number - 1] == "B"
    expected = {} if number is None else cards_of(number)
    begin = tuple(STEMS)
    found = {key: header[key] for key in header if key.startswith(begin)}
    assert found == expected | {k: v for k, v in OF_OTHERS.items() if k in found}
    for key, value in (expected | OF_OTHERS).items():
        assert header[key] == known[key] == value, key


def test_a_new_column_in_front(path):
    table.insert_column(path, "NEW", np.arange(4), index=0)
    check(path, 3)
    table.insert_column(path, "LAST", np.arange(4))
    check(path, 3)


@pytest.mark.parametrize(
    "gone, number", [("A", 1), ("C", 2), ("B", None), ("AC", 1), ("AB", None)]
)
def test_columns_that_go(path, gone, number):
    table.drop_columns(path, list(gone))
    check(path, number)


def test_a_table_with_two_digits(tmp_path):
    path = str(tmp_path / "t.fits")
    rows = {f"C{n}": np.arange(4) for n in range(1, 13)}
    rows["B"] = rows.pop("C10")  # the last one
    table.write(path, rows, header={**cards_of(12), **OF_OTHERS})
    table.drop_columns(path, ["C1", "C2"])
    check(path, 10)
    table.drop_columns(path, ["C3"])
    check(path, 9)
    table.insert_column(path, "NEW", np.arange(4), index=0)
    check(path, 10)


def test_a_copy_with_fewer_columns(path, tmp_path):
    other = str(tmp_path / "other.fits")
    with torchfits.open(path) as file:
        file[1].select(["C", "B"]).materialize().to_fits(other)
    header = torchfits.read_header(other, 1)
    number = 1 + (header["TTYPE1"] != "B")
    check(other, number)
