"""Names of columns. A reader finds the whole name, or nobody gets to write it."""

import os

import fitsio
import numpy as np
import pytest
from astropy.io import fits

import torchfits
from torchfits import _native

LONG = "n" * 67
GOOD = ["a", "FLUX", "x y", "a'b", " x", "1", "a&", "~!", LONG + "1", "'" * 34]
# The names that a table should get, and what the error says about them.
WRONG = [
    ([LONG + "12"], "more than 68 characters"),
    (["'" * 34 + "x"], "more than 68 characters"),
    ([""], "it is empty"),
    (["  "], "it is empty"),
    (["é"], "unexpected byte 195 at index 0"),
    (["a\0b"], "unexpected byte 0 at index 1"),
    (["a\nb"], "unexpected byte 10 at index 1"),
]
SAME = [["flux", "FLUX"], ["x", "y", "X "]]


def table(names):
    return {name: np.arange(3, dtype="i4") + index for index, name in enumerate(names)}


def names_in(path, hdu=1):
    """The names for torchfits, Astropy and CFITSIO."""
    others = fits.getdata(path, hdu).columns.names, fitsio.FITS(str(path))[hdu].get_colnames()
    return [_native.read_colnames(str(path), hdu), *map(list, others)]


@pytest.mark.filterwarnings("ignore:It is strongly recommended")
def test_good_names(tmp_path):
    path = tmp_path / "a.fits"
    _native.write_table(str(path), table(GOOD))
    assert names_in(path) == [GOOD] * 3
    # They can trade places.
    turned = GOOD[1:] + GOOD[:1]
    _native.rename_columns(str(path), 1, dict(zip(GOOD, turned)))
    assert names_in(path) == [turned] * 3
    # The case of a letter can change, and a long unit has more than one card.
    unit = "erg / (" + "cm2 " * 30 + ")"
    _native.write_table(str(path), table(["flux"]), schema={"flux": {"unit": unit}}, replace=True)
    _native.rename_columns(str(path), 1, {"flux": "Flux"})
    assert names_in(path) == [["Flux"]] * 3
    assert fits.getheader(path, 1)["TUNIT1"] == unit


def test_wrong_names(tmp_path):
    path = tmp_path / "a.fits"
    for names, error in WRONG + [(names, "the same name") for names in SAME]:
        for write in (
            lambda columns: _native.write_table(str(path), columns),
            lambda columns: _native.write_file(str(path), [{"_raw_data": columns, "header": {}}]),
        ):
            with pytest.raises(ValueError, match=error):
                write(table(names))
            assert os.listdir(tmp_path) == []

    old = ["one", "two", "three"]
    _native.write_table(str(path), table(old))
    before = path.read_bytes()
    for names, error in WRONG:
        with pytest.raises(ValueError, match=error):
            _native.rename_columns(str(path), 1, dict(zip(old, names)))
    for names in [*SAME, ["TWO"], ["four", "three "]]:
        with pytest.raises(RuntimeError, match="already exists"):
            _native.rename_columns(str(path), 1, dict(zip(old, names)))
    assert path.read_bytes() == before


def test_others_can_have_the_same_name(tmp_path):
    """A file that has it already can still change. The second one has its number as a name."""
    path = tmp_path / "a.fits"
    _native.write_table(str(path), table(["a", "b", "c"]))
    _native.write_cards(str(path), 1, [("TTYPE2", "A")])
    _native.rename_columns(str(path), 1, {"c": "d"})
    assert [fits.getheader(path, 1)[f"TTYPE{i}"] for i in (1, 2, 3)] == ["a", "A", "d"]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("wrong", ["two cards", "a byte that no header may hold"])
def test_a_change_finds_the_name_that_readers_give(tmp_path, wrong):
    """Whoever changes a table once took the last card with a name, and also bytes that readers leave out."""
    path = tmp_path / "a.fits"
    _native.write_table(str(path), table(["a", "b", "c"]), header={"OTHER": 1})
    data = path.read_bytes()
    if wrong == "two cards":
        old = next(data[at : at + 80] for at in range(2880, len(data), 80) if data[at:].startswith(b"OTHER   "))
        data = data.replace(old, b"TTYPE2  = 'z       '".ljust(80))
    else:
        data = data.replace(b"TTYPE2  = 'b       '", b"TTYPE2  = 'b\x88      '")
    path.write_bytes(data)
    assert _native.read_colnames(str(path), 1) == ["a", "b", "c"]
    new = np.array([7, 8], "i4")
    torchfits.table.update_rows(str(path), {"b": new}, slice(0, 2))
    torchfits.table.append_rows(str(path), {name: new for name in "abc"})
    assert torchfits.read(str(path), mode="table")["b"].tolist() == [7, 8, 3, 7, 8]
    torchfits.table.rename_columns(str(path), {"b": "B1"})
    assert _native.read_colnames(str(path), 1) == ["a", "B1", "c"]
    torchfits.table.drop_columns(str(path), ["B1"])
    assert _native.read_colnames(str(path), 1) == ["a", "c"]
    assert torchfits.read(str(path), mode="table")["c"].tolist() == [2, 3, 4, 7, 8]
