"""Columns of text whose cells have several texts each (``TDIMn``).

Astropy and fitsio end each of them with zero bytes, and torchfits with blanks. A
plain read gives one text for each row, in which each part keeps its width.
"""

import importlib

import numpy as np
import pytest

import torchfits
from torchfits import table

fits = importlib.import_module("astropy.io.fits")

NAMES = [["ab", "cdef", "g"], ["", "h", ""]]
JOINED = ["ab  cdefg", "    h"]


@pytest.fixture
def path(tmp_path):
    """A table of Astropy, in which zero bytes end the texts."""
    path = str(tmp_path / "names.fits")
    names = fits.Column("S", "12A", dim="(4,3)", array=np.array(NAMES, "S4"))
    count = fits.Column("N", "J", array=[1, 2])
    fits.BinTableHDU.from_columns([names, count]).writeto(path)
    with open(path, "rb") as file:
        assert b"ab\0\0cdefg\0\0\0" in file.read()
    return path


def texts_in(path):
    return [[str(s).rstrip() for s in row] for row in fits.getdata(path, 1)["S"]]


@pytest.mark.parametrize("encoding", ["ascii", "utf-8", "latin-1", "cp1252"])
def test_every_part_is_there(path, encoding):
    got = table.read(path, encoding=encoding)
    assert got["S"].to_pylist() == JOINED
    padded = table.read(path, encoding=encoding, strip=False)
    assert padded["S"].to_pylist() == [text.ljust(12) for text in JOINED]
    whole = table.read(path, encoding=encoding, shape_cells=True)
    assert whole["S"].to_pylist() == NAMES
    found = table.read(path, encoding=encoding, where="S = 'ab  cdefg'")
    assert found["N"].to_pylist() == [1]
    assert not table.read(path, encoding=encoding, where="S = 'ab'").num_rows
    batches = table.scan(path, encoding=encoding, batch_size=1)
    assert [batch["S"][0].as_py() for batch in batches] == JOINED


def test_bytes_stay_those_of_the_file(path):
    raw = table.read(path, decode_bytes=False)["S"].to_pylist()
    assert raw[0] == b"ab\0\0cdefg\0\0\0"
    codes = table.read_torch(path)["S"]
    assert bytes(codes[0].tolist()) == raw[0]
    assert table.read_torch(path, shape_cells=True)["S"].shape == (2, 3, 4)


def test_a_format_with_the_width_of_the_parts(tmp_path):
    """``12A4`` says the same as TDIM, in files that are older than it."""
    path = str(tmp_path / "old.fits")
    column = fits.Column("S", "12A", array=np.array(["x"], "S12"))
    fits.BinTableHDU.from_columns([column]).writeto(path)
    with open(path, "rb") as file:
        data = file.read()
    data = data.replace(b"'12A     '", b"'12A4    '")
    data = data.replace(b"x".ljust(12, b"\0"), b"ab\0\0cdefg\0\0\0")
    with open(path, "wb") as file:
        file.write(data)
    assert table.read(path)["S"].to_pylist() == JOINED[:1]


def test_a_copy_of_the_table_has_all_of_them(path, tmp_path):
    copy = str(tmp_path / "copy.fits")
    table.write(copy, table.read(path, include_fits_metadata=True))
    assert texts_in(copy) == NAMES
    assert fits.getheader(copy, 1)["TDIM1"] == "(4,3)"


def payloads(path):
    import pyarrow as pa

    of_astropy = importlib.import_module("astropy.table").Table
    count = np.array([1, 2], "i4")
    kinds = {
        "bytes": np.array(NAMES, "S4"),
        "str": np.array(NAMES),
        "wide": np.array(NAMES, "U9"),
        "objects": np.array(NAMES, object),
        "lists": NAMES,
        "arrays": [np.array(row) for row in NAMES],
        "arrow": pa.array(NAMES, pa.list_(pa.string(), 3)),
        "tensor": table.read_torch(path)["S"],
        "cells": table.read_torch(path, shape_cells=True)["S"],
    }
    for name, texts in kinds.items():
        yield name, {"S": texts, "N": count}
    yield "FITS_rec", fits.getdata(path, 1)
    yield "Table", of_astropy.read(path)
    yield "Arrow table", table.read(path, shape_cells=True)
    yield "joined Arrow table", table.read(path)
    fitsio = pytest.importorskip("fitsio")
    yield "fitsio", fitsio.read(path)


NAMES_OF_PAYLOADS = [
    "bytes",
    "str",
    "wide",
    "objects",
    "lists",
    "arrays",
    "arrow",
    "tensor",
    "cells",
    "FITS_rec",
    "Table",
    "Arrow table",
    "joined Arrow table",
    "fitsio",
]


@pytest.mark.parametrize("which", NAMES_OF_PAYLOADS)
def test_changes_of_rows_take_them_in_any_form(path, which):
    """Some of these forms put Python's own spelling of a list into the cells."""
    rows = dict(payloads(path))[which]
    table.append_rows(path, rows)
    assert texts_in(path) == NAMES * 2
    table.insert_rows(path, rows, row=1)
    assert texts_in(path) == NAMES[:1] + NAMES + NAMES[1:] + NAMES
    table.update_rows(path, rows, slice(1, 3))
    table.update_rows(path, rows, slice(0, 2))
    assert texts_in(path) == NAMES + NAMES[1:] * 2 + NAMES
    assert fits.getheader(path, 1)["TFORM1"] == "12A"


@pytest.mark.parametrize("which", ["objects", "lists", "arrays", "arrow", "Table"])
def test_new_tables_and_columns_take_them(path, tmp_path, which):
    rows = dict(payloads(path))[which]
    new = str(tmp_path / "new.fits")
    for write in (table.write, torchfits.write):
        write(new, rows, overwrite=True)
        assert texts_in(new) == NAMES
    with table.writer(new, overwrite=True) as out:
        out.write(rows)
        out.write(rows)
    assert texts_in(new) == NAMES * 2
    table.replace_column(path, "S", rows["S"])
    assert texts_in(path) == NAMES
    table.insert_column(path, "T", rows["S"])
    assert [list(map(str, row)) for row in fits.getdata(path, 1)["T"]] == NAMES


def test_a_missing_text_is_an_empty_one(path):
    hidden = np.ma.masked_equal(np.array(NAMES), "cdef")
    lists = [["ab", None, "g"], None]
    for texts, last in ((hidden, NAMES[1]), (lists, ["", "", ""])):
        for write in (table.write, torchfits.write):
            write(path, {"S": texts}, overwrite=True)
            assert texts_in(path) == [["ab", "", "g"], last]
        table.append_rows(path, {"S": texts})
        assert texts_in(path)[2:] == [["ab", "", "g"], last]


def test_another_number_of_texts(path):
    for few in (np.array([["a", "b"]]), [["a", "b"]], np.array([[["a"], ["b"]]])):
        for change in (table.append_rows, lambda *a: table.insert_rows(*a, row=0)):
            with pytest.raises(ValueError, match="has 3 texts in each row.* have 2"):
                change(path, {"S": few, "N": [3]})
    with pytest.raises(ValueError, match="different numbers of texts"):
        table.append_rows(path, {"S": [["a", "b", "c"], ["d"]], "N": [3, 4]})
    assert texts_in(path) == NAMES
    # A new column has the cells that somebody gives it, in a format that fits.
    table.replace_column(path, "S", np.array([["a", "b"], ["c", "long one"]]))
    header = fits.getheader(path, 1)
    assert (header["TFORM1"], header["TDIM1"]) == ("16A", "(8,2)")
    assert texts_in(path) == [["a", "b"], ["c", "long one"]]


def test_one_text_per_row_can_have_an_axis_of_its_own(tmp_path):
    path = str(tmp_path / "plain.fits")
    table.write(path, {"S": np.array(["ab", "c"])})
    table.append_rows(path, {"S": np.array([["d"], ["ef"]])})
    assert table.read(path)["S"].to_pylist() == ["ab", "c", "d", "ef"]
    with pytest.raises(ValueError, match="has one text in each row.* have 2"):
        table.append_rows(path, {"S": np.array([["d", "ef"]])})


def test_a_text_that_is_too_long_for_its_part(path):
    with pytest.warns(RuntimeWarning, match="has width 4: 1 value"):
        table.append_rows(path, {"S": [["too long", "b", "c"]], "N": [3]})
    assert texts_in(path)[-1] == ["too", "b", "c"]
    with pytest.warns(RuntimeWarning, match="has width 4: 2 value"):
        table.replace_column(path, "S", [["too long", "b", "c"]] * 2 + [["d"] * 3])
    assert fits.getheader(path, 1)["TDIM1"] == "(4,3)"


def test_a_format_that_the_texts_cannot_share(tmp_path):
    path = str(tmp_path / "new.fits")
    names = np.array([["ab", "c"]])
    table.write(path, {"S": names}, schema={"S": {"format": "10A"}})
    header = fits.getheader(path, 1)
    assert (header["TFORM1"], header["TDIM1"]) == ("10A", "(5,2)")
    with pytest.raises(ValueError, match="cannot share.*pass format '8A' or '10A'"):
        table.write(path, {"S": names}, schema={"S": {"format": "9A"}}, overwrite=True)
    with pytest.raises(ValueError, match="cannot share"):
        table.insert_column(path, "T", names, format="5A")
    assert fits.getheader(path, 1)["TFIELDS"] == 1


def test_cells_of_numbers_and_nulls_are_no_texts(tmp_path):
    path = str(tmp_path / "numbers.fits")
    table.write(path, {"X": np.ma.masked_equal([[1, 2], [3, 4]], 3)})
    table.append_rows(path, {"X": np.ma.masked_equal([[3, 3], [5, 3]], 3)})
    table.append_rows(path, {"X": [None]})
    cells = table.read(path)["X"].to_pylist()
    assert cells == [[1, 2], [None, 4], [None, None], [5, None], [None, None]]
    table.append_rows(path, {"X": [[None, None], [5, None]]})
    assert table.read(path)["X"].to_pylist()[-2:] == [[None, None], [5, None]]


def test_every_batch_puts_them_into_the_same_places(tmp_path):
    """Shorter texts than those of the first batch moved to the left in their cells."""
    path = str(tmp_path / "batches.fits")
    first = np.array(NAMES)
    later = [["x", "y", "zz"], ["", "", "u"]]
    for start in (first, first.tolist(), first.astype("S")):
        with table.writer(path, overwrite=True) as out:
            out.write({"S": start})
            for batch in (np.array(later), np.array(later, "U9"), later):
                out.write({"S": batch})
            out.write({"S": ["x   y   zz", "        u"]})
        assert texts_in(path) == NAMES + later * 4
    for batch, message in (
        (np.array([["x", "y"]]), "has 3 texts in each row, and these rows have 2"),
        ([["x", "y", "z", "u"]], "has 3 texts in each row, and these rows have 4"),
        ([["x", "y", "wider"]], "5-character string does not fit the 4 characters"),
    ):
        with pytest.raises(ValueError, match=message):
            with table.writer(path, overwrite=True) as out:
                out.write({"S": first})
                out.write({"S": batch})
    assert texts_in(path) == NAMES + later * 4


def copies(path, copy):
    """Every way to a copy of the table at *path*."""
    header = torchfits.read_header(path, 1)

    def by_batches():
        with table.writer(copy, header=header, overwrite=True) as out:
            out.write(table.read_torch(path))

    return {
        "open": lambda: torchfits.open(path).write(copy, overwrite=True),
        "write": lambda: torchfits.write(copy, torchfits.open(path), overwrite=True),
        "read_torch": lambda: table.write(
            copy, table.read_torch(path), header=header, overwrite=True
        ),
        "writer": by_batches,
        "read": lambda: table.write(
            copy, table.read(path, include_fits_metadata=True), overwrite=True
        ),
    }


@pytest.mark.parametrize("which", ["open", "write", "read_torch", "writer", "read"])
def test_a_copy_has_texts_and_no_numbers(path, tmp_path, which):
    copy = str(tmp_path / "copy.fits")
    copies(path, copy)[which]()
    header = torchfits.read_header(copy, 1)
    assert (header["TFORM1"], header["TDIM1"]) == ("12A", "(4,3)")
    assert texts_in(copy) == NAMES


def test_other_columns_can_change_beside_them(path):
    table.insert_column(path, "X", np.array([1.0, 2.0]))
    table.replace_column(path, "N", np.array([3, 4], "i4"))
    assert texts_in(path) == NAMES
    assert table.read(path, columns=["N", "X"]).to_pydict() == {
        "N": [3, 4],
        "X": [1.0, 2.0],
    }


def test_what_is_behind_the_end_of_a_text_means_nothing(path):
    with open(path, "rb") as file:
        data = file.read()
    with open(path, "wb") as file:
        file.write(data.replace(b"ab\0\0cdefg\0\0\0", b"ab\0xcdefg\0yz"))
    for encoding in ("ascii", "cp1252"):
        assert table.read(path, encoding=encoding)["S"].to_pylist() == JOINED
        whole = table.read(path, encoding=encoding, shape_cells=True)
        assert whole["S"].to_pylist() == NAMES
    assert table.read(path, where="S = 'ab  cdefg'")["N"].to_pylist() == [1]
    table.append_rows(path, table.read_torch(path))
    table.insert_column(path, "X", np.arange(4))
    assert table.read(path)["S"].to_pylist() == JOINED * 2


@pytest.mark.parametrize("form", [np.array, list])
def test_a_new_width_for_the_texts_of_a_column(path, form):
    """The cells kept their 12 characters, in which 3 texts of 5 have no room."""
    names = [["ab", "cdefg", "h"], ["i", "", "jk"]]
    table.replace_column(path, "S", form(names), dim="(5,3)")
    header = torchfits.read_header(path, 1)
    assert (header["TFORM1"], header["TDIM1"]) == ("15A", "(5,3)")
    assert texts_in(path) == names


def test_a_tdim_that_the_format_has_no_room_for(path, tmp_path):
    names, new = np.array(NAMES), str(tmp_path / "new.fits")
    layout = {"format": "6A", "dim": "(5,3)"}
    with pytest.raises(ValueError, match="needs 15 elements in a cell.* '6A' has 6"):
        table.write(new, {"S": names}, schema={"S": layout})
    with pytest.raises(ValueError, match="needs 15 elements in a cell.* '6A' has 6"):
        table.insert_column(path, "T", names, **layout)
    with pytest.raises(ValueError, match="needs 6 elements in a cell.* '4J' has 4"):
        layout = {"format": "4J", "dim": "(3,2)"}
        table.write(new, {"n": np.arange(8).reshape(2, 4)}, schema={"n": layout})


@pytest.mark.parametrize("form", ["15A5", "15A"])
def test_rows_for_a_table_from_before_tdim(tmp_path, form):
    """``15A5`` says that a cell has three texts of 5 characters. With a TDIM that is
    smaller than the cell, nobody knows what the rest is."""
    path = str(tmp_path / "old.fits")
    column = fits.Column("S", "15A", array=np.array(["ab   cd   ef"]))
    hdu = fits.BinTableHDU.from_columns([column])
    if form == "15A":
        hdu.header["TDIM1"] = "(5,2)"
    hdu.writeto(path)
    with open(path, "rb") as file:
        data = file.read()
    with open(path, "wb") as file:
        file.write(data.replace(b"'15A     '", f"'{form:8}'".encode()))
    count = 3 if form == "15A5" else 2
    new = ["g", "", "h"][:count]
    table.append_rows(path, {"S": [new]})
    for encoding in ("ascii", "cp1252"):
        got = table.read(path, encoding=encoding)["S"].to_pylist()
        assert got == ["ab   cd   ef", "g         h" if count == 3 else "g"]
    with pytest.raises(ValueError, match=f"has {count} texts in each row"):
        table.append_rows(path, {"S": [["a"] * (count + 1)]})
