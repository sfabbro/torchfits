"""Variable-length cells follow one rule on every writer.

A variable-length cell is 1-D: a number (a NumPy scalar, a 0-d array, a
Python number) is a cell of one value, ``None`` an empty cell, and a cell of
more dimensions raises ``ValueError`` naming the column. Without a TFORM the
cells take one dtype: their own when they share it, else NumPy's promotion of
them, except that integer cells stay exact (int64, else uint64, else
``ValueError``); Python-list cells are typed together by their numbers. With
a TFORM the cells are converted to it: a value it cannot hold raises
``ValueError``, and a fraction an integer cell drops warns.

1.4.0 refused cells of different dtypes on ``table.write``, ``table.writer``
and ``torchfits.write`` (an unsupported dtype), while ``insert_column`` took
the first cell's dtype (``[1, 2]`` then ``[3.5]`` stored ``[3]``; a boolean
first cell made ``[3]`` True), flattened an N-D cell and wrote a float
column's integer cells through CFITSIO unchecked.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

import torchfits
import torchfits.table as table

fits = pytest.importorskip("astropy.io.fits")

A = np.array


def _write(path, cells):
    table.write(path, {"a": cells}, overwrite=True)


def _writer(path, cells):
    with table.writer(path, overwrite=True) as stream:
        stream.write({"a": cells})


def _tf_write(path, cells):
    torchfits.write(path, {"a": cells}, overwrite=True)


def _hdulist(path, cells):
    torchfits.HDUList([torchfits.TableHDU({"a": cells})]).write(path, overwrite=True)


def _insert(path, cells):
    table.write(path, {"z": np.arange(len(cells))}, overwrite=True)
    table.insert_column(path, "a", cells)


WRITERS = {
    "write": _write,
    "writer": _writer,
    "torchfits.write": _tf_write,
    "HDUList": _hdulist,
    "insert_column": _insert,
}


def _tform(path):
    with fits.open(path) as hdul:
        header = hdul[1].header
        names = [header[f"TTYPE{i}"] for i in range(1, header["TFIELDS"] + 1)]
        return header[f"TFORM{names.index('a') + 1}"]


MIXED = [
    ("int64+list-fraction", [A([1, 2]), [3.5]], "1PD", [[1.0, 2.0], [3.5]]),
    (
        "int16+float64",
        [A([1, 2], dtype=np.int16), A([3.5])],
        "1PD",
        [[1.0, 2.0], [3.5]],
    ),
    ("list+float32", [[1, 2], A([3.5], dtype=np.float32)], "1PD", [[1.0, 2.0], [3.5]]),
    ("tensor+list", [torch.tensor([1, 2]), [3.5]], "1PD", [[1.0, 2.0], [3.5]]),
    ("float32+float64", [A([1.5], dtype=np.float32), A([0.1])], "1PD", [[1.5], [0.1]]),
    ("int32+int64", [A([1, 2], dtype=np.int32), A([2**40])], "1PK", [[1, 2], [2**40]]),
    (
        "uint16+int16",
        [A([40000], dtype=np.uint16), A([-3], dtype=np.int16)],
        "1PJ",
        [[40000], [-3]],
    ),
    ("bool+int", [A([True, False]), A([3])], "1PK", [[1, 0], [3]]),
    ("numpy-scalar", [A([1, 2]), np.int64(3)], "1PK", [[1, 2], [3]]),
    ("python-number", [A([1.5, 2.0]), 3], "1PD", [[1.5, 2.0], [3.0]]),
    ("none-cell", [A([1.5, 2.0]), None], "1PD", [[1.5, 2.0], []]),
    # Python-list cells keep the dtype their numbers are typed to, which
    # NumPy alone does not give them: [1, 2**64 - 1] alone is float64.
    (
        "int32+list-uint64",
        [A([1], dtype=np.int32), [1, 2**64 - 1]],
        "1PK",
        [[1], [1, 2**64 - 1]],
    ),
    (
        "float64+list-past-uint64",
        [A([0.5]), [1.5, 2**64]],
        "1PD",
        [[0.5], [1.5, 2.0**64]],
    ),
]


@pytest.mark.parametrize("writer", list(WRITERS))
@pytest.mark.parametrize(
    ("cells", "tform", "expected"),
    [case[1:] for case in MIXED],
    ids=[case[0] for case in MIXED],
)
def test_cells_take_one_dtype_on_every_writer(tmp_path, writer, cells, tform, expected):
    path = str(tmp_path / "t.fits")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        WRITERS[writer](path, list(cells))
    assert _tform(path).startswith(tform)
    assert table.read(path).to_pydict()["a"] == expected


@pytest.mark.parametrize("writer", list(WRITERS))
@pytest.mark.parametrize(
    "cells",
    [[A([-1]), A([2**64 - 1], dtype=np.uint64)], [[1, 2**64 - 1], A([-1])]],
    ids=["arrays", "list-and-array"],
)
def test_integer_cells_no_integer_dtype_holds_are_refused(tmp_path, writer, cells):
    # insert_column stored the list-and-array cells as float64, rounded.
    path = str(tmp_path / "t.fits")
    with pytest.raises(ValueError, match=r"column 'a': its integers run from -1 to"):
        WRITERS[writer](path, cells)


ND = [
    ("2-D-arrays", [np.zeros((2, 2)), np.ones((1, 2))], r"cell 0 has shape \(2, 2\)"),
    ("2-D-lists", [[[1, 2], [3, 4]], [[5, 6]]], r"cell 0 has shape \(2, 2\)"),
    ("ragged-lists", [[[1, 2], [3]], [5]], r"cell 0 is nested lists of different"),
    ("2-D-second", [A([1.0]), np.ones((1, 2))], r"cell 1 has shape \(1, 2\)"),
]


@pytest.mark.parametrize("writer", list(WRITERS))
@pytest.mark.parametrize(
    ("cells", "match"), [case[1:] for case in ND], ids=[case[0] for case in ND]
)
def test_a_cell_of_more_than_one_dimension_is_refused(tmp_path, writer, cells, match):
    path = str(tmp_path / "t.fits")
    with pytest.raises(
        ValueError, match=rf"column 'a': {match}.*variable-length cell is 1-D"
    ):
        WRITERS[writer](path, cells)


# With a TFORM: the schema's on the writers that take one, the column's on a
# column write.


def _schema_write(path, cells, tform):
    table.write(path, {"a": cells}, schema={"a": {"format": tform}}, overwrite=True)


def _schema_writer(path, cells, tform):
    with table.writer(path, schema={"a": {"format": tform}}, overwrite=True) as stream:
        stream.write({"a": cells})


def _format_insert(path, cells, tform):
    table.write(path, {"z": np.arange(len(cells))}, overwrite=True)
    table.insert_column(path, "a", cells, format=tform)


def _replace(path, cells, tform):
    zeros = [A([0]) for _ in cells]
    table.write(path, {"a": zeros}, schema={"a": {"format": tform}}, overwrite=True)
    table.replace_column(path, "a", cells)


FORMAT_WRITERS = {
    "write": _schema_write,
    "writer": _schema_writer,
    "insert_column": _format_insert,
    "replace_column": _replace,
}


@pytest.mark.parametrize("writer", list(FORMAT_WRITERS))
@pytest.mark.parametrize(
    "cells", [[A([1.5, 2.0]), A([-2.5])], [[1.5, 2.0], [-2.5]]], ids=["arrays", "lists"]
)
def test_a_fraction_an_integer_cell_drops_warns(tmp_path, writer, cells):
    path = str(tmp_path / "t.fits")
    with pytest.warns(
        RuntimeWarning,
        match=r"Column 'a' has int32 variable-length cells: 2 non-integral value\(s\) "
        r"will be truncated toward zero",
    ):
        FORMAT_WRITERS[writer](path, cells, "1PJ")
    assert _tform(path).startswith("1PJ")
    assert table.read(path).to_pydict()["a"] == [[1, 2], [-2]]


OUT_OF_RANGE = [
    (
        "1PJ",
        [A([1, 2]), A([3e9])],
        r"\[3000000000.0, 3000000000.0\] do not fit its int32",
    ),
    ("1PI", [A([1, 2]), A([70000])], r"\[70000, 70000\] do not fit its int16"),
    ("1PB", [A([1, 2]), A([-1])], r"\[-1, -1\] do not fit its uint8"),
]


@pytest.mark.parametrize("writer", list(FORMAT_WRITERS))
@pytest.mark.parametrize(
    ("tform", "cells", "match"), OUT_OF_RANGE, ids=[case[0] for case in OUT_OF_RANGE]
)
def test_a_value_the_cells_cannot_hold_is_refused(
    tmp_path, writer, tform, cells, match
):
    path = str(tmp_path / "t.fits")
    table.write(path, {"a": np.arange(2)}, overwrite=True)
    before = open(path, "rb").read()
    with pytest.raises(
        ValueError, match=rf"column 'a': variable-length values {match}"
    ):
        FORMAT_WRITERS[writer](path, cells, tform)
    if writer in ("write", "writer"):
        # Refused before anything was written: the file is the one before.
        assert open(path, "rb").read() == before


@pytest.mark.parametrize("writer", list(FORMAT_WRITERS))
def test_an_nd_cell_is_refused_under_a_tform(tmp_path, writer):
    path = str(tmp_path / "t.fits")
    with pytest.raises(ValueError, match=r"cell 0 has shape \(2, 2\)"):
        FORMAT_WRITERS[writer](path, [A([[1, 2], [3, 4]]), A([5])], "1PJ")


@pytest.mark.parametrize("writer", list(FORMAT_WRITERS))
def test_a_number_is_a_cell_of_one_value_under_a_tform(tmp_path, writer):
    path = str(tmp_path / "t.fits")
    FORMAT_WRITERS[writer](path, [A([1, 2]), np.int64(5)], "1PJ")
    assert table.read(path).to_pydict()["a"] == [[1, 2], [5]]
