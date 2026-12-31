"""Columns whose rows are arrays of different lengths are written as one array.

Nobody can see that in a file: every way to write such a column gives the same bytes, warnings and
errors as when the writers get the cells one by one.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pyarrow as pa
import pytest
import torch

from torchfits import table
from torchfits._io_engine import _ragged

DTYPES = (
    "bool uint8 int8 int16 uint16 int32 uint32 int64 uint64 float32 float64 "
    "complex64 complex128"
).split()
SIZES = (3, 0, 1, 5, 0, 2)


def _array(dtype: str, size: int, start: int = 0):
    values = np.arange(start, start + size)
    if dtype == "bool":
        return values % 3 == 0
    if dtype.startswith("complex"):
        return (values + 1j * values[::-1]).astype(dtype)
    return values.astype(dtype)


def _arrays(dtype: str, sizes=SIZES):
    return [_array(dtype, size, 7 * at) for at, size in enumerate(sizes)]


def _objects(cells):
    out = np.empty(len(cells), dtype=object)
    out[:] = cells
    return out


def _tensors(dtype: str, sizes=SIZES):
    return [torch.from_numpy(cell) for cell in _arrays(dtype, sizes)]


def _lists(dtype: str, sizes=SIZES):
    return [cell.tolist() for cell in _arrays(dtype, sizes)]


FLOATS = [[1.5, 2.5], [], [3.5]]
INTS = [[1, 2], [3], []]
COLUMNS = {
    **{f"tensors-{dtype}": _tensors(dtype) for dtype in DTYPES},
    **{f"arrays-{dtype}": _arrays(dtype) for dtype in DTYPES},
    **{f"lists-{dtype}": _lists(dtype) for dtype in ("bool", "int64", "float64")},
    **{f"arrow-{dtype}": pa.array(_lists(dtype)) for dtype in ("bool", "int64")},
    **{
        f"arrow-{dtype}": pa.array(_lists(dtype), type=pa.list_(getattr(pa, dtype)()))
        for dtype in DTYPES[1:-2]
    },
    "arrow-large": pa.array(FLOATS, type=pa.large_list(pa.float32())),
    "arrow-slice": pa.array(INTS + INTS, type=pa.list_(pa.int32())).slice(1, 4),
    "arrow-chunks": pa.chunked_array([pa.array(FLOATS), pa.array(FLOATS[:1])]),
    "arrow-null-row": pa.array([[1, 2], None, [3]], type=pa.list_(pa.int16())),
    "arrow-null-value": pa.array([[1.0, None], [2.0, 3.0, 4.0]]),
    "arrow-nulls": pa.array([None, None], type=pa.list_(pa.int16())),
    "arrow-texts": pa.array([["a", "b"], ["c"]]),
    "objects": _objects(_arrays("float32")),
    "object-lists": _objects(FLOATS),
    "tuple": tuple(_arrays("int32")),
    "tuples": [(1, 2), (3,)],
    "same-length": _arrays("float32", (4, 4, 4)),
    "same-length-tensors": _tensors("int16", (2, 2)),
    "one-row": _arrays("float64", (3,)),
    "empty-rows": _tensors("float32", (0, 0, 0)),
    "empty-lists": [[], []],
    "strided": [torch.arange(9.0)[::4], torch.arange(4.0)[::2]],
    "reversed": [np.arange(5)[::-1], np.arange(2)],
    "swapped": [np.arange(3, dtype=">i4"), np.arange(2, dtype=">i4")],
    "mixed-types": [np.arange(3, dtype="i2"), np.arange(2, dtype="f4")],
    "mixed-kinds": [np.arange(3), [4, 5]],
    "mixed-numbers": [[1, 2.5], [True]],
    "ints-and-floats": [[1, 2], [2.5]],
    "large-integers": [[2**63], [1, 2]],
    "larger-integers": [[2**64], [1, 2]],
    "none-row": [np.arange(3), None, np.arange(2)],
    "none-value": [[1, None], [2]],
    "nan-value": [np.array([1.0, np.nan]), np.array([2.5])],
    "scalars": [torch.tensor(1.0), torch.ones(2)],
    "matrices": [np.ones((2, 2)), np.ones((1, 2))],
    "half": [np.ones(2, "f2"), np.ones(1, "f2")],
    "bfloat16": [torch.ones(2, dtype=torch.bfloat16), torch.ones(1).bfloat16()],
    "texts": [["a"], ["b", "c"]],
}
FORMATS = (
    "PL PB PI PJ PK PE PD PC PM PX PA QE QJ 1PE(9) 3E 2J 4E E J 6A".split()  # noqa: SIM905
)


def _base(path, column=None, **options):
    """A table with a column ``a`` like *column*, or without it."""
    count = len(column)
    data = {"id": np.arange(count, dtype="i4"), "v": _arrays("int16", range(count))}
    if options:
        data["a"] = _arrays("int16", range(1, count + 1))
        options = {"schema": {"a": options}}
    table.write(path, data, overwrite=True, **options)


def _write(path, column, **meta):
    schema = {"a": meta} if meta else None
    if isinstance(column, (pa.Array, pa.ChunkedArray)):
        table.write(path, pa.table({"a": column}), schema=schema)
    else:
        table.write(path, {"id": np.arange(len(column)), "a": column}, schema=schema)


def _stream(path, column, **meta):
    if isinstance(column, (pa.Array, pa.ChunkedArray)):
        batch = pa.table({"a": column})
    else:
        batch = {"id": np.arange(len(column)), "a": column}
    with table.writer(path, schema={"a": meta} if meta else None) as out:
        out.write(batch)
        out.write(batch)


def _rows(column):
    ids = np.arange(len(column), dtype="i4")
    if isinstance(column, (pa.Array, pa.ChunkedArray)):
        return pa.table({"id": ids, "a": column})
    return {"id": ids, "a": column}


def _append(path, column, format="PE", **meta):
    _base(path, column, format=format, **meta)
    table.append_rows(path, _rows(column))


def _insert(path, column, format="PE", **meta):
    _base(path, column, format=format, **meta)
    table.insert_rows(path, _rows(column), row=1)


def _update(path, column, format="PE", **meta):
    _base(path, column, format=format, **meta)
    table.update_rows(path, _rows(column), slice(0, len(column)))


def _insert_column(path, column, format=None, **meta):
    _base(path, column)
    table.insert_column(path, "a", column, format=format, **meta)


def _replace_column(path, column, format=None, **meta):
    _base(path, column, format="PI")
    table.replace_column(path, "a", column, format=format, **meta)


WRITERS = [
    _write,
    _stream,
    _append,
    _insert,
    _update,
    _insert_column,
    _replace_column,
]


def _outcome(path, write, column, meta):
    """What was warned about, the error, and the bytes of the file."""
    error = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            write(path, column, **meta)
        except (ValueError, TypeError, RuntimeError, OverflowError) as exc:
            error = type(exc), str(exc).replace(path, "PATH")
    file = None
    if os.path.exists(path):
        with open(path, "rb") as stream:
            file = stream.read()
    # What an earlier test has left can be collected during either of the two writes.
    said = [one.message for one in caught if one.category is not ResourceWarning]
    return [str(one).replace(path, "PATH") for one in said], error, file


@pytest.fixture
def cell_by_cell(tmp_path, monkeypatch):
    """Compare a write with the one that takes the cells one by one."""

    def compare(write, column, **meta):
        joined = _outcome(str(tmp_path / "joined.fits"), write, column, meta)
        with monkeypatch.context() as patch:
            patch.setattr(_ragged, "_joined", lambda value: None)
            for module in (_ragged, table_coerce):
                patch.setattr(module, "joined_arrow", lambda column: None)
            cells = _outcome(str(tmp_path / "cells.fits"), write, column, meta)
        assert joined[:2] == cells[:2]
        assert joined[2] == cells[2]
        return joined

    from torchfits._table import _mutation_coerce as table_coerce

    return compare


@pytest.mark.parametrize("write", WRITERS)
@pytest.mark.parametrize("name", COLUMNS)
def test_the_same_file_as_cell_by_cell(cell_by_cell, write, name):
    cell_by_cell(write, COLUMNS[name])


@pytest.mark.parametrize("write", WRITERS)
@pytest.mark.parametrize("format", FORMATS)
@pytest.mark.parametrize(
    "name", ["tensors-float32", "arrays-int64", "lists-float64", "arrow-int32"]
)
def test_the_same_file_with_a_format(cell_by_cell, write, format, name):
    cell_by_cell(write, COLUMNS[name], format=format)


@pytest.mark.parametrize("write", [_write, _stream, _append, _update])
@pytest.mark.parametrize("name", ["tensors-uint16", "arrays-int16", "lists-int64"])
@pytest.mark.parametrize(
    "meta",
    [
        {"format": "PI", "bzero": 32768},
        {"format": "PI", "bscale": 0.5, "bzero": 1.0},
        {"format": "PI", "tnull": -1},
        {"unit": "ct"},
    ],
    ids=str,
)
def test_the_same_file_with_a_scale(cell_by_cell, write, name, meta):
    if "format" not in meta and write in (_append, _update):
        meta = {"format": "PJ", **meta}
    cell_by_cell(write, COLUMNS[name], **meta)


def test_tensors_that_require_grad(tmp_path):
    path = str(tmp_path / "t.fits")
    cells = [torch.ones(2, requires_grad=True), torch.zeros(1)]
    table.write(path, {"a": cells})
    assert table.read(path).to_pydict()["a"] == [[1.0, 1.0], [0.0]]


def test_batches_of_different_types(cell_by_cell):
    """The first batch sets the type of the column."""

    def write(path, columns):
        with table.writer(path, overwrite=True) as out:
            for column in columns:
                out.write({"a": column})

    floats, ints = _arrays("float32"), _arrays("int64")
    assert cell_by_cell(write, [floats, floats])[1] is None
    cell_by_cell(write, [floats, ints])
    cell_by_cell(write, [ints, floats])
    cell_by_cell(write, [ints, _lists("int64"), _tensors("int64")])
    cell_by_cell(write, [_arrays("float32", (2, 2)), floats])
    cell_by_cell(write, [floats, np.ones(2, "f4"), np.ones((2, 2), "f4")])
    cell_by_cell(write, [np.ones((2, 2), "f4"), floats])
    cell_by_cell(write, [["a", "b"], floats])
