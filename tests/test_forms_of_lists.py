"""Lists of numbers for the cells of a table in every form that Python programs have for
them, through every function that writes them. The same rows give the same column."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import torch

import torchfits
from torchfits import table

pd = pytest.importorskip("pandas")
pl = pytest.importorskip("polars")

# No float64 holds it.
LARGE = 2**60 + 1


def _forms(rows: list[Any], *, has_types: bool = True) -> Iterator[tuple[str, Any]]:
    """The same rows of two numbers, each of which can be None, as can a whole row."""
    numbers = [number for row in rows if row for number in row]
    is_float = any(isinstance(number, float) for number in numbers)
    typ = pa.float64() if is_float else pa.int64()
    kind = pl.Float64 if is_float else pl.Int64
    fixed = pa.array(rows, pa.list_(typ, 2))
    lists = pa.array(rows, pa.list_(typ))
    yield "lists", rows
    yield "tuples", [None if row is None else tuple(row) for row in rows]
    yield "arrow lists", lists
    yield "arrow large lists", lists.cast(pa.large_list(typ))
    yield "arrow lists in parts", pa.chunked_array([lists[:1], lists[1:]])
    yield "arrow table of lists", pa.table({"V": lists})
    yield "pandas objects", pd.Series(rows)
    yield "pandas lists", pd.Series(lists, dtype=pd.ArrowDtype(lists.type))
    yield (
        "pandas table",
        pd.DataFrame({"V": pd.Series(lists, dtype=pd.ArrowDtype(lists.type))}),
    )
    yield "polars lists", pl.Series(rows, dtype=pl.List(kind))
    yield "polars table", pl.DataFrame({"V": pl.Series(rows, dtype=pl.List(kind))})
    if has_types:
        yield "arrow", fixed
        yield "arrow table", pa.table({"V": fixed})
        yield "pandas", pd.Series(fixed, dtype=pd.ArrowDtype(fixed.type))
        yield (
            "pandas table of arrays",
            pd.DataFrame({"V": pd.Series(fixed, dtype=pd.ArrowDtype(fixed.type))}),
        )
        yield "polars", pl.Series(rows, dtype=pl.Array(kind, 2))
        yield (
            "polars table of arrays",
            pl.DataFrame({"V": pl.Series(rows, dtype=pl.Array(kind, 2))}),
        )


def _masked(rows: list[Any]) -> Iterator[tuple[str, Any]]:
    """The same with masks, below which stands a number that nobody wants."""
    flat = [row or [None, None] for row in rows]
    mask = [[number is None for number in row] for row in flat]
    data = np.array([[-7777 if n is None else n for n in row] for row in flat])
    yield "masked array", np.ma.MaskedArray(data, mask=mask)
    cells = [np.ma.MaskedArray(d, mask=m) for d, m in zip(data, mask)]
    yield "masked rows", cells
    yield "masked rows in an array", _objects(cells)
    yield (
        "masked rows and lists",
        [
            list(row) if row and None not in row else cell
            for row, cell in zip(rows, cells)
        ],
    )
    if all(row is None or None not in row for row in rows):
        yield "arrays", [None if row is None else np.array(row) for row in rows]
        yield "tensors", [None if row is None else torch.tensor(row) for row in rows]
    yield (
        "constants",
        [
            [np.ma.masked if number is None else number for number in row]
            for row in flat
        ],
    )


def _objects(cells: list[Any]) -> Any:
    array = np.empty(len(cells), dtype=object)
    for at, cell in enumerate(cells):
        array[at] = cell
    return array


def _columns(value: Any) -> Any:
    is_table = isinstance(value, (pa.Table, pd.DataFrame, pl.DataFrame))
    return value if is_table else {"V": value}


def _write(path, value, first, schema):
    table.write(path, _columns(value), schema=schema)
    return 0


def _stream(path, value, first, schema):
    with table.writer(path, schema=schema) as out:
        out.write(_columns(value))
    return 0


def _stream_later(path, value, first, schema):
    with table.writer(path, schema=schema) as out:
        out.write({"V": first})
        out.write(_columns(value))
    return len(first)


def _append(path, value, first, schema):
    table.write(path, {"V": first}, schema=schema)
    table.append_rows(path, _columns(value))
    return len(first)


def _insert(path, value, first, schema):
    table.write(path, {"V": first}, schema=schema)
    table.insert_rows(path, _columns(value), row=0)
    return 0


def _update(path, value, first, schema):
    count = len(value)
    table.write(path, {"V": first * count}, schema=schema)
    table.update_rows(path, _columns(value), slice(0, count))
    return 0


def _insert_column(path, value, first, schema):
    if _columns(value) is value:
        pytest.skip("a column and not a table")
    table.write(path, {"A": [0] * len(value)})
    table.insert_column(path, "V", value, **schema["V"])
    return 0


def _replace_column(path, value, first, schema):
    if _columns(value) is value:
        pytest.skip("a column and not a table")
    table.write(path, {"V": first * len(value)}, schema=schema)
    table.replace_column(path, "V", value)
    return 0


WAYS: list[Callable[..., int]] = [
    _write,
    _stream,
    _stream_later,
    _append,
    _insert,
    _update,
    _insert_column,
    _replace_column,
]


def _read(path: str) -> list[Any]:
    return [
        None if cell is None else [None if _is_nan(n) else n for n in cell]
        for cell in table.read(path, 1)["V"].to_pylist()
    ]


def _is_nan(number: Any) -> bool:
    return isinstance(number, float) and math.isnan(number)


def _names(forms: Iterator[tuple[str, Any]]) -> list[str]:
    return [name for name, _ in forms]


SOME = [None, [5, None], [LARGE, 6], [7, 8]]
FORMS = [*_names(_forms(SOME)), *_names(_masked(SOME)), "arrays", "tensors"]


def _form(name: str, rows: list[Any]) -> Any:
    value = {**dict(_forms(rows)), **dict(_masked(rows))}.get(name)
    if value is None:
        pytest.skip("this form has no missing numbers")
    return value


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("way", WAYS)
def test_integers_of_which_some_are_missing(tmp_path, way, form):
    path = str(tmp_path / "a.fits")
    schema = {"V": {"format": "2K", "tnull": -1}}
    begin = way(path, _form(form, SOME), [[1, 2]], schema)
    rows = _read(path)[begin : begin + len(SOME)]
    assert rows == [[None, None], *SOME[1:]]
    stored = torchfits.read(path, 1)["V"][begin : begin + len(SOME)]
    assert stored.tolist() == [[-1, -1], [5, -1], *SOME[2:]]


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("format", ["2D", "2E"])
@pytest.mark.parametrize("number", [5, 5.5])
def test_numbers_for_a_column_of_floats(tmp_path, way, form, format, number):
    """Integers, too, and then there is no ``TNULL``."""
    path = str(tmp_path / "a.fits")
    rows = [None, [number, None], [6, 7]]
    schema = {"V": {"format": format}}
    begin = way(path, _form(form, rows), [[1.5, 2.5]], schema)
    assert _read(path)[begin : begin + 3] == [[None, None], *rows[1:]]
    assert "TNULL1" not in torchfits.read_header(path, 1)
    assert "TNULL2" not in torchfits.read_header(path, 1)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("way", WAYS)
def test_missing_rows_of_a_column_of_variable_length(tmp_path, way, form):
    """They are empty cells, and the integers beside them keep their digits."""
    path = str(tmp_path / "a.fits")
    rows = [None, [LARGE, 1], [2, 3]]
    value = _form(form, rows)
    schema = {"V": {"format": "PK"}}
    if form in ("masked array", "constants") or form.startswith("masked rows"):
        # A row whose numbers are missing is another thing than a missing row.
        with pytest.raises(ValueError, match="null"):
            way(path, value, [np.array([1, 2])], schema)
        return
    begin = way(path, value, [np.array([1, 2])], schema)
    assert _read(path)[begin : begin + 3] == [[], *rows[1:]]


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("way", WAYS)
def test_missing_numbers_have_no_place_in_integers_of_variable_length(
    tmp_path, way, form
):
    """The error says so. It was about a value that is not finite, and nobody had one."""
    path = str(tmp_path / "a.fits")
    schema = {"V": {"format": "PK"}}
    rows = [[5, None], [6, 7]]
    value = _form(form, rows)
    if form.startswith(("arrow", "pandas", "polars")) and way in (_write, _stream):
        # Arrow knows that these are integers, and then the column gets a TNULL.
        try:
            way(path, value, [], schema)
        except ValueError as error:
            assert "null" in str(error)
        else:
            assert _read(path) == rows
        return
    with pytest.raises(ValueError, match="null"):
        way(path, value, [np.array([1, 2])], schema)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("gap", [None, 3])
def test_a_later_batch_loses_no_digits(tmp_path, form, dtype, gap):
    """The first batch says that these are floats, and not the caller. Large integers in
    lists became the next number that a float can be."""
    path = str(tmp_path / "a.fits")
    whole = 2 ** (np.finfo(dtype).nmant + 1)
    fits = _form(form, [[whole, gap], [6, 7]])
    first = np.array([[1.5, 2.5]], dtype=dtype)
    is_typed = dtype == "f4" and form in (
        "arrow",
        "arrow table",
        "pandas",
        "pandas table of arrays",
        "polars",
        "polars table of arrays",
        "masked array",
        "arrays",
        "tensors",
    )
    with table.writer(path) as out:
        out.write({"V": first})
        with pytest.raises(TypeError, match="without loss"):
            out.write(_columns(_form(form, [[whole + 1, gap], [6, 7]])))
    if not is_typed:  # int64 is too much for float32 whatever its numbers are
        with table.writer(path, overwrite=True) as out:
            out.write({"V": first})
            out.write(_columns(fits))
        assert _read(path)[1:] == [[whole, gap], [6, 7]]


@pytest.mark.parametrize("first", ["pandas", "polars", "arrow", "lists"])
@pytest.mark.parametrize("later", ["pandas", "polars", "arrow", "lists"])
@pytest.mark.parametrize("format", ["2K", "PK"])
def test_batches_in_different_forms(tmp_path, first, later, format):
    """After lists of Arrow, a stream took no lists of Python any more."""
    path = str(tmp_path / "a.fits")
    forms: dict[str, Callable[[Any], Any]] = {
        "pandas": pd.Series,
        "polars": pl.Series,
        "arrow": pa.array,
        "lists": list,
    }
    with table.writer(path, schema={"V": {"format": format}}) as out:
        out.write({"V": forms[first]([[5, 6]])})
        out.write({"V": forms[later]([[1, 2], [3, 4]])})
        out.write({"V": forms[first]([[7, 8]])})
    assert _read(path) == [[5, 6], [1, 2], [3, 4], [7, 8]]


@pytest.mark.parametrize("way", WAYS)
def test_masked_complex_numbers(tmp_path, way):
    path = str(tmp_path / "a.fits")
    cells = [
        np.ma.MaskedArray([1j, -7777j], mask=[False, True]),
        np.ma.MaskedArray([3, 4j]),
    ]
    begin = way(path, cells, [[1j, 2j]], {"V": {"format": "2M"}})
    found = torchfits.read(path, 1)["V"][begin : begin + 2]
    assert found[0, 0] == 1j and found[1].tolist() == [3, 4j]
    assert math.isnan(found[0, 1].real) and math.isnan(found[0, 1].imag)
