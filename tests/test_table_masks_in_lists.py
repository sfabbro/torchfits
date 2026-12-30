"""Columns that are lists of masked arrays, or that have ``numpy.ma.masked`` in lists.

NumPy forgets such masks when it makes an array of the list: the numbers below them
went into the file, or a NaN that made floating point numbers of the integers.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from torchfits import table

LARGE = 2**60 + 1  # which no float64 is
BELOW = -7777  # what nobody wants to see


def _append(path, first, value, schema):
    table.write(path, {"V": first}, schema=schema)
    table.append_rows(path, {"V": value})
    return len(first)


def _insert(path, first, value, schema):
    table.write(path, {"V": first}, schema=schema)
    table.insert_rows(path, {"V": value}, row=0)
    return 0


def _update(path, first, value, schema):
    table.write(path, {"V": first}, schema=schema)
    table.update_rows(path, {"V": value}, slice(0, len(value)))
    return 0


def _replace_column(path, first, value, schema):
    table.write(path, {"V": first}, schema=schema)
    table.replace_column(path, "V", value)
    return 0


def _insert_column(path, first, value, schema):
    table.write(path, {"A": [0] * len(value)})
    table.insert_column(path, "V", value, **schema["V"])
    return 0


def _write(path, first, value, schema):
    table.write(path, {"V": value}, schema=schema)
    return 0


def _stream(path, first, value, schema):
    with table.writer(path, schema=schema) as out:
        out.write({"V": first})
        out.write({"V": value})
    return len(first)


EDITS = [_append, _insert, _update, _replace_column, _insert_column]


def _rows(way, tmp_path, first, value, **meta):
    path = str(tmp_path / f"{len(meta)}.fits")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        begin = way(path, first, value, {"V": meta})
    return table.read(path, 1)["V"].to_pylist()[begin : begin + len(value)]


def _masked(rows, **options):
    mask = [number is None for number in rows]
    return np.ma.MaskedArray(
        [BELOW if number is None else number for number in rows], mask, **options
    )


def _in_objects(cells):
    array = np.empty(len(cells), dtype=object)
    array[:] = cells
    return array


FORMS = {
    "masked arrays": lambda rows: [_masked(row) for row in rows],
    "in an array": lambda rows: _in_objects([_masked(row) for row in rows]),
    "with lists": lambda rows: [
        _masked(row) if None in row else list(row) for row in rows
    ],
    "constants": lambda rows: [list(_masked(row)) for row in rows],
}


@pytest.mark.parametrize("way", EDITS)
@pytest.mark.parametrize("form", FORMS)
def test_cells_of_integers(tmp_path, way, form):
    rows = [[None, 5], [LARGE, 6]]
    value = FORMS[form](rows)
    first = [[1, 2], [3, 4]]
    assert _rows(way, tmp_path, first, value, format="2K", tnull=-1) == rows
    with pytest.raises(ValueError, match="has no TNULL"):
        _rows(way, tmp_path, first, value, format="2K")


@pytest.mark.parametrize("way", EDITS)
@pytest.mark.parametrize("form", FORMS)
def test_cells_of_floating_point_numbers(tmp_path, way, form):
    value = FORMS[form]([[None, 5.5], [1.5, 6.0]])
    found = _rows(way, tmp_path, [[1.0, 2.0], [3.0, 4.0]], value, format="2D")
    assert np.isnan(found[0][0])
    assert [found[0][1], *found[1]] == [5.5, 1.5, 6.0]


@pytest.mark.parametrize("way", EDITS)
def test_a_row_that_is_missing_beside_a_masked_number(tmp_path, way):
    value = [None, _masked([None, 5]), _masked([LARGE, 6], dtype=np.int64)]
    found = _rows(way, tmp_path, [[1, 2]] * 3, value, format="2K", tnull=-1)
    assert found[1:] == [[None, 5], [LARGE, 6]]
    assert found[0] in (None, [None, None])


@pytest.mark.parametrize("way", [_write, _stream, *EDITS])
def test_a_list_of_a_masked_array(tmp_path, way):
    """It has ``numpy.ma.masked`` for each number that is missing."""
    value = list(_masked([None, LARGE, 3]))
    found = _rows(way, tmp_path, [1, 2, 3], value, format="K", tnull=-1)
    assert found == [None, LARGE, 3]


def test_a_missing_row_that_the_column_of_a_stream_cannot_store(tmp_path):
    """It was -2**63, twice, which only a TNULL makes a missing number."""
    path = tmp_path / "a.fits"
    schema = {"V": {"format": "2K"}}
    with pytest.raises(ValueError, match="has null values but no TNULL"):
        with table.writer(path, schema=schema) as out:
            out.write({"V": [[1, 2]]})
            out.write({"V": [None, [3, 4]]})
    with table.writer(path, schema=schema, overwrite=True) as out:
        out.write({"V": [None, [3, 4]]})
        out.write({"V": [[1, 2]]})
        out.write({"V": [None, [5, 6]]})
    rows = [[None, None], [3, 4], [1, 2], [None, None], [5, 6]]
    assert table.read(path, 1)["V"].to_pylist() == rows
