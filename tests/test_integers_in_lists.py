"""Integers in list columns are written exactly, or refused.

A list of integers with a null is float64 for Arrow, pandas and polars, and
2**60 + 1 became 2**60 without a word. A list of uint64 values from an Arrow
table became float64 in ``append_rows`` even without a null.
"""

import numpy as np
import pytest

import torchfits
from torchfits import table

pa = pytest.importorskip("pyarrow")

BIG = 2**60 + 1  # float64 has no such number


def _forms(rows, inner=None):
    """The same lists of integers from several libraries."""
    arrow = pa.array(rows, pa.list_(inner or pa.int64()))
    yield "lists", {"v": rows}
    yield "arrow", pa.table({"v": arrow})
    yield "arrow array", {"v": arrow}
    try:
        import pandas as pd

        yield "pandas objects", pd.DataFrame({"v": pd.Series(rows, dtype=object)})
        typed = pd.Series(arrow, dtype=pd.ArrowDtype(arrow.type))
        yield "pandas", pd.DataFrame({"v": typed})
    except ImportError:
        pass
    try:
        import polars as pl

        yield "polars", pl.from_arrow(pa.table({"v": arrow}))
        if {len(row) for row in rows if row is not None} == {2}:
            kind = pl.Array(pl.UInt64 if inner == pa.uint64() else pl.Int64, 2)
            yield "polars arrays", pl.DataFrame({"v": pl.Series(rows, dtype=kind)})
    except ImportError:
        pass


def _stream(path, rows):
    with table.writer(path, overwrite=True) as out:
        out.write(rows)


def _insert(path, rows):
    table.write(path, {"i": [1, 2]}, overwrite=True)
    value = rows["v"]
    table.insert_column(path, "v", value)


WAYS = {
    "table.write": lambda path, rows: table.write(path, rows, overwrite=True),
    "write": lambda path, rows: torchfits.write(path, rows, overwrite=True),
    "writer": _stream,
    "insert_column": _insert,
}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize(
    "rows", [[[BIG, None], [1, 2]], [[-BIG, 1], [2, None]], [[BIG], [2, None]]]
)
def test_integers_that_a_null_would_round_are_refused(tmp_path, way, rows):
    path = str(tmp_path / "t.fits")
    for form, value in _forms(rows):
        if form == "polars arrays":  # cells of one length can have nulls
            WAYS[way](path, value)
            assert table.read(path)["v"].to_pylist() == rows
            continue
        with pytest.raises(ValueError, match="float64 does not hold"):
            WAYS[way](path, value)
            pytest.fail(f"{form}: {table.read(path).to_pydict()}")


@pytest.mark.parametrize("way", WAYS)
def test_small_integers_beside_a_null_are_written(tmp_path, way):
    path = str(tmp_path / "t.fits")
    for form, value in _forms([[7, None], [3]]):
        WAYS[way](path, value)
        cells = table.read(path)["v"].to_pylist()
        assert [[None if x != x else x for x in c] for c in cells] == [[7, None], [3]]


def test_a_fixed_length_with_a_null_is_exact_as_a_masked_array(tmp_path):
    """What the error of a list proposes."""
    path = str(tmp_path / "t.fits")
    rows = np.ma.MaskedArray([[BIG, 0], [1, 2]], mask=[[0, 1], [0, 0]])
    for write in WAYS.values():
        write(path, {"v": rows})
        assert table.read(path)["v"].to_pylist() == [[BIG, None], [1, 2]]


@pytest.mark.parametrize("change", ["append", "insert", "update"])
def test_lists_of_uint64_go_into_a_column_as_they_are(tmp_path, change):
    path = str(tmp_path / "t.fits")
    rows = [[2**63 + 1, 0], [2**64 - 1, 9]]
    for form, value in _forms(rows, pa.uint64()):
        table.write(path, {"v": np.array([[1, 2], [3, 4]], "u8")}, overwrite=True)
        if change == "append":
            table.append_rows(path, value)
            got = table.read(path)["v"].to_pylist()[2:]
        elif change == "insert":
            table.insert_rows(path, value, row=0)
            got = table.read(path)["v"].to_pylist()[:2]
        else:
            table.update_rows(path, value, slice(0, 2))
            got = table.read(path)["v"].to_pylist()
        assert got == rows, form


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_cells_of_several_axes_with_a_null(tmp_path, dtype):
    path = str(tmp_path / "t.fits")
    cells = np.arange(4, dtype=dtype).reshape(1, 2, 2)
    table.write(path, {"v": cells}, schema={"v": {"tnull": 77}})
    typ = pa.list_(pa.list_(pa.from_numpy_dtype(dtype), 2), 2)
    rows = [[[BIG, None], [3, BIG + 1]], None]
    # The rows before a slice are not its rows.
    given = pa.table({"v": pa.array([rows[0], *rows], typ)}).slice(1)
    table.append_rows(path, given)
    got = table.read(path, shape_cells=True)["v"].to_pylist()
    assert got == [[[0, 1], [2, 3]], rows[0], [[None, None], [None, None]]]


@pytest.mark.parametrize("change", ["append", "insert", "update"])
def test_large_unsigned_integers_beside_small_ones(tmp_path, change):
    """NumPy makes floating-point numbers of ``[2**63 + 1, 3]``."""
    path = str(tmp_path / "t.fits")
    old, rows = [[1], [2, 3]], [[2**63 + 1, 3], [3]]
    table.write(path, {"v": [np.array(cell, "u8") for cell in old]})
    if change == "append":
        table.append_rows(path, {"v": rows})
        wanted = old + rows
    elif change == "insert":
        table.insert_rows(path, {"v": rows}, row=1)
        wanted = [old[0], *rows, old[1]]
    else:
        table.update_rows(path, {"v": rows}, slice(0, 2))
        wanted = rows
    assert table.read(path)["v"].to_pylist() == wanted
    with pytest.raises(ValueError, match="integers run from -1 to"):
        table.append_rows(path, {"v": [[2**64 - 1, -1]]})
    assert table.read(path)["v"].to_pylist() == wanted


@pytest.mark.parametrize("empty", [[None], [None, None], [None, []], [[], None]])
@pytest.mark.parametrize("form", ["arrow", "polars"])
@pytest.mark.parametrize(
    "typ, rows",
    [
        (pa.uint32(), [[2**32 - 1], [0, 1]]),
        (pa.uint64(), [[2**64 - 1, 3], [0]]),
        (pa.int64(), [[2**60 + 1], [-(2**60) - 1, 3]]),
        (pa.int8(), [[-1], [127, -128]]),
    ],
)
def test_a_column_without_a_value_keeps_its_type(tmp_path, empty, form, typ, rows):
    """It became ``1PE`` or a column of texts, and rows added to it were rounded."""
    path = str(tmp_path / "t.fits")

    def made(cells):
        data = pa.table({"v": pa.array(cells, pa.list_(typ))})
        if form == "arrow":
            return data
        return pytest.importorskip("polars").from_arrow(data)

    nothing = [[] for _ in empty]
    table.write(path, made(empty))
    assert table.read(path)["v"].type == pa.list_(typ)
    table.append_rows(path, made(rows))
    assert table.read(path)["v"].to_pylist() == nothing + rows
    with table.writer(path, overwrite=True) as out:
        out.write(made(empty))
        out.write(made(rows))
    assert table.read(path)["v"].to_pylist() == nothing + rows
