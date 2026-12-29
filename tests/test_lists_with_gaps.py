"""Lists in the cells of a table, in which numbers are missing.

``None`` in a list, a null in a list of Arrow or polars, and a cell that is missing as a
whole go into columns of a fixed length as nulls, whoever writes them, and large integers
beside them stay what they are.
"""

import os

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table

pa = pytest.importorskip("pyarrow")

BIG = 2**60 + 1  # float64 has no such number


def cells(path, name="v"):
    return table.read(path, shape_cells=True)[name].to_pylist()


def written(path, how, value, schema):
    """The column *value* in a new file, written in this way."""
    if how == "write":
        table.write(path, {"v": value}, schema={"v": schema}, overwrite=True)
    elif how == "writer":
        with table.writer(path, schema={"v": schema}, overwrite=True) as out:
            out.write({"v": value})
    else:
        table.write(path, {"i": np.arange(len(value))}, overwrite=True)
        if how == "replace":
            schema = schema or {"format": "4K", "dim": "(2,2)", "tnull": 9}
            table.insert_column(path, "v", np.zeros(len(value)))
        change = table.insert_column if how == "insert" else table.replace_column
        change(path, "v", value, **schema)
    return cells(path)


HOWS = ["write", "writer", "insert", "replace"]


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize(
    "code, value",
    [
        ("K", [[BIG, None], [3, -BIG]]),
        ("K", [None, [3, BIG]]),
        ("J", [[1, None], [3, 4]]),
        ("I", [[1, None], [None, 4]]),
        ("B", [[1, None], [3, 4]]),
        ("D", [[0.1, None], [2, 3.5]]),
        ("E", [[None, None], [2, 3.5]]),
        ("E", [[1, None], [2, 3]]),
    ],
)
def test_numbers_that_are_missing(tmp_path, how, code, value):
    path = str(tmp_path / "t.fits")
    schema = {"format": f"2{code}"}
    if how in ("insert", "replace") and code in "BIJK":
        schema["tnull"] = 99
    wanted = [[None, None] if cell is None else cell for cell in value]
    got = written(path, how, value, schema)
    got = [[None if one != one else one for one in cell] for cell in got]
    assert got == wanted
    assert torchfits.read_header(path, 1)["TFORM1" if "wri" in how else "TFORM2"] == (
        f"2{code}"
    )


@pytest.mark.parametrize("how", HOWS)
def test_booleans_that_are_missing(tmp_path, how):
    path = str(tmp_path / "t.fits")
    value = [[True, None, False], [False, True, True]]
    assert written(path, how, value, {"format": "3L"}) == [
        [True, False, False],
        [False, True, True],
    ]


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("schema", [{}, {"format": "4K", "dim": "(2,2)"}])
def test_nested_lists(tmp_path, how, schema):
    path = str(tmp_path / "t.fits")
    value = [[[1, None], [2, BIG]], [[4, 5], [6, 7]]]
    if schema and how in ("insert", "replace"):
        schema = {**schema, "tnull": 99}
    assert written(path, how, value, schema) == value


@pytest.mark.parametrize("masked", [True, False])
@pytest.mark.parametrize("code, dtype", [("J", "int32"), ("I", "int16"), ("B", "u1")])
def test_a_null_that_the_format_can_hold(tmp_path, masked, code, dtype):
    # The value for nulls was one of the 64 bits that the numbers have in memory.
    path = str(tmp_path / "t.fits")
    values = np.ma.MaskedArray([[1, 2], [3, 4]], mask=[[0, 1], [0, 0]])
    if not masked:
        values = pa.array(values.tolist(), pa.list_(pa.int64(), 2))
    for how in ("write", "writer"):
        assert written(path, how, values, {"format": f"2{code}"}) == [[1, None], [3, 4]]
        null = torchfits.read_header(path, 1)["TNULL1"]
        assert np.iinfo(dtype).min <= null <= np.iinfo(dtype).max


def forms_of(rows):
    """The same lists of integers from several libraries."""
    arrow = pa.array(rows, pa.list_(pa.int64()))
    yield "lists", {"v": rows}
    yield "arrow", pa.table({"v": arrow})
    yield "large lists", pa.table({"v": arrow.cast(pa.large_list(pa.int64()))})
    yield "a slice", pa.table({"v": pa.concat_arrays([arrow, arrow])}).slice(len(rows))
    try:
        import pandas

        yield "pandas", pandas.DataFrame({"v": pandas.Series(rows, dtype=object)})
    except ImportError:
        pass
    try:
        import polars

        yield "polars", polars.from_arrow(pa.table({"v": arrow}))
    except ImportError:
        pass


def test_integers_beside_a_null_are_not_rounded(tmp_path):
    """Lists of Arrow and polars went through float64: 2**60 + 1 became 2**60."""
    path = str(tmp_path / "t.fits")
    schema = {"v": {"format": "2K", "tnull": -1}}
    for form, rows in forms_of([[BIG, None], [3, 4]]):
        table.write(path, rows, schema=schema, overwrite=True)
        assert cells(path) == [[BIG, None], [3, 4]], form
        table.append_rows(path, rows)
        table.insert_rows(path, rows, row=1)
        table.update_rows(path, rows, slice(0, 2))
        both = [[BIG, None], [3, 4]]
        assert cells(path) == [*both, [3, 4], [3, 4], *both], form
        with table.writer(path, schema=schema, overwrite=True) as out:
            out.write(rows)
            out.write(rows)
        assert cells(path) == both * 2, form


def test_lists_of_any_length_refuse_what_they_would_round(tmp_path):
    # A column of variable length has no null for integers: float64 has NaN for them.
    path = str(tmp_path / "t.fits")
    for form, rows in forms_of([[7, None], [3]]):
        table.write(path, rows, overwrite=True)
        found = [[None if x != x else x for x in cell] for cell in cells(path)]
        assert found == [[7, None], [3]], form
    for form, rows in forms_of([[BIG, None], [3]]):
        with pytest.raises(ValueError, match="float64 does not hold"):
            table.write(path, rows, overwrite=True)
        with pytest.raises(ValueError, match="float64 does not hold"):
            with table.writer(path, overwrite=True) as out:
                out.write(rows)
        table.write(path, {"v": [[1.5], [2.5, 3.5]]}, overwrite=True)
        with pytest.raises(ValueError, match="float64 does not hold"):
            table.append_rows(path, rows)
        assert cells(path) == [[1.5], [2.5, 3.5]], form


def test_a_missing_list_is_an_empty_cell_of_variable_length(tmp_path):
    path = str(tmp_path / "t.fits")
    for form, rows in forms_of([None, [3, 4]]):
        table.write(path, {"v": [[1], [2, 3]]}, overwrite=True)
        table.append_rows(path, rows)
        assert cells(path) == [[1], [2, 3], [], [3, 4]], form


def test_later_batches_of_lists_take_the_type_of_the_column(tmp_path):
    path = str(tmp_path / "t.fits")

    def batches(first, then):
        with table.writer(path, overwrite=True) as out:
            out.write({"v": first})
            out.write({"v": then})
        return table.read(path)["v"]

    small = np.array([1, 2], "i2")
    got = batches(small, [3, 32767])
    assert (got.type, got.to_pylist()) == (pa.int16(), [1, 2, 3, 32767])
    got = batches(np.array([[1, 2]], "u2"), [[3, 65535]])
    assert got.to_pylist() == [[1, 2], [3, 65535]]
    single = small.astype("f4")
    got = batches(single, [0.1, 2**24])
    assert got.to_pylist() == [1, 2, np.float32(0.1), 2**24]
    for first, then in [
        (small, [3, 32768]),
        (small, [3, 1.5]),
        (small.astype("u2"), [3, -1]),
        (single, [3, 2**24 + 1]),
        (single, [3, 1e300]),
        (small, np.array([3, 4])),  # which has a type
    ]:
        with pytest.raises(TypeError, match="without loss"):
            batches(first, then)


def test_lists_of_arrays_and_tensors(tmp_path):
    path = str(tmp_path / "t.fits")
    square = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    table.write(path, {"v": [square, square + 1]}, overwrite=True)
    assert cells(path) == [[[0, 1], [2, 3]], [[1, 2], [3, 4]]]
    assert torchfits.read_header(path, 1)["TFORM1"] == "4E"
    table.write(path, {"v": [np.ones((1, 2)), np.zeros((1, 2))]}, overwrite=True)
    assert cells(path) == [[[1, 1]], [[0, 0]]]
    # Of two types, together in no other than float64.
    value = [np.array([BIG, 1]), np.array([5, 6], "u8")]
    table.write(path, {"v": value}, schema={"v": {"format": "2K"}}, overwrite=True)
    assert cells(path) == [[BIG, 1], [5, 6]]


def test_lists_of_different_lengths_for_a_fixed_one(tmp_path):
    path = str(tmp_path / "t.fits")
    schema = {"v": {"format": "2J"}}
    for value in ([[1, 2], [3]], [[1, 2], [None]], [[1, 2, 3], [4, 5, 6]]):
        with pytest.raises(ValueError):
            table.write(path, {"v": value}, schema=schema, overwrite=True)


def test_texts_in_bytes_with_several_in_a_cell(tmp_path):
    path = str(tmp_path / "t.fits")
    texts = np.array([["ab", "c"], ["", "xyz"]], "S4")
    codes = torch.from_numpy(np.frombuffer(texts.tobytes(), "u1").reshape(2, 8).copy())
    wanted = [["ab", "c"], ["", "xyz"]]
    with table.writer(path, overwrite=True) as out:
        out.write({"v": texts.astype("U4")})
        out.write({"v": codes})
    assert cells(path) == wanted * 2
    table.write(path, {"i": np.arange(2)}, overwrite=True)
    table.insert_column(path, "v", codes, format="8A", dim="(4,2)")
    assert cells(path) == wanted
    table.replace_column(path, "v", codes.flip(0), dim="(4,2)")
    assert cells(path) == wanted[::-1]


@pytest.mark.parametrize(
    "value", [[None, [None, None]], [[None, None], None], [None, None]]
)
def test_texts_that_are_all_missing(tmp_path, value):
    path = str(tmp_path / "t.fits")
    schema = {"format": "8A", "dim": "(4,2)"}
    for how in HOWS:
        assert written(path, how, value, schema) == [["", ""], ["", ""]], how
    lists = pa.array(value, pa.list_(pa.string()))
    for how in HOWS:
        assert written(path, how, lists, schema) == [["", ""], ["", ""]], how


def test_no_rows(tmp_path):
    pandas = pytest.importorskip("pandas")
    path = str(tmp_path / "t.fits")
    columns = {"v": np.ones((2, 2)), "t": ["a", "b"], "k": np.arange(2)}
    table.write(path, columns, overwrite=True)
    before = open(path, "rb").read()
    empty = pandas.DataFrame(
        {name: pandas.Series([], dtype=object) for name in columns}
    )
    table.append_rows(path, empty)
    table.insert_rows(path, empty, row=1)
    table.append_rows(path, {name: [] for name in columns})
    assert open(path, "rb").read() == before


def test_arrow_lists_of_booleans_for_a_fixed_length(tmp_path):
    path = str(tmp_path / "t.fits")
    rows = pa.table({"k": [1, 2], "v": [[None, True], [False, True]], "t": ["a", None]})
    assert rows["v"].type == pa.list_(pa.bool_())
    for data in (rows, rows.to_batches()[0]):
        table.write(path, data, schema={"v": {"format": "2L"}}, overwrite=True)
        got = table.read(path)
        assert got.column_names == ["k", "v", "t"]
        assert got["v"].to_pylist() == [[False, True], [False, True]]
        assert got["t"].to_pylist() == ["a", ""]


def test_a_batch_with_axes_after_one_with_nulls_only(tmp_path):
    path = str(tmp_path / "t.fits")
    schema = {"v": {"format": "4J", "dim": "(2,2)", "tnull": -1}}
    with table.writer(path, schema=schema, overwrite=True) as out:
        out.write({"v": [None]})
        out.write({"v": np.arange(4, dtype="i4").reshape(1, 2, 2)})
        out.write({"v": [[[5, None], [6, 7]]]})
        out.write({"v": [None]})
    none = [[None, None], [None, None]]
    assert cells(path) == [none, [[0, 1], [2, 3]], [[5, None], [6, 7]], none]
    with pytest.raises(ValueError, match="does not match"):
        with table.writer(path, schema=schema, overwrite=True) as out:
            out.write({"v": [None]})
            out.write({"v": np.zeros((1, 4, 1), "i4")})


def test_a_new_column_of_nulls_keeps_its_type(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(path, {"i": np.arange(2)})
    for dtype in ("u1", "i2", "u2", "u4", "u8", "f4"):
        value = np.ma.MaskedArray(np.zeros(2, dtype), mask=[1, 1])
        tnull = {} if dtype == "f4" else {"tnull": 77}
        table.insert_column(path, dtype, value, **tnull)
        table.append_rows(path, {name: [1] for name in table.read(path).column_names})
        got = table.read(path)[dtype]
        assert got.type == pa.from_numpy_dtype(np.dtype(dtype))
        assert table.read(path)[dtype].to_pylist()[-1] == 1
        table.delete_rows(path, slice(2, None))


@pytest.mark.parametrize("dtype", ["u2", "u4", "u8", "i1", "i8", "f4"])
def test_nothing_but_nulls_for_a_column(tmp_path, dtype):
    path = str(tmp_path / "t.fits")
    schema = {} if dtype[0] == "f" else {"tnull": 77}
    for shape, value in [((2,), [None, None]), ((2, 2), [[None, None], None])]:
        table.write(path, {"v": np.ones(shape, dtype)}, schema={"v": schema})
        table.replace_column(path, "v", value)
        flat = np.ravel([cells(path)]).tolist()
        assert [one is None or one != one for one in flat] == [True] * len(flat)
        os.remove(path)
