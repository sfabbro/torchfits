"""A null changes neither the values beside it nor becomes a value itself."""

import numpy as np
import pyarrow as pa
import pytest

import torchfits
from torchfits import table

NAN = float("nan")


def _change(path, how, value):
    """*value* put into the two rows of the column by *how*; what is there then."""
    if how == "append":
        table.append_rows(path, {"v": value})
        return table.read(path)["v"].to_pylist()[-2:]
    if how == "insert":
        table.insert_rows(path, {"v": value}, row=0)
        return table.read(path)["v"].to_pylist()[:2]
    if how == "replace":
        table.replace_column(path, "v", value)
    else:
        table.update_rows(path, {"v": value}, slice(0, 2), mmap=how == "update mmap")
    return table.read(path)["v"].to_pylist()


HOWS = ["append", "insert", "update", "replace"]


@pytest.mark.parametrize("mmap", ["auto", True, False])
@pytest.mark.parametrize("value", [5, 2**63 + 5, 2**64 - 1])
def test_update_rows_of_a_uint64_column_with_a_null(tmp_path, mmap, value):
    """5 was stored as 2**63 + 5, and the null as a value."""
    path = str(tmp_path / "t.fits")
    schema = {"v": {"tnull": 77}}
    table.write(path, {"v": np.array([1, 2, 3], "u8")}, schema=schema)
    rows = np.ma.MaskedArray(np.array([value, 0], "u8"), mask=[False, True])
    table.update_rows(path, {"v": rows}, slice(1, 3), mmap=mmap)
    assert table.read(path)["v"].to_pylist() == [1, value, None]


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("dtype", ["i1", "u2", "u4", "u8", "i8"])
@pytest.mark.parametrize("given", ["f2", "f4", "f8"])
def test_floats_with_a_nan_in_an_integer_column(tmp_path, how, dtype, given):
    """9.0 beside a NaN was stored as 0 in a uint64 column, and in a uint32 one
    when it was a float32."""
    path = str(tmp_path / "t.fits")
    schema = {"v": {"tnull": 77}}
    table.write(path, {"v": np.array([1, 2], dtype)}, schema=schema)
    assert _change(path, how, np.array([9, NAN], given)) == [9, None]


@pytest.mark.parametrize("dtype", ["u1", "i1", "i2", "u2", "u4", "i8", "u8", "f4"])
def test_a_column_replaced_by_nulls_only(tmp_path, dtype):
    """OverflowError for the columns with an offset, also with tnull=."""
    path = str(tmp_path / "t.fits")
    table.write(path, {"v": np.array([1, 2], dtype)})
    tnull = {} if dtype == "f4" else {"tnull": 77}
    table.replace_column(path, "v", [None, None], **tnull)
    column = table.read(path)["v"]
    assert [x is None or x != x for x in column.to_pylist()] == [True, True]
    assert str(column.type) == {"f4": "float"}.get(dtype, np.dtype(dtype).name)


@pytest.mark.parametrize("code", "BIJKED")
def test_a_null_cell_among_lists_for_a_fixed_length(tmp_path, code):
    """It was written as zeros, and a null in another cell as 0 or -2**31."""
    path = str(tmp_path / "t.fits")
    tnull = {} if code in "ED" else {"tnull": 99}
    schema = {"v": {"format": f"3{code}", **tnull}}
    rows = [[1, 2, 3], None, [4, None, 6]]
    wanted = [[1, 2, 3], [None] * 3, [4, None, 6]]

    def cells():
        found = table.read(path)["v"].to_pylist()
        return [[None if x != x else x for x in cell] for cell in found]

    table.write(path, {"v": rows}, schema=schema)
    assert cells() == wanted
    with table.writer(path, schema=schema, overwrite=True) as out:
        out.write({"v": rows})
        out.write({"v": rows})
    assert cells() == wanted * 2


def test_masked_values_in_a_later_batch(tmp_path):
    """What lies under the mask was written for a variable-length column."""
    path = str(tmp_path / "t.fits")
    rows = np.ma.MaskedArray([[1, 2], [3, 4]], mask=[[0, 1], [0, 0]])
    with table.writer(path) as out:
        out.write({"v": [[0.5], [1.5, 2.5]]})
        out.write({"v": rows})
    cells = table.read(path)["v"].to_pylist()
    assert cells[2][0] == 1 and np.isnan(cells[2][1]) and cells[3] == [3, 4]
    with pytest.raises(ValueError, match="a missing number .* cannot be stored"):
        with table.writer(path, overwrite=True) as out:
            out.write({"v": [[1], [2, 3]]})
            out.write({"v": rows})


def test_polars_booleans_that_are_all_missing(tmp_path):
    """They became a column of texts."""
    pl = pytest.importorskip("polars")
    path = str(tmp_path / "t.fits")
    cells = pl.Series([[None, None], None], dtype=pl.Array(pl.Boolean, 2))
    for write in (table.write, torchfits.write):
        write(path, pl.DataFrame({"v": cells}), overwrite=True)
        assert torchfits.read_header(path, 1)["TFORM1"] == "2L"


@pytest.mark.parametrize("format", ["2L", "PL"])
@pytest.mark.parametrize(
    "kind", [pa.list_(pa.bool_()), pa.large_list(pa.bool_()), pa.list_(pa.bool_(), 2)]
)
def test_arrow_lists_of_booleans(tmp_path, kind, format):
    """Those with a fixed length wanted to be integers."""
    path = str(tmp_path / "t.fits")
    old = [np.array([True, True])] * 2
    schema = {"v": {"format": format}}
    table.write(path, {"v": old if format == "PL" else np.stack(old)}, schema=schema)
    rows = pa.array([[True, False]], kind)
    polars = pytest.importorskip("polars")
    whole = pa.table({"v": rows})
    forms = [{"v": rows}, whole, polars.from_arrow(whole)]
    for number, form in enumerate(forms, 3):
        table.append_rows(path, form)
        table.insert_rows(path, form, row=0)
        table.update_rows(path, form, slice(1, 2))
        cells = table.read(path)["v"].to_pylist()
        assert len(cells) == 2 * (number - 1) and [True, False] == cells[1] == cells[-1]


@pytest.mark.parametrize("how", ["append", "insert", "update", "replace"])
def test_booleans_in_cells_of_objects(tmp_path, how):
    """The write failed in the middle, and update_rows left the file changed."""
    path = str(tmp_path / "t.fits")
    table.write(path, {"v": np.array([[True, False], [True, True]])})
    want = [[False, True], [False, False]]
    given = np.empty(2, dtype=object)
    given[:] = want
    assert _change(path, how, given) == want
    given[:] = [np.array(cell) for cell in want]
    assert _change(path, how, given) == want


@pytest.mark.parametrize("batches", [False, True])
def test_missing_complex_numbers_in_lists(tmp_path, batches):
    """NaN in both parts, also in a cell without a complex number."""
    path = str(tmp_path / "t.fits")
    cells = [[1j, 2.0], [None, None], [None, 1 + 2j], [None, -2.5]]
    schema = {"v": {"format": "2M"}}
    if batches:
        with table.writer(path, schema=schema) as out:
            out.write({"v": cells[:1]})
            out.write({"v": cells[1:]})
    else:
        table.write(path, {"v": cells}, schema=schema)
    got = torchfits.read(path, hdu=1)["v"].numpy()
    missing = np.array([[one is None for one in cell] for cell in cells])
    assert (np.isnan(got.real) == missing).all()
    assert (np.isnan(got.imag) == missing).all()
    assert got[~missing].tolist() == [1j, 2.0, 1 + 2j, -2.5]


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("package", ["pandas", "polars"])
@pytest.mark.parametrize("dtype", ["f8", "i4", "u8", "?"])
def test_a_column_of_lists_that_are_all_missing(tmp_path, how, package, dtype):
    """RuntimeError, since a column without a list has no length."""
    pa = pytest.importorskip("pyarrow")
    package = pytest.importorskip(package)
    path = str(tmp_path / "t.fits")
    schema = {"v": {"tnull": 77}} if dtype[0] in "iu" else None
    table.write(path, {"v": np.ones((2, 3), dtype)}, schema=schema)
    given = pa.array([None, None], pa.list_(pa.from_numpy_dtype(np.dtype(dtype))))
    if package.__name__ == "polars":
        given = package.from_arrow(given)
    else:
        given = package.Series(given, dtype=package.ArrowDtype(given.type))
    if how == "replace" and schema:
        table.replace_column(path, "v", given, tnull=77)
        got = table.read(path)["v"].to_pylist()
    else:
        got = _change(path, how, given)
    table.append_rows(path, package.DataFrame({"v": given}))
    got += table.read(path)["v"].to_pylist()[-2:]
    # (A boolean is None in the file, and False for a read without nulls.)
    missing = [
        value is None or value != value or dtype == "?" for value in sum(got, [])
    ]
    assert missing == [True] * 12


@pytest.mark.parametrize("how", ["write", "writer", "new column", *HOWS])
@pytest.mark.parametrize("ascii_table", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_a_fraction_beside_a_null_is_warned_about(tmp_path, how, ascii_table, masked):
    path = str(tmp_path / "t.fits")
    given = np.array([0.5, 1.5, 3.0, NAN], "f4")
    if masked:
        given = np.ma.MaskedArray([0.5, 1.5, 3.0, 2.5], mask=[0, 0, 0, 1])
    layout = {"format": "J", "tnull": 77}
    kind = {}
    if ascii_table:
        layout, kind = {"format": "I10", "tnull": "NULL"}, {"table_type": "ascii"}
    schema = {"v": layout}
    if how in HOWS:
        table.write(path, {"v": np.arange(4)}, schema=schema, overwrite=True, **kind)
    elif how == "new column":
        table.write(path, {"n": np.arange(4)}, overwrite=True, **kind)
    with pytest.warns(RuntimeWarning, match=" 2 non-integral") as seen:
        if how == "write":
            table.write(path, {"v": given}, schema=schema, **kind)
        elif how == "writer":
            with table.writer(path, schema=schema, **kind) as out:
                out.write({"v": given})
        elif how == "new column":
            table.insert_column(path, "v", given, **layout)
        elif how == "append":
            table.append_rows(path, {"v": given})
        elif how == "insert":
            table.insert_rows(path, {"v": given}, row=0)
        elif how == "replace":
            table.replace_column(path, "v", given)
        else:
            table.update_rows(path, {"v": given}, slice(0, 4))
    assert len(seen) == 1
    got = table.read(path)["v"].to_pylist()
    got = got[-4:] if how == "append" else got[:4]
    assert got == ([0, 2, 3, None] if ascii_table else [0, 1, 3, None])
