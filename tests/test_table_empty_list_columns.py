"""A list column of no rows is written as the column its cells would be.

An Arrow, polars or pandas list column of no rows has no cell to type it:
every writer failed ("cannot infer a FITS format from an empty sequence"),
so a table read with no rows (or sliced to none) could not be written back.
Its element type lays it out as a column of cells of that type: ``1P<code>``,
with the offset convention of int8 / uint16 / uint32 / uint64 cells.
"""

import numpy as np
import pytest

import torchfits
from torchfits import table

pa = pytest.importorskip("pyarrow")

ELEMENTS = {
    "int8": ("1PB", -128),
    "int16": ("1PI", None),
    "int32": ("1PJ", None),
    "int64": ("1PK", None),
    "uint8": ("1PB", None),
    "uint16": ("1PI", 2**15),
    "uint32": ("1PJ", 2**31),
    "uint64": ("1PK", 2**63),
    "float": ("1PE", None),
    "double": ("1PD", None),
    "bool": ("1PL", None),
}


def _arrow_type(name):
    return pa.type_for_alias(name)


def _written(path, column=1):
    header = torchfits.read_header(str(path), 1)
    tform = str(header.get(f"TFORM{column}"))
    return tform.split("(")[0], header.get(f"TZERO{column}"), header.get("NAXIS2")


def _read_type(path, name="v"):
    return table.read(str(path)).schema.field(name).type


def _write(kind, path, data):
    if kind == "table.write":
        table.write(str(path), data, overwrite=True)
    elif kind == "table.writer":
        with table.writer(str(path), overwrite=True) as writer:
            writer.write(data)
    elif kind == "torchfits.write":
        torchfits.write(str(path), data, overwrite=True)
    else:
        hdul = torchfits.HDUList([torchfits.TensorHDU(), torchfits.TableHDU(data)])
        hdul.write(str(path), overwrite=True)


WRITERS = ["table.write", "table.writer", "torchfits.write", "HDUList"]


@pytest.mark.parametrize("element", list(ELEMENTS))
@pytest.mark.parametrize("kind", WRITERS)
def test_an_arrow_list_column_of_no_rows_is_its_elements_cells(tmp_path, kind, element):
    typ = _arrow_type(element)
    data = pa.table({"v": pa.array([], pa.list_(typ)), "k": pa.array([], pa.int16())})
    path = tmp_path / "t.fits"
    _write(kind, path, data)
    assert _written(path) == (*ELEMENTS[element], 0)
    assert _read_type(path) == pa.list_(typ)


@pytest.mark.parametrize("kind", WRITERS)
def test_a_table_read_with_no_rows_is_written_back(tmp_path, kind):
    src = tmp_path / "src.fits"
    table.write(str(src), {"v": [np.array([1, 2], np.uint16)], "k": np.int16([1])})
    empty = table.read(str(src)).slice(0, 0)
    out = tmp_path / "out.fits"
    _write(kind, out, empty)
    assert _written(out) == ("1PI", 2**15, 0)
    assert table.read(str(out)).schema == table.read(str(src)).schema


def test_a_table_read_with_no_rows_is_written_back_under_its_header(tmp_path):
    src = tmp_path / "src.fits"
    table.write(str(src), {"v": [np.array([1, 2], np.int32)], "k": np.int16([1])})
    out = tmp_path / "out.fits"
    table.write(
        str(out),
        table.read(str(src)).slice(0, 0),
        header=torchfits.read_header(str(src), 1),
        overwrite=True,
    )
    assert _written(out) == ("1PJ", None, 0)
    assert _read_type(out) == pa.list_(pa.int32())


@pytest.mark.parametrize(
    "column",
    [
        pytest.param(lambda: pa.array([], pa.large_list(pa.int32())), id="large_list"),
        pytest.param(
            lambda: pa.array([[1, 2]], pa.list_(pa.int32())).slice(0, 0), id="sliced"
        ),
        pytest.param(lambda: pa.chunked_array([], pa.list_(pa.int32())), id="chunked"),
    ],
)
def test_any_arrow_list_form_of_no_rows_is_its_elements_cells(tmp_path, column):
    path = tmp_path / "t.fits"
    table.write(str(path), {"v": column()}, overwrite=True)
    assert _written(path) == ("1PJ", None, 0)
    assert _read_type(path) == pa.list_(pa.int32())


@pytest.mark.parametrize("order", ["empty first", "empty later"])
def test_a_stream_batch_of_no_rows_takes_the_columns_cells(tmp_path, order):
    empty = pa.table({"v": pa.array([], pa.list_(pa.uint16()))})
    rows = pa.table({"v": pa.array([[1, 65535], [7]], pa.list_(pa.uint16()))})
    path = tmp_path / "t.fits"
    with table.writer(str(path), overwrite=True) as writer:
        for batch in (empty, rows) if order == "empty first" else (rows, empty):
            writer.write(batch)
    assert _written(path) == ("1PI", 2**15, 2)
    got = table.read(str(path)).column("v").to_pylist()
    assert got == [[1, 65535], [7]]


def test_a_polars_list_column_of_no_rows_is_its_elements_cells(tmp_path):
    pl = pytest.importorskip("polars")
    frame = pl.DataFrame({"v": pl.Series([], dtype=pl.List(pl.UInt16))})
    path = tmp_path / "t.fits"
    table.write(str(path), frame, overwrite=True)
    assert _written(path) == ("1PI", 2**15, 0)
    assert _read_type(path) == pa.list_(pa.uint16())


def test_a_pandas_arrow_list_column_of_no_rows_is_its_elements_cells(tmp_path):
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        {"v": pd.Series([], dtype=pd.ArrowDtype(pa.list_(pa.float32())))}
    )
    path = tmp_path / "t.fits"
    table.write(str(path), frame, overwrite=True)
    assert _written(path) == ("1PE", None, 0)
    assert _read_type(path) == pa.list_(pa.float32())


def _polars_uint32():
    pl = pytest.importorskip("polars")
    return pl.Series([], dtype=pl.List(pl.UInt32))


@pytest.mark.parametrize(
    "column, expected, arrow",
    [
        pytest.param(
            lambda: pa.array([], pa.list_(pa.uint16())),
            ("1PI", 2**15),
            pa.uint16(),
            id="arrow-uint16",
        ),
        pytest.param(
            lambda: pa.array([], pa.list_(pa.int8())),
            ("1PB", -128),
            pa.int8(),
            id="arrow-int8",
        ),
        pytest.param(
            lambda: pa.chunked_array([], pa.list_(pa.float64())),
            ("1PD", None),
            pa.float64(),
            id="arrow-chunked",
        ),
        pytest.param(_polars_uint32, ("1PJ", 2**31), pa.uint32(), id="polars-uint32"),
    ],
)
@pytest.mark.parametrize("op", ["insert_column", "replace_column"])
def test_a_column_write_of_no_rows_is_its_elements_cells(
    tmp_path, op, column, expected, arrow
):
    path = tmp_path / "t.fits"
    table.write(
        str(path),
        {"k": np.zeros(0, np.int16), "v": np.zeros(0, np.float64)},
        overwrite=True,
    )
    if op == "insert_column":
        table.insert_column(str(path), "w", column())
        name, number = "w", 3
    else:
        table.replace_column(str(path), "v", column())
        name, number = "v", 2
    assert _written(path, number) == (*expected, 0)
    assert _read_type(path, name) == pa.list_(arrow)


@pytest.mark.parametrize(
    ("element", "message"),
    [(pa.string(), "cannot infer a FITS format"), (pa.float16(), "type list<.*half")],
)
def test_a_list_column_of_no_rows_with_no_fits_element_still_asks_for_a_format(
    tmp_path, element, message
):
    data = pa.table({"v": pa.array([], pa.list_(element))})
    with pytest.raises(ValueError, match=message):
        table.write(str(tmp_path / "t.fits"), data, overwrite=True)
