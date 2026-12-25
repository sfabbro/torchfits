"""Every table writer takes every table form ``table.write`` documents: a
dict of columns, among them pandas or polars Series and Arrow arrays, and a
pandas, polars or Arrow table.

1.4.0 refused a dict holding pandas or polars Series or Arrow arrays on
``table.write``, ``torchfits.write``, ``insert_hdu`` and ``replace_hdu``
("Dictionary table writes currently require CFITSIO-native column types",
"Unsupported table dtype in write_table_hdu"), refused a DataFrame or an
Arrow table on ``insert_hdu``, ``replace_hdu`` and ``TableHDU``
("Unsupported HDU data type", "tensor_dict must be a dictionary"), and
``TableHDU`` counted a Series as one row. Through an ``HDUList``, a polars
or Arrow boolean column with nulls was written as variable-length cells
(``[[True], [], [False]]``). ``table.writer`` took a dict of them, but
wrote an integer column with nulls as float64, rounding its values past
2**53, and an Arrow boolean column of nulls as strings.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pl = pytest.importorskip("polars")
pa = pytest.importorskip("pyarrow")

import torchfits  # noqa: E402
import torchfits.table as table  # noqa: E402

COLUMNS = {
    "i8": [-95, None, 7],
    "u16": [1, 2, 65535],
    "f64": [1.5, None, -2.25],
    "s": ["ab", None, "c"],
    "b": [True, None, False],
}
PANDAS = {
    "i8": "Int8",
    "u16": "UInt16",
    "f64": "Float64",
    "s": "string",
    "b": "boolean",
}
POLARS = {
    "i8": pl.Int8,
    "u16": pl.UInt16,
    "f64": pl.Float64,
    "s": pl.Utf8,
    "b": pl.Boolean,
}
ARROW = {
    "i8": pa.int8(),
    "u16": pa.uint16(),
    "f64": pa.float64(),
    "s": pa.string(),
    "b": pa.bool_(),
}
# What a read gives back: an integer null as None (TNULLn) or NaN (float64),
# a string null blank, a logical null False.
EXPECTED = {
    "i8": [-95, None, 7],
    "u16": [1, 2, 65535],
    "f64": [1.5, None, -2.25],
    "s": ["ab", "", "c"],
    "b": [True, False, False],
}

FORMS = {
    "dict-pandas": lambda: {
        k: pd.Series(v, dtype=PANDAS[k]) for k, v in COLUMNS.items()
    },
    "pandas": lambda: pd.DataFrame(
        {k: pd.Series(v, dtype=PANDAS[k]) for k, v in COLUMNS.items()}
    ),
    "dict-polars": lambda: {
        k: pl.Series(k, v, dtype=POLARS[k]) for k, v in COLUMNS.items()
    },
    "polars": lambda: pl.DataFrame(
        [pl.Series(k, v, dtype=POLARS[k]) for k, v in COLUMNS.items()]
    ),
    "dict-arrow": lambda: {k: pa.array(v, type=ARROW[k]) for k, v in COLUMNS.items()},
    "dict-chunked-arrow": lambda: {
        k: pa.chunked_array([v[:1], v[1:]], type=ARROW[k]) for k, v in COLUMNS.items()
    },
    "arrow": lambda: pa.table(
        {k: pa.array(v, type=ARROW[k]) for k, v in COLUMNS.items()}
    ),
}


def _table_write(path, data):
    table.write(path, data, overwrite=True)


def _torchfits_write(path, data):
    torchfits.write(path, data, overwrite=True)


def _stream(path, data):
    with table.writer(path, overwrite=True) as writer:
        writer.write(data)


def _insert_hdu(path, data):
    torchfits.write(path, np.zeros((2, 2), np.float32), overwrite=True)
    torchfits.insert_hdu(path, data)


def _replace_hdu(path, data):
    torchfits.write(path, np.zeros((2, 2), np.float32), overwrite=True)
    torchfits.insert_hdu(path, {"x": np.arange(3)})
    torchfits.replace_hdu(path, 1, data)


def _hdulist(path, data):
    torchfits.HDUList([torchfits.TableHDU(data)]).write(path, overwrite=True)


def _to_fits(path, data):
    torchfits.TableHDU(data).to_fits(path, overwrite=True)


WRITERS = [
    _table_write,
    _torchfits_write,
    _stream,
    _insert_hdu,
    _replace_hdu,
    _hdulist,
    _to_fits,
]


def _plain(values):
    return [None if isinstance(v, float) and math.isnan(v) else v for v in values]


@pytest.mark.parametrize("writer", WRITERS, ids=lambda w: w.__name__.lstrip("_"))
@pytest.mark.parametrize("form", list(FORMS))
def test_every_writer_takes_every_table_form(tmp_path, form, writer):
    path = str(tmp_path / "t.fits")
    writer(path, FORMS[form]())
    got = table.read(path, hdu=1)
    assert got.column_names == list(COLUMNS)
    for name, expected in EXPECTED.items():
        assert _plain(got[name].to_pylist()) == expected, name
    header = torchfits.read_header(path, hdu=1)
    assert header["TFORM5"].strip().endswith("L")  # a logical column, not cells


@pytest.mark.parametrize("form", ["dict-pandas", "dict-polars", "dict-arrow"])
def test_a_table_hdu_counts_the_rows_of_a_series(form):
    hdu = torchfits.TableHDU({**FORMS[form](), "n": np.arange(3)})
    assert hdu.num_rows == 3


BIG = 2**62 + 1


@pytest.mark.parametrize(
    "column",
    [
        lambda: pl.Series("x", [BIG, None], dtype=pl.Int64),
        lambda: pd.Series([BIG, None], dtype="Int64"),
        lambda: pa.array([BIG, None], type=pa.int64()),
        lambda: pa.chunked_array([[BIG], [None]], type=pa.int64()),
    ],
    ids=["polars", "pandas", "arrow", "chunked-arrow"],
)
def test_the_stream_writer_keeps_nullable_integers_exact(tmp_path, column):
    path = str(tmp_path / "t.fits")
    with table.writer(path, overwrite=True) as writer:
        writer.write({"x": column()})
        writer.write({"x": column()})
    header = torchfits.read_header(path, hdu=1)
    assert header["TFORM1"].strip() == "1K" and "TNULL1" in header
    assert table.read(path)["x"].to_pylist() == [BIG, None, BIG, None]


@pytest.mark.parametrize(
    "column",
    [
        lambda: pa.array([None, None], type=pa.bool_()),
        lambda: pl.Series("x", [None, None], dtype=pl.Boolean),
        lambda: pd.Series([None, None], dtype="boolean"),
    ],
    ids=["arrow", "polars", "pandas"],
)
@pytest.mark.parametrize("writer", [_table_write, _stream], ids=["write", "writer"])
def test_a_boolean_column_of_nulls_is_logical(tmp_path, column, writer):
    path = str(tmp_path / "t.fits")
    writer(path, {"x": column()})
    assert torchfits.read_header(path, hdu=1)["TFORM1"].strip() == "1L"
    assert table.read(path)["x"].to_pylist() == [False, False]


@pytest.mark.parametrize("writer", WRITERS, ids=lambda w: w.__name__.lstrip("_"))
def test_an_arrow_fixed_size_list_in_a_dict_is_a_vector_column(tmp_path, writer):
    # table.writer wrote it as variable-length cells ('1PK(2)').
    path = str(tmp_path / "t.fits")
    cells = pa.array([[1, 2], [3, 4]], type=pa.list_(pa.int64(), 2))
    writer(path, {"x": cells})
    assert torchfits.read_header(path, hdu=1)["TFORM1"].strip() == "2K"
    assert table.read(path, hdu=1)["x"].to_pylist() == [[1, 2], [3, 4]]


@pytest.mark.parametrize("writer", [_table_write, _stream], ids=["write", "writer"])
def test_a_pandas_column_of_mixed_objects_is_refused_alike(tmp_path, writer):
    with pytest.raises(ValueError, match="a table column holds"):
        writer(str(tmp_path / "t.fits"), {"x": pd.Series(["a", 1])})


@pytest.mark.parametrize("writer", WRITERS, ids=lambda w: w.__name__.lstrip("_"))
def test_a_dict_of_pandas_arrays_is_written_as_their_series(tmp_path, writer):
    # Every writer but table.writer refused pd.array(...) in a dict
    # ("Dictionary table writes currently require CFITSIO-native column
    # types", std::bad_cast), as 1.4.0 did.
    path = str(tmp_path / "t.fits")
    writer(
        path,
        {
            "i": pd.array([1, None, 3], dtype="Int64"),
            "f": pd.array([1.5, None, 2.5], dtype="Float64"),
            "b": pd.array([True, None, False], dtype="boolean"),
        },
    )
    got = table.read(path, hdu=1)
    # Integers with nulls that float64 holds are stored as float64 with NaN.
    for name, values in (("i", [1.0, 3.0]), ("f", [1.5, 2.5])):
        cells = got[name].to_pylist()
        assert [cells[0], cells[2]] == values and math.isnan(cells[1])
    # A logical null is the null byte, which reads as False.
    assert got["b"].to_pylist() == [True, False, False]
    assert torchfits.read_header(path, hdu=1)["TFORM3"].strip() == "1L"
