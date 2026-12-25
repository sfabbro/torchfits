"""read_torch(where=) gives the rows that a row by row evaluation selects.

The rows, their order, the dtypes and shapes are those of a read without a
filter from which the same rows are taken.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

import torchfits
from torchfits._where import parse_where_expression, where_columns_from_ast
from torchfits.table import read_torch
from where_reference import where_mask

N = 41


def _typed_columns() -> dict[str, Any]:
    rng = np.random.default_rng(11)
    i = np.arange(N)
    tnulled = (i % 9 - 4).astype(np.int32)
    tnulled[[3, 20]] = -999
    f32 = rng.normal(scale=4, size=N).astype(np.float32)
    f32[[5, 30]] = np.nan
    f32[7] = 16777217.0  # not exactly representable: 2**24 + 1 rounds
    f64 = rng.normal(scale=1e3, size=N)
    f64[9] = 2.0**53
    return {
        "I8": (i % 256 - 128).astype(np.int8),
        "U8": (i * 6 % 256).astype(np.uint8),
        "I16": (i * 1600 - 32000).astype(np.int16),
        "U16": (i * 1600).astype(np.uint16),
        "I32": (i * 100_000_000 - 2_000_000_000).astype(np.int32),
        "U32": (i * 100_000_000).astype(np.uint32),
        "I64": (i.astype(np.int64) - 20) * 2**58,
        "U64": np.uint64(2**63) + (i.astype(np.uint64) - 20) * np.uint64(2**57),
        "F32": f32,
        "F64": f64,
        "TN": tnulled,
        "SC": (i % 11).astype(np.int16),
        "L": i % 3 == 0,
        "S": np.array([f"row{k}" for k in i]),
        "V": np.arange(N * 3, dtype=np.float32).reshape(N, 3),
        "VLA": [np.arange(k % 4, dtype=np.int16) for k in i],
    }


_SCHEMA = {"TN": {"tnull": -999}, "SC": {"bscale": 0.5, "bzero": 3.0}}


@pytest.fixture(scope="module")
def typed_table(tmp_path_factory) -> str:
    path = str(tmp_path_factory.mktemp("native_where") / "typed.fits")
    torchfits.table.write(path, _typed_columns(), schema=_SCHEMA, overwrite=True)
    return path


# Rows past two scan blocks (65536 rows each) and not a multiple of the
# 64-row match mask, so every predicate meets full mask words, a partial
# tail and a block edge.
LONG_N = 2 * 65536 + 77
FIXED_NUMERIC = ["I8", "U8", "I16", "U16", "I32", "U32", "I64", "U64", "F32", "F64"]
FIXED_NUMERIC += ["TN"]


@pytest.fixture(scope="module")
def long_typed_table(tmp_path_factory) -> str:
    path = str(tmp_path_factory.mktemp("native_where") / "long.fits")
    pick = np.random.default_rng(5).integers(0, N, size=LONG_N)
    columns = {
        name: values[pick]
        for name, values in _typed_columns().items()
        if name in FIXED_NUMERIC
    }
    torchfits.table.write(path, columns, schema={"TN": _SCHEMA["TN"]}, overwrite=True)
    return path


def _reference(where: str, **kwargs: Any) -> Any:
    names = where_columns_from_ast(parse_where_expression(where))
    window = {key: kwargs[key] for key in ("start_row", "num_rows") if key in kwargs}
    start = window.get("start_row", 1) - 1
    count = window.get("num_rows", -1)
    rows = slice(start, None) if count < 0 else (start, start + count)
    mask = where_mask(
        torchfits.table.read(kwargs["path"], columns=names, row_slice=rows), where
    )
    found = {}
    for name, value in read_torch(**kwargs).items():
        if isinstance(value, list):
            found[name] = [cell for cell, holds in zip(value, mask) if holds]
        else:
            found[name] = value[torch.tensor(mask, dtype=torch.bool)]
    return found


def _assert_same(got: Any, want: Any) -> None:
    assert list(got) == list(want)
    for name, value in want.items():
        other = got[name]
        if isinstance(value, list):
            assert [t.tolist() for t in other] == [t.tolist() for t in value], name
            continue
        assert other.dtype == value.dtype, name
        assert other.shape == value.shape, name
        same = torch.equal(other, value) or (
            value.dtype.is_floating_point
            and torch.equal(torch.isnan(other), torch.isnan(value))
            and torch.equal(other.nan_to_num(), value.nan_to_num())
        )
        assert same, name


WHERE = [
    "I8 > -100",
    "I8 == -128",
    "I8 >= 127.5",
    "I8 < 300",
    "U8 <= 120",
    "U8 != 6",
    "U8 > -1",
    "I16 >= -100",
    "I16 < 40000",
    "U16 > 32768",
    "U16 == 1600",
    "U16 >= 1600.5",
    "I32 > 0",
    "I32 <= -1999999999.5",
    "I32 != 3000000000",
    "U32 >= 2147483648",
    "U32 < 4294967296",
    "I64 > 0",
    "I64 >= -9223372036854775808",
    "I64 < 1.5e18",
    "U64 > 9223372036854775807",
    "U64 <= 9223372036854775808",
    "U64 < 0",
    "U64 >= 1.2e19",
    "F32 > 0.1",
    "F32 != 0.5",
    "F32 <= 3",
    "F32 == 16777216",
    "F64 >= -250.25",
    "F64 == 9007199254740992",
    "TN != 0",
    "TN < 100",
    "TN == -999",
    "I16 BETWEEN -20000 AND 20000",
    "I32 > -1e9 AND U16 < 50000 AND F32 > -2",
    "U8 >= 12 AND TN != 2 AND I64 < 9e18",
    "I32 > -2000000000 AND F32 != 0.5",
    "F64 > -1e9 AND F32 != 1 AND U16 != 3200",
    "SC > 4",
    "L == 1",
    "F32 > 16777217",  # not exact in float32
    "F64 < 9007199254740993",  # nor in float64
    "I32 == 2.5",
    "I64 > 9223372036854775808",  # beyond the numbers of the column
    "S == 'row7' OR I32 > 0",
    "S IN ('row1', 'row40') OR NOT (TN IS NULL OR U8 < 200)",
]


@pytest.mark.parametrize("where", WHERE)
@pytest.mark.parametrize("columns", [None, ["I32", "S", "V", "L", "U64", "F32"]])
def test_every_kind_of_column(typed_table, where, columns):
    kwargs = {"path": typed_table, "hdu": 1, "columns": columns}
    _assert_same(read_torch(where=where, **kwargs), _reference(where, **kwargs))


@pytest.mark.parametrize(
    "where", ["TN != 0", "I32 > -1e9 AND U16 < 50000", "F64 > 0 OR I8 == 3"]
)
def test_a_table_of_many_blocks(long_typed_table, where):
    kwargs = {"path": long_typed_table, "hdu": 1, "columns": FIXED_NUMERIC}
    _assert_same(read_torch(where=where, **kwargs), _reference(where, **kwargs))


@pytest.mark.parametrize(
    "where,why", [("V > 1", "fixed-size vector column 'V'"), ("VLA > 1", "'VLA'")]
)
def test_only_one_value_for_each_row_can_be_compared(typed_table, where, why):
    with pytest.raises(ValueError, match=why):
        read_torch(typed_table, where=where)


@pytest.mark.parametrize(
    "start_row,num_rows", [(1, -1), (4, 12), (7, 1), (40, 50), (1, 0), (60, 5)]
)
def test_row_windows_match(typed_table, start_row, num_rows):
    kwargs = {
        "path": typed_table,
        "hdu": 1,
        "columns": ["I16", "U32", "S", "VLA"],
        "start_row": start_row,
        "num_rows": num_rows,
    }
    where = "U16 >= 3200 AND TN != 1"
    _assert_same(read_torch(where=where, **kwargs), _reference(where, **kwargs))


def test_compressed_file(typed_table, tmp_path):
    import gzip

    gz = str(tmp_path / "typed.fits.gz")
    with open(typed_table, "rb") as src, gzip.open(gz, "wb") as dst:
        dst.write(src.read())
    kwargs = {"hdu": 1, "columns": ["I32", "U16"], "where": "U16 > 1600"}
    want = read_torch(typed_table, **kwargs)
    _assert_same(read_torch(gz, **kwargs), want)


def test_device_and_header_are_kept(typed_table):
    out, header = read_torch(
        typed_table, 1, columns=["U16"], where="U16 > 60000", return_header=True
    )
    assert out["U16"].dtype == torch.uint16
    assert out["U16"].tolist() == [
        v for v in (np.arange(N) * 1600).tolist() if v > 60000
    ]
    assert int(header["NAXIS2"]) == N


def test_arrays_of_different_lengths(tmp_path):
    path = str(tmp_path / "vla.fits")
    ids = np.arange(N, dtype=np.int32)
    torchfits.table.write(
        path,
        {
            "ID": ids,
            "J": [np.arange(k % 5, dtype=np.int32) * k for k in ids],
            "E": [np.full(k % 3, k / 4, dtype=np.float32) for k in ids],
            "B": [np.arange(k % 4) % 2 == 0 for k in ids],
        },
        overwrite=True,
    )
    for where in ("ID > 30", "ID < 0", "ID >= 0", "ID BETWEEN 5 AND 9"):
        got, want = read_torch(path, where=where), _reference(where, path=path)
        _assert_same(got, want)
        for name in ("J", "E", "B"):
            assert [t.dtype for t in got[name]] == [t.dtype for t in want[name]]


def test_a_filter_follows_file_rewrites(tmp_path):
    path = str(tmp_path / "rewrite.fits")
    torchfits.table.write(path, {"A": np.arange(10, dtype=np.int32)}, overwrite=True)
    first = read_torch(path, 1, columns=["A"], where="A > 6")
    assert first["A"].tolist() == [7, 8, 9]
    # Same size, new layout: the column is scaled now .
    torchfits.table.write(
        path,
        {"A": np.arange(10, dtype=np.int32)},
        schema={"A": {"bscale": 2.0, "bzero": 0.0}},
        overwrite=True,
    )
    second = read_torch(path, 1, columns=["A"], where="A > 6")
    assert second["A"].tolist() == [8.0, 10.0, 12.0, 14.0, 16.0, 18.0]
