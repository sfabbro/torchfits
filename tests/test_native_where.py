"""``where=`` in ``table.read``, ``table.scan`` and ``table.scan_torch``.

Every kind of test on every kind of column selects the rows that a row by row
evaluation in plain Python selects, in the representation of an unfiltered read.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import torch

from torchfits import table
from torchfits._where import parse_where_expression, where_columns_from_ast
from where_reference import select_rows, where_mask

N = 1000
COLS = ["I16", "J", "K", "B", "SB", "U16", "U32", "U64", "E", "D", "S", "L", "V", "SC"]


@pytest.fixture(scope="module")
def catalog(tmp_path_factory: pytest.TempPathFactory) -> str:
    rng = np.random.default_rng(7)
    e = rng.uniform(-1, 1, N).astype(np.float32)
    e[::17] = np.nan
    d = rng.uniform(-2, 2, N)
    d[::23] = np.nan
    i16 = rng.integers(-50, 51, N).astype(np.int16)
    cols = {
        "I16": i16,
        "J": rng.integers(-(2**31), 2**31 - 1, N, dtype=np.int64).astype(np.int32),
        "K": rng.integers(-(2**62), 2**62, N, dtype=np.int64),
        "B": rng.integers(0, 256, N).astype(np.uint8),
        "SB": rng.integers(-128, 128, N).astype(np.int8),
        "U16": rng.integers(0, 2**16, N).astype(np.uint16),
        "U32": rng.integers(0, 2**32, N, dtype=np.uint64).astype(np.uint32),
        "U64": rng.integers(0, 2**63, N, dtype=np.uint64) * np.uint64(2),
        "E": e,
        "D": d,
        "S": np.array(["ab", "cde", "", "fghi"] * (N // 4)),
        "L": np.array([True, False, True, True] * (N // 4)),
        "V": np.arange(3 * N, dtype=np.int32).reshape(N, 3),
        "SC": rng.integers(0, 100, N).astype(np.int16),
    }
    path = tmp_path_factory.mktemp("native-where") / "cat.fits"
    table.write(
        str(path),
        cols,
        schema={
            "I16": {"tnull": -50},
            "J": {"tnull": int(cols["J"][5])},
            "SC": {"format": "I", "bscale": 0.5, "bzero": 10.0},
        },
        overwrite=True,
    )
    return str(path)


def _norm(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    if isinstance(value, list):
        return [_norm(v) for v in value]
    return value


def _assert_same(got: pa.Table, want: pa.Table) -> None:
    assert got.schema == want.schema
    assert got.num_rows == want.num_rows
    for name in want.column_names:
        assert _norm(got[name].to_pylist()) == _norm(want[name].to_pylist()), name


def _reference(
    path: str,
    where: str,
    *,
    columns: list[str] | None = None,
    row_slice: Any = None,
    **kwargs: Any,
) -> pa.Table:
    """The reference over an unfiltered read of the same window."""
    pred = where_columns_from_ast(parse_where_expression(where))
    read_cols = None if columns is None else list(dict.fromkeys(columns + pred))
    base = table.read(path, columns=read_cols, row_slice=row_slice, **kwargs)
    out = select_rows(base, where)
    return out if columns is None else out.select(columns)


WHERE = [
    "I16 > 3",
    "I16 <= -5",
    "I16 != 0",
    "J > 0",
    "J != 7",
    "J > 2.5",
    "J < -1000.5",
    "K >= 1099511627776",
    "B == 200",
    "B > 100.5",
    "SB < 0",
    "SB >= -3",
    "U16 > 40000",
    "U16 >= 40000.5",
    "U32 < 3000000000",
    "U64 >= 9223372036854775808",
    "U64 < 4611686018427387904",
    "E < 0.5",
    "E < 0.2",
    "D >= -0.3 AND E <= 0.1",
    "E != 0.25",
    "E > -1e30",
    "D BETWEEN -1 AND 1",
    "D != 0",
    "I16 > 3 AND E < 0.5 AND U16 < 60000",
    "I16 > 1000",
    "S == 'ab'",
    "S >= 'cd' AND S != ''",
    "S IN ('ab', 'fghi')",
    "L == TRUE",
    "I16 > 3 OR J < 0",
    "I16 IN (1, 2, 3)",
    "NOT (I16 IN (1, 2, 3) OR E < 0)",
    "D NOT BETWEEN -1 AND 1",
    "SC > 20",
    "SC == 10.5 OR SC == 12",
    "I16 IS NULL",
    "E IS NOT NULL AND J IS NOT NULL",
    "E < inf",
    "J == 2.5 AND I16 > 0",
    # Columns beside columns, and formulas
    "I16 > SB",
    "J < K",
    "U64 > K",
    "E > D",
    "NOT E > D",
    "3 < I16",
    "I16 BETWEEN SB AND SC",
    "I16 NOT BETWEEN SB AND 20",
    "B & 4 == 4",
    "(B & 6) != 0 AND I16 > 0",
    "B & 4 == 0 & I16 > 0",
    "U64 & 1 == 1",
    "U64 | 1 > K",
    "SB & 3 == 1",
    "I16 + SB > 10",
    "I16 - U16 < -30000",
    "K * 4 > 0",
    "K * K > 1000000000000000000000",
    "U64 * 2 - K > 18446744073709551616",
    "NOT K * 4 > 0",
    "-I16 > 3",
    "abs(I16) == 50",
    "abs(D) < 0.5",
    "I16 / SB > 1",
    "NOT I16 / SB > 1",
    "NOT (I16 / SB > 1 OR J > 0)",
    "NOT (I16 / SB > 1 AND J > 0)",
    "I16 / SB IS NULL",
    "I16 / SB IS NOT NULL AND E IS NULL",
    "NOT (I16 + 1 IS NULL)",
    "I16 % 7 == 3",
    "I16 % SB == -1",
    "D % 0.5 > 0.25",
    "E * 2 > 0.5",
    "E ** 2 + D ** 2 < 1",
    "D ** 3 < 0.1",
    "sqrt(D) > 0.5",
    "NOT sqrt(D) > 0.5",
    "log(D) < 0",
    "log10(B) >= 2",
    "exp(E) > 1.5",
    "sin(D) > cos(D)",
    "tan(E) < 0.1 AND tanh(D) > 0 AND sinh(D) < 1 AND cosh(D) < 2",
    "arcsin(D) > 0.5 OR arccos(D) > 2",
    "atan2(E, D) > arctan(E)",
    "floor(SC) == 12",
    "ceil(D) == round(D)",
    "min(I16, SB) > 0",
    "max(E, D) < 0",
    "max(U64, K) > 9000000000000000000",
    "angsep(D, E, 0.5, 0.5) < 0.7",
    "I16 + 1 IN (2, 3, SB)",
    "I16 + 1 NOT IN (2, 3)",
    "I16 IN (SB, 4)",
    "L",
    "NOT L AND I16 > 0",
    "~L",
    "L AND (S == 'ab' OR I16 > SB)",
    "I16 > SB AND S IN ('ab', 'cde')",
    "I16 + SB BETWEEN -3 AND 3 OR D BETWEEN 0 AND 0.1",
]


@pytest.mark.parametrize("where", WHERE)
@pytest.mark.parametrize("row_slice", [None, (100, 637)])
def test_read_matches_the_reference(catalog: str, where: str, row_slice: Any) -> None:
    got = table.read(catalog, columns=COLS, where=where, row_slice=row_slice)
    _assert_same(got, _reference(catalog, where, columns=COLS, row_slice=row_slice))


@pytest.mark.parametrize("where", ["I16 > 3", "J != 7", "J > 0 AND E < 0"])
@pytest.mark.parametrize("apply_fits_nulls", [True, False])
def test_tnull_and_projection(catalog: str, where: str, apply_fits_nulls: bool) -> None:
    """TNULL never matches with nulls applied, and is a plain value without.

    The projection leaves out the predicate columns."""
    kwargs = {"apply_fits_nulls": apply_fits_nulls}
    for columns in (["S", "L", "V", "U64"], COLS):
        got = table.read(
            catalog, columns=columns, where=where, row_slice=(5, 900), **kwargs
        )
        want = _reference(catalog, where, columns=columns, row_slice=(5, 900), **kwargs)
        _assert_same(got, want)
    if where == "I16 > 3":
        # The I16 TNULL (-50) never satisfies > 3; check the != shape instead.
        nulls = table.read(catalog, columns=["I16"], where="I16 != 1", **kwargs)
        assert (nulls["I16"].null_count == 0) and (
            (-50 in nulls["I16"].to_pylist()) is (not apply_fits_nulls)
        )


def test_metadata_and_decode_options(catalog: str) -> None:
    for kwargs in (
        {"include_fits_metadata": True},
        {"decode_bytes": False},
        {"strip": False},
    ):
        got = table.read(catalog, columns=COLS, where="E < 0", **kwargs)
        _assert_same(got, _reference(catalog, "E < 0", columns=COLS, **kwargs))


def test_empty_result_keeps_schema(catalog: str) -> None:
    for row_slice in (None, (10, 20), (N, N + 5)):
        got = table.read(catalog, columns=COLS, where="I16 > 1000", row_slice=row_slice)
        want = _reference(catalog, "I16 > 1000", columns=COLS, row_slice=row_slice)
        assert got.num_rows == 0
        _assert_same(got, want)


@pytest.mark.parametrize("batch_size", [37, 256, 5000])
@pytest.mark.parametrize("row_slice", [None, (90, 731)])
def test_scan_reads_each_window_once(
    catalog: str, batch_size: int, row_slice: Any, table_reads: list
) -> None:
    where = "E < 0.2 AND I16 >= -20"
    cols = ["I16", "E", "S", "U32"]
    batches = list(
        table.scan(
            catalog,
            columns=cols,
            where=where,
            row_slice=row_slice,
            batch_size=batch_size,
        )
    )
    start, stop = row_slice or (0, N)
    assert table_reads == [
        ("arrow", row, min(row + batch_size, stop))
        for row in range(start, stop, batch_size)
    ]
    got = pa.Table.from_batches(batches)
    _assert_same(got, _reference(catalog, where, columns=cols, row_slice=row_slice))


def test_scan_without_matches_yields_typed_empty_batch(catalog: str) -> None:
    batches = list(table.scan(catalog, columns=["I16"], where="I16 > 999"))
    assert len(batches) == 1 and batches[0].num_rows == 0
    assert batches[0].schema.field("I16").type == pa.int16()


def _torch_reference(path: str, where: str, columns: list[str], row_slice: Any) -> dict:
    full = {}
    for chunk in table.scan_torch(path, columns=columns, row_slice=row_slice):
        for k, v in chunk.items():
            full.setdefault(k, []).append(v)
    full = {k: torch.cat(v) for k, v in full.items()}
    pred = where_columns_from_ast(parse_where_expression(where))
    mask_tbl = table.read(path, columns=pred, row_slice=row_slice)
    mask = torch.tensor(where_mask(mask_tbl, where))
    return {k: v[mask] for k, v in full.items()}


@pytest.mark.parametrize("where", ["U16 > 30000 AND E < 0.5", "S == 'cde'"])
@pytest.mark.parametrize("row_slice", [None, (33, 777)])
def test_scan_torch_where_matches_unfiltered_rows(
    catalog: str, where: str, row_slice: Any
) -> None:
    cols = ["I16", "U16", "U64", "SB", "S", "V", "L"]
    chunks = list(
        table.scan_torch(
            catalog, columns=cols, row_slice=row_slice, batch_size=101, where=where
        )
    )
    assert all(next(iter(c.values())).shape[0] > 0 for c in chunks)
    want = _torch_reference(catalog, where, cols, row_slice)
    got = {k: torch.cat([c[k] for c in chunks]) for k in want}
    assert list(chunks[0].keys()) == cols
    for k in want:
        assert got[k].dtype == want[k].dtype, k
        assert torch.equal(got[k], want[k]), k


def test_scan_torch_where_validates_eagerly(catalog: str) -> None:
    with pytest.raises(ValueError):
        table.scan_torch(catalog, where="I16 >")


def test_where_beside_variable_length_arrays(tmp_path: Path) -> None:
    path = str(tmp_path / "vla.fits")
    arrays = [np.arange(k, dtype=np.int32) for k in range(3)]
    table.write(path, {"A": np.arange(3, dtype=np.int32), "V": arrays})
    found = table.read(path, where="A > 0")
    assert found["A"].to_pylist() == [1, 2]
    assert found["V"].to_pylist() == [[0], [0, 1]]


def test_where_read_for_arrow_is_torch_free(catalog: str) -> None:
    script = f"""
import sys
import torchfits.table as T
t = T.read({catalog!r}, columns=['I16', 'S'], where="E < 0.5 AND S != 'ab'")
n = sum(b.num_rows for b in T.scan({catalog!r}, where='I16 > 3', batch_size=300))
assert t.num_rows > 0 and n > 0
print("torch" in sys.modules)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "False"


def _signed_byte_table(path: Path) -> str:
    """ID (1I) 10..13 and S (literal TFORM 1S) bytes -128, 0, 127, -1."""

    def block(cards: list[str]) -> bytes:
        text = "".join(card.ljust(80) for card in [*cards, "END"]).encode("ascii")
        return text + b" " * (-len(text) % 2880)

    primary = block(
        [
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    0",
            "EXTEND  =                    T",
        ]
    )
    rows = b"".join(
        np.array([ident], ">i2").tobytes() + bytes([value & 0xFF])
        for ident, value in zip(range(10, 14), (-128, 0, 127, -1))
    )
    head = block(
        [
            "XTENSION= 'BINTABLE'",
            "BITPIX  =                    8",
            "NAXIS   =                    2",
            "NAXIS1  =                    3",
            "NAXIS2  =                    4",
            "PCOUNT  =                    0",
            "GCOUNT  =                    1",
            "TFIELDS =                    2",
            "TTYPE1  = 'ID      '",
            "TFORM1  = '1I      '",
            "TTYPE2  = 'S       '",
            "TFORM2  = '1S      '",
        ]
    )
    path.write_bytes(primary + head + rows + b"\0" * (-len(rows) % 2880))
    return str(path)


def test_signed_byte_column_is_not_sign_flipped(tmp_path: Path) -> None:
    # TFORM 1S bytes -128, 0, 127, -1 read back as 0, -128, -1, 127, and the
    # filters S == -1, S == -128 and S < 0 returned no rows.
    path = _signed_byte_table(tmp_path / "s.fits")
    assert table.read_torch(path, columns=["S"])["S"].tolist() == [-128, 0, 127, -1]
    for where, ids in (
        ("S == -1", [13]),
        ("S == -128", [10]),
        ("S < 0", [10, 13]),
        ("S == 0", [11]),
        ("ID > 0 AND S < 0", [10, 13]),
    ):
        assert table.read_torch(path, where=where)["ID"].tolist() == ids, where
