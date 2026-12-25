"""read_torch(where=) runs the native windowed scan with the torch dialect.

read_torch(where=) evaluated every predicate in torch, one row window at a
time. Where the native scan evaluates a predicate exactly as the torch
evaluator does (integer and float columns, signed/unsigned conventions,
TNULL, float literals on integer columns, BETWEEN / AND chains, row
windows), the scan now runs natively and only matching rows are gathered;
everything else (scaled, logical or VLA columns, NaN/inf literals, integer
literals a float column cannot hold exactly, mmap=False) keeps the torch
evaluator. Both must return the same rows, dtypes and shapes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

import torchfits
from torchfits._io_engine import table_api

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


def _torch_evaluator(monkeypatch, **kwargs: Any) -> Any:
    with monkeypatch.context() as m:
        m.setattr(table_api, "_read_where_native", lambda *a, **k: None)
        return torchfits.table.read_torch(**kwargs)


def _native_calls(monkeypatch) -> list[int]:
    """Spy on the native windows read (one entry per window)."""
    import torchfits._C as cpp

    calls: list[int] = []
    original = cpp.read_fits_table_filtered

    def spy(*args: Any) -> Any:
        calls.append(args[-1])
        return original(*args)

    monkeypatch.setattr(cpp, "read_fits_table_filtered", spy)
    return calls


def _outcome(fn) -> Any:
    try:
        return fn()
    except (ValueError, RuntimeError, TypeError) as exc:
        return type(exc)


def _assert_same(got: Any, want: Any) -> None:
    if isinstance(want, type):
        assert got is want
        return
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


NATIVE = [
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
    # A float != after the first filter: NaN never matches (it did in the
    # native scan's multi-filter loop).
    "I32 > -2000000000 AND F32 != 0.5",
    "F64 > -1e9 AND F32 != 1 AND U16 != 3200",
]

EVALUATOR = [
    "SC > 4",  # scaled: TSCAL/TZERO
    "L == 1",  # logical
    "F32 > 16777217",  # integer literal not exact in float32
    "F64 < 9007199254740993",  # nor in float64
    "I32 == 2.5",  # constant predicate
    "I64 > 9223372036854775808",  # beyond int64 on a signed column
    "VLA > 1",
    "V > 1",
]


# Every column but the scaled and VLA ones (those outputs keep the evaluator).
FIXED = ["I8", "U8", "I16", "U16", "I32", "U32", "I64", "U64", "F32", "F64"]
FIXED += ["TN", "L", "S", "V"]


@pytest.mark.parametrize("where", NATIVE)
@pytest.mark.parametrize("columns", [FIXED, ["I32", "S", "V", "L", "U64", "F32"]])
def test_native_scan_matches_torch_evaluator(monkeypatch, typed_table, where, columns):
    kwargs = {"path": typed_table, "hdu": 1, "columns": columns, "where": where}
    want = _torch_evaluator(monkeypatch, **kwargs)
    calls = _native_calls(monkeypatch)
    got = torchfits.table.read_torch(**kwargs)
    assert calls, f"{where!r} did not use the native scan"
    _assert_same(got, want)


@pytest.mark.parametrize("where", NATIVE)
def test_native_scan_matches_torch_evaluator_past_blocks(
    monkeypatch, long_typed_table, where
):
    kwargs = {
        "path": long_typed_table,
        "hdu": 1,
        "columns": FIXED_NUMERIC,
        "where": where,
    }
    want = _torch_evaluator(monkeypatch, **kwargs)
    calls = _native_calls(monkeypatch)
    got = torchfits.table.read_torch(**kwargs)
    assert calls, f"{where!r} did not use the native scan"
    _assert_same(got, want)


@pytest.mark.parametrize("where", EVALUATOR)
def test_ineligible_predicates_keep_the_torch_evaluator(
    monkeypatch, typed_table, where
):
    kwargs = {"path": typed_table, "hdu": 1, "columns": ["I32", "F64"], "where": where}
    want = _outcome(lambda: _torch_evaluator(monkeypatch, **kwargs))
    calls = _native_calls(monkeypatch)
    got = _outcome(lambda: torchfits.table.read_torch(**kwargs))
    assert not calls
    _assert_same(got, want)


@pytest.mark.parametrize("columns", [["SC", "I32"], ["VLA"], None])
def test_scaled_or_vla_output_keeps_the_torch_evaluator(
    monkeypatch, typed_table, columns
):
    kwargs = {"path": typed_table, "hdu": 1, "columns": columns, "where": "I32 > 0"}
    want = _torch_evaluator(monkeypatch, **kwargs)
    calls = _native_calls(monkeypatch)
    got = torchfits.table.read_torch(**kwargs)
    assert not calls
    _assert_same(got, want)


@pytest.mark.parametrize(
    "start_row,num_rows", [(1, -1), (4, 12), (7, 1), (40, 50), (1, 0), (60, 5)]
)
@pytest.mark.parametrize("window", [5, 1 << 16])
def test_row_windows_match(monkeypatch, typed_table, start_row, num_rows, window):
    kwargs = {
        "path": typed_table,
        "hdu": 1,
        "columns": ["I16", "U32", "S"],
        "where": "U16 >= 3200 AND TN != 1",
        "start_row": start_row,
        "num_rows": num_rows,
    }
    want = _outcome(lambda: _torch_evaluator(monkeypatch, **kwargs))
    monkeypatch.setattr(table_api, "_WHERE_WINDOW_MIN_ROWS", window)
    monkeypatch.setattr(table_api, "_WHERE_WINDOW_MAX_ROWS", window)
    calls = _native_calls(monkeypatch)
    got = _outcome(lambda: torchfits.table.read_torch(**kwargs))
    _assert_same(got, want)
    # Bounded windows: never one scan over more than the window.
    assert all(0 < n <= window for n in calls), calls


def test_mmap_false_keeps_the_torch_evaluator(monkeypatch, typed_table):
    calls = _native_calls(monkeypatch)
    got = torchfits.table.read_torch(
        typed_table, 1, columns=["I32"], where="I32 > 0", mmap=False
    )
    assert not calls
    assert got["I32"].tolist() == [
        v for v in (np.arange(N) * 100_000_000 - 2_000_000_000).tolist() if v > 0
    ]


def test_compressed_file_falls_back(monkeypatch, typed_table, tmp_path):
    import gzip

    gz = str(tmp_path / "typed.fits.gz")
    with open(typed_table, "rb") as src, gzip.open(gz, "wb") as dst:
        dst.write(src.read())
    kwargs = {"hdu": 1, "columns": ["I32", "U16"], "where": "U16 > 1600"}
    want = torchfits.table.read_torch(typed_table, **kwargs)
    _assert_same(torchfits.table.read_torch(gz, **kwargs), want)


def test_device_and_header_are_kept(typed_table):
    out, header = torchfits.table.read_torch(
        typed_table, 1, columns=["U16"], where="U16 > 60000", return_header=True
    )
    assert out["U16"].dtype == torch.uint16
    assert out["U16"].tolist() == [
        v for v in (np.arange(N) * 1600).tolist() if v > 60000
    ]
    assert int(header["NAXIS2"]) == N


def test_vla_outputs_gather_only_matching_rows(monkeypatch, tmp_path):
    """VLA outputs: the evaluator splits out only the matching rows."""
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
        kwargs = {"path": path, "hdu": 1, "where": where}
        with monkeypatch.context() as m:
            m.setattr(table_api, "_read_where_windowed", lambda *a, **k: None)
            want = torchfits.table.read_torch(**kwargs)
        with monkeypatch.context() as m:
            m.setattr(table_api, "_WHERE_WINDOW_MIN_ROWS", 4)
            m.setattr(table_api, "_WHERE_WINDOW_MAX_ROWS", 4)
            got = torchfits.table.read_torch(**kwargs)
        _assert_same(got, want)
        for name in ("J", "E", "B"):
            assert [t.dtype for t in got[name]] == [t.dtype for t in want[name]]


def test_plan_cache_follows_file_rewrites(tmp_path):
    """The cached where= plan is reused only for the same file version."""
    path = str(tmp_path / "rewrite.fits")
    torchfits.table.write(path, {"A": np.arange(10, dtype=np.int32)}, overwrite=True)
    first = torchfits.table.read_torch(path, 1, columns=["A"], where="A > 6")
    assert first["A"].tolist() == [7, 8, 9]
    # Same size, new layout: the column is scaled now (the plan must change).
    torchfits.table.write(
        path,
        {"A": np.arange(10, dtype=np.int32)},
        schema={"A": {"bscale": 2.0, "bzero": 0.0}},
        overwrite=True,
    )
    second = torchfits.table.read_torch(path, 1, columns=["A"], where="A > 6")
    assert second["A"].tolist() == [8.0, 10.0, 12.0, 14.0, 16.0, 18.0]


def test_plan_cache_is_safe_under_concurrent_readers(monkeypatch, tmp_path):
    """Threads filling and evicting the plan cache at once: the eviction took
    ``next(iter(_WHERE_PLANS))`` while other threads inserted, which raised
    "dictionary changed size during iteration" (or StopIteration)."""
    import sys
    import threading

    path = str(tmp_path / "plans.fits")
    torchfits.table.write(path, {"A": np.arange(10, dtype=np.int32)}, overwrite=True)
    # Only the cache is exercised: header parse, column check and planner
    # are stubbed out.
    monkeypatch.setattr(torchfits, "read_header", lambda *a, **k: {})
    monkeypatch.setattr(
        "torchfits._table._read_schema._validate_where_columns", lambda *a, **k: None
    )
    monkeypatch.setattr(table_api, "_native_torch_where_filters", lambda *a: None)
    monkeypatch.setattr(table_api, "_WHERE_PLANS", {})
    errors: list[BaseException] = []

    def worker(t: int) -> None:
        try:
            for i in range(3000):
                where = f"A > {t * 100000 + i}"
                table_api._where_plan(None, path, 1, ["A"], where, ["A"], ())
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    finally:
        sys.setswitchinterval(old)
    assert errors == []
    assert len(table_api._WHERE_PLANS) <= table_api._WHERE_PLANS_MAX
