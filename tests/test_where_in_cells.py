"""``where=`` with cells that have several values: one of them, as in ``MAGS[2] < 20``, or
all, as in ``any(MAGS < 20)``."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table
from torchfits.data import FitsTableDataset, FitsTableIterableDataset
from torchfits.where import (
    evaluate_where,
    parse_where_expression,
    where_columns_from_ast,
)

N = 400


@pytest.fixture(scope="module")
def columns() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(8)
    mags = rng.uniform(15, 25, (N, 5)).astype(np.float32)
    mags[rng.random((N, 5)) < 0.05] = np.nan
    mags[7] = np.nan
    mags[8, 1:] = np.nan
    return {
        "ID": np.arange(N, dtype=np.int64),
        "MAGS": mags,
        "IMAGE": rng.integers(-50, 50, (N, 2, 3)).astype(np.int32),
        "BYTES": rng.integers(0, 256, (N, 3)).astype(np.uint8),
        "UNSIGNED": rng.integers(0, 2**16, (N, 2)).astype(np.uint16),
        "GOOD": rng.random((N, 3)) < 0.6,
        "BITS": rng.random((N, 11)) < 0.5,
        "NAMES": rng.choice(["a", "bc", "def", ""], (N, 3)),
        "FLUX": rng.uniform(0, 30, N),
    }


@pytest.fixture(scope="module", params=["binary", "compressed"])
def catalog(request, columns, tmp_path_factory) -> str:
    path = str(tmp_path_factory.mktemp("cells") / "catalog.fits")
    schema = {"BITS": {"format": "11X"}}
    table.write(path, columns, schema=schema, compress=request.param == "compressed")
    return path


CASES = {
    "MAGS[2] < 20": lambda c: c["MAGS"][:, 2] < 20,
    "20 > MAGS[-1]": lambda c: c["MAGS"][:, 4] < 20,
    "NOT MAGS[0] < 20": lambda c: c["MAGS"][:, 0] >= 20,
    "MAGS[0] IS NULL OR MAGS[4] IS NULL": lambda c: (
        np.isnan(c["MAGS"][:, 0]) | np.isnan(c["MAGS"][:, 4])
    ),
    "MAGS[0] - MAGS[1] > 0.5": lambda c: c["MAGS"][:, 0] - c["MAGS"][:, 1] > 0.5,
    "MAGS[3] < FLUX AND FLUX < 28": lambda c: (
        (c["MAGS"][:, 3] < c["FLUX"]) & (c["FLUX"] < 28)
    ),
    "MAGS[1] BETWEEN 17 AND 19": lambda c: (
        (c["MAGS"][:, 1] >= 17) & (c["MAGS"][:, 1] <= 19)
    ),
    "IMAGE[1, 2] > 0": lambda c: c["IMAGE"][:, 1, 2] > 0,
    # One place counts through the whole cell, which is how a plain read gives it.
    "IMAGE[5] > 0": lambda c: c["IMAGE"][:, 1, 2] > 0,
    "IMAGE[-2, 0] IN (1, 2, 3, 4, 5)": lambda c: np.isin(
        c["IMAGE"][:, 0, 0], [1, 2, 3, 4, 5]
    ),
    "BYTES[1] & 0b110 = 0": lambda c: c["BYTES"][:, 1] & 6 == 0,
    "UNSIGNED[1] > 40000": lambda c: c["UNSIGNED"][:, 1] > 40000,
    "GOOD[0] AND NOT GOOD[2]": lambda c: c["GOOD"][:, 0] & ~c["GOOD"][:, 2],
    "BITS[0] AND BITS[9] = 1": lambda c: c["BITS"][:, 0] & c["BITS"][:, 9],
    "NAMES[1] = 'bc'": lambda c: c["NAMES"][:, 1] == "bc",
    "NAMES[-1] NOT IN ('a', '')": lambda c: ~np.isin(c["NAMES"][:, 2], ["a", ""]),
    # Of a whole cell.
    "any(MAGS < 16)": lambda c: (c["MAGS"] < 16).any(1),
    "ALL(GOOD)": lambda c: c["GOOD"].all(1),
    "all(MAGS > 17)": lambda c: (c["MAGS"] > 17).all(1),
    # It is not known whether a missing one is below 16.
    "NOT any(MAGS < 16)": lambda c: (c["MAGS"] >= 16).all(1),
    "NOT all(MAGS < 24)": lambda c: (c["MAGS"] >= 24).any(1),
    "any(NOT MAGS < 24)": lambda c: (c["MAGS"] >= 24).any(1),
    "any(MAGS IS NULL)": lambda c: np.isnan(c["MAGS"]).any(1),
    "all(MAGS IS NOT NULL)": lambda c: ~np.isnan(c["MAGS"]).any(1),
    "any(MAGS BETWEEN 17 AND 17.5) AND ID > 9": lambda c: (
        ((c["MAGS"] >= 17) & (c["MAGS"] <= 17.5)).any(1) & (c["ID"] > 9)
    ),
    "any(MAGS < 17 AND MAGS > 16.5)": lambda c: (
        (c["MAGS"] < 17) & (c["MAGS"] > 16.5)
    ).any(1),
    "count(MAGS < 20) >= 3": lambda c: (c["MAGS"] < 20).sum(1) >= 3,
    "3 > count(MAGS < 20)": lambda c: (c["MAGS"] < 20).sum(1) < 3,
    "count(MAGS IS NOT NULL) IN (3, 4)": lambda c: np.isin(
        (~np.isnan(c["MAGS"])).sum(1), [3, 4]
    ),
    "count(GOOD) BETWEEN 1 AND 2": lambda c: np.isin(c["GOOD"].sum(1), [1, 2]),
    "NOT count(BITS) = 5": lambda c: c["BITS"].sum(1) != 5,
    "sum(BITS) > 6": lambda c: c["BITS"].sum(1) > 6,
    "any(IMAGE IN (1, 2, 3))": lambda c: np.isin(c["IMAGE"], [1, 2, 3]).any((1, 2)),
    "any(BYTES & 0b11 = 3)": lambda c: (c["BYTES"] & 3 == 3).any(1),
    "all(UNSIGNED > 40000)": lambda c: (c["UNSIGNED"] > 40000).all(1),
    "any(NAMES = 'def')": lambda c: (c["NAMES"] == "def").any(1),
    "count(NAMES IN ('a', '')) = 2": lambda c: (
        np.isin(c["NAMES"], ["a", ""]).sum(1) == 2
    ),
    # The value of the row goes with each one of the cell.
    "any(MAGS > FLUX)": lambda c: (c["MAGS"] > c["FLUX"][:, None]).any(1),
    "all(MAGS >= MAGS[0])": lambda c: (c["MAGS"] >= c["MAGS"][:, :1]).all(1),
    "any(IMAGE > IMAGE[0, 0] + 90)": lambda c: (
        c["IMAGE"] > c["IMAGE"][:, :1, :1] + 90
    ).any((1, 2)),
    "any(BYTES > GOOD * 200)": lambda c: (c["BYTES"] > c["GOOD"] * 200).any(1),
    "any(FLUX > 20)": lambda c: c["FLUX"] > 20,
    # One number of a cell, without those that are missing.
    "sum(IMAGE) > 20": lambda c: c["IMAGE"].sum((1, 2)) > 20,
    "sum(IMAGE * 2 + 1) % 7 = 0": lambda c: (
        np.fmod((c["IMAGE"] * 2 + 1).sum((1, 2)), 7) == 0
    ),
    "sum(MAGS) < 60": lambda c: of_cells(np.nansum, c["MAGS"]) < 60,
    "mean(MAGS) > 20": lambda c: of_cells(np.nanmean, c["MAGS"]) > 20,
    "AVERAGE(MAGS) > 20": lambda c: of_cells(np.nanmean, c["MAGS"]) > 20,
    "median(MAGS) > 20": lambda c: of_cells(np.nanmedian, c["MAGS"]) > 20,
    "median(IMAGE) = 1.5": lambda c: np.median(c["IMAGE"].reshape(N, 6), axis=1) == 1.5,
    "stddev(MAGS) < 2": lambda c: of_cells(np.nanstd, c["MAGS"], ddof=1) < 2,
    "min(MAGS) < 16": lambda c: of_cells(np.nanmin, c["MAGS"]) < 16,
    "max(IMAGE) - min(IMAGE) < 60": lambda c: np.ptp(c["IMAGE"], axis=(1, 2)) < 60,
    "max(MAGS[0], FLUX) < 20": lambda c: np.maximum(c["MAGS"][:, 0], c["FLUX"]) < 20,
    "sum(MAGS) IS NULL": lambda c: np.isnan(c["MAGS"]).all(1),
    "any(MAGS - mean(MAGS) > 5)": lambda c: (
        c["MAGS"] - of_cells(np.nanmean, c["MAGS"])[:, None] > 5
    ).any(1),
}


def of_cells(function, cells: np.ndarray, **options) -> np.ndarray:
    """A number for each cell, computed as doubles. Those without any are NaN."""
    is_empty = np.isnan(cells).all(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        found = function(cells.astype(np.float64), axis=1, **options)
    return np.where(is_empty, np.nan, found)


@pytest.mark.parametrize("where", CASES)
def test_every_reader_has_the_same_rows(catalog, columns, where) -> None:
    rows = np.flatnonzero(CASES[where](columns)).tolist()
    assert 0 < len(rows) < N
    options = {"columns": ["ID", "MAGS"], "where": where}

    def check(found) -> None:
        assert np.asarray(found).tolist() == rows

    check(table.read(catalog, **options)["ID"])
    found = table.read_torch(catalog, **options)
    check(found["ID"])
    assert np.array_equal(found["MAGS"], columns["MAGS"][rows], equal_nan=True)
    parts = list(table.scan_torch(catalog, batch_size=77, **options))
    check(torch.cat([part["ID"] for part in parts]))
    parts = list(table.scan(catalog, batch_size=77, **options))
    check(np.concatenate([part["ID"] for part in parts]))
    for lazy in (False, True):
        dataset = FitsTableDataset(catalog, return_label=False, lazy=lazy, **options)
        check([int(row["ID"]) for row in dataset])
    stream = FitsTableIterableDataset(catalog, batch_size=64, **options)
    check([int(row["ID"]) for row in stream])
    with torchfits.open(catalog) as hdus:
        check(hdus[1].filter(where)["ID"])
    if "NAMES" in where:  # Python decodes what the native library does not know
        check(table.read(catalog, encoding="cp1252", **options)["ID"])


@pytest.mark.parametrize("where", CASES)
def test_columns_in_memory(columns, where) -> None:
    ast = parse_where_expression(where)
    mask = evaluate_where(ast, columns)
    assert mask.dtype == bool
    assert np.array_equal(mask, CASES[where](columns))
    # Whoever fetches columns has to know them by name.
    assert set(where_columns_from_ast(ast)) <= set(columns)


def test_the_rows_of_fitsio(catalog, columns, tmp_path) -> None:
    """It calls CFITSIO, which counts from 1, and the axes the other way round."""
    fitsio = pytest.importorskip("fitsio")
    path = str(tmp_path / "plain.fits")
    table.write(path, columns, schema={"BITS": {"format": "11X"}})
    same = {
        "MAGS[2] < 20": "MAGS[3] < 20",
        "MAGS[0] - MAGS[1] > 0.5": "MAGS[1] - MAGS[2] > 0.5",
        "IMAGE[1, 2] > 0": "IMAGE[3, 2] > 0",
        "BYTES[1] & 6 = 0": "(BYTES[2] & 6) == 0",
        "UNSIGNED[1] > 40000": "UNSIGNED[2] > 40000",
        "GOOD[0] AND NOT GOOD[2]": "GOOD[1] && !GOOD[3]",
        "MAGS[0] IS NULL": "ISNULL(MAGS[1])",
        "count(MAGS < 20) >= 3": "SUM(MAGS < 20) >= 3",
        "count(MAGS IS NOT NULL) = 4": "NVALID(MAGS) == 4",
        "sum(IMAGE) > 20": "SUM(IMAGE) > 20",
        "mean(MAGS) > 20": "AVERAGE(MAGS) > 20",
        "min(MAGS) < 16": "MIN(MAGS) < 16",
        "max(IMAGE) - min(IMAGE) < 60": "MAX(IMAGE) - MIN(IMAGE) < 60",
        # They have the lower one of two in the middle, and 0 for a single number.
        "median(MAGS) > 20 AND count(MAGS IS NULL) IN (0, 2, 4)": (
            "MEDIAN(MAGS) > 20 && (NVALID(MAGS) % 2 == 1)"
        ),
        "stddev(MAGS) < 2": "STDDEV(MAGS) < 2 && NVALID(MAGS) > 1",
    }
    with fitsio.FITS(path) as fits:
        for ours, theirs in same.items():
            found = table.read(catalog, columns=["ID"], where=ours)["ID"].to_pylist()
            assert found == fits[1].where(theirs).tolist(), ours


def test_missing_and_scaled_values(tmp_path) -> None:
    fits = pytest.importorskip("astropy.io.fits")
    path = tmp_path / "missing.fits"
    numbers = np.array([[1, -9], [-9, 2], [3, 4]], dtype=np.int16)
    made = [
        fits.Column("A", "2I", null=-9, array=numbers),
        fits.Column("S", "2I", null=-9, array=numbers),
    ]
    fits.BinTableHDU.from_columns(made).writeto(path)
    for key, value in (("TSCAL2", 0.5), ("TZERO2", 10.0)):
        fits.setval(path, key, value=value, ext=1)

    def rows(where: str) -> list[int]:
        found = table.read_torch(path, where=f"{where}")["A"][:, 0].tolist()
        return [[1, -9, 3].index(number) for number in found]

    assert rows("A[0] < 5") == [0, 2]
    assert rows("NOT A[0] > 5") == [0, 2]
    assert rows("A[0] IS NULL") == [1]
    assert rows("A[0] + 0 IS NULL") == [1]
    assert rows("A[1] IS NOT NULL") == [1, 2]
    assert rows("S[1] <= 11") == [1]
    assert rows("S[0] IS NULL") == [1]


def test_missing_and_scaled_values_of_a_cell(tmp_path) -> None:
    fits = pytest.importorskip("astropy.io.fits")
    path = tmp_path / "missing.fits"
    numbers = np.array([[1, -9], [-9, -9], [3, 4]], dtype=np.int16)
    large = np.array([[2**62, 2**62], [1, -1], [2**53, 1]])
    made = [
        fits.Column("ID", "J", array=np.arange(3)),
        fits.Column("A", "2I", null=-9, array=numbers),
        fits.Column("S", "2I", null=-9, array=numbers),
        fits.Column("K", "2K", array=large),
    ]
    fits.BinTableHDU.from_columns(made).writeto(path)
    for key, value in (("TSCAL3", 0.5), ("TZERO3", 10.0)):
        fits.setval(path, key, value=value, ext=1)

    def rows(where: str) -> list[int]:
        return table.read_torch(path, where=where)["ID"].tolist()

    assert rows("any(A < 4)") == [0, 2]
    assert rows("NOT any(A > 3)") == []
    assert rows("all(A > 0)") == [2]
    assert rows("count(A > 0) = 0") == [1]
    assert rows("sum(A) = 1 OR sum(A) = 7") == [0, 2]
    assert rows("sum(A) IS NULL") == [1]
    assert rows("max(S) = 12") == [2]
    assert rows("any(S = 10.5)") == [0]
    assert rows("all(S IS NULL)") == [1]
    # Integers are not rounded, and can be longer than those of a column.
    assert rows(f"sum(K) = {2**63}") == [0]
    assert rows(f"sum(K) = {2**53 + 1}") == [2]


def test_texts_that_share_a_cell(tmp_path) -> None:
    fits = pytest.importorskip("astropy.io.fits")
    path = str(tmp_path / "texts.fits")
    # 14 characters are 3 texts of 4, and 2 that belong to none.
    cells = np.array([b"a\0xxb   c\0\0dzz", b"aa  bb  cc  zz"], dtype="S14")
    column = fits.Column("T", "14A", array=cells)
    fits.BinTableHDU.from_columns([column]).writeto(path)
    fits.setval(path, "TFORM1", value="14A4", ext=1)

    def count(where: str) -> int:
        found = table.read(path, where=where).num_rows
        assert table.read(path, where=where, encoding="cp1252").num_rows == found
        with torchfits.open(path) as hdus:
            assert hdus[1].filter(where).num_rows == found
        return found

    assert count("T[0] = 'a'") == 1
    assert count("T[1] = 'b' AND T[2] = 'c'") == 1
    assert count("T[-1] = 'cc'") == 1
    assert count("any(T = 'cc')") == 1
    assert count("count(T IN ('a', 'aa', 'bb')) = 2") == 1
    assert count("any(T = 'zz')") == 0
    with pytest.raises(ValueError, match=r"T\[3\]"):
        count("T[3] = 'zz'")


@pytest.mark.parametrize(
    ("where", "why"),
    [
        ("MAGS[5] < 20", r"MAGS\[5\], and the cells .* \(5,\), counted from 0"),
        ("MAGS[-6] < 20", r"MAGS\[-6\]"),
        ("IMAGE[2, 0] < 20", r"\(2, 3\)"),
        ("IMAGE[0, 0, 0] < 20", "one place, or one for each axis"),
        ("FLUX[0] < 20", "'FLUX' has one value in a row"),
        ("MAGS < 20", "fixed-size vector column 'MAGS'"),
        ("MAGS[0:2] < 20", "by integers"),
        ("MAGS[ID] < 20", "by integers"),
        ("MAGS[1.0] < 20", "by integers"),
        ("MAGS[TRUE] < 20", "by integers"),
        ("(MAGS + 1)[0] < 20", "out of a column"),
        ("MAGS[0 < 20", "Unbalanced"),
        ("MAGS[] < 20", "where"),
        ("MAGS[0]", "no truth values"),
        ("NAMES[0] + 1 = 2", "has text"),
        ("NAMES[0] = 2", "cannot compare"),
        ("NOBODY[0] = 2", "NOBODY"),
        ("MAGS + sum(MAGS) > 1", r"'MAGS' by itself: .* such as MAGS\[0\], or all"),
        ("min(MAGS, 20) < 19", r"'MAGS' by itself"),
        ("any(MAGS > IMAGE)", "cells with 5 values and cells with 6 values"),
        ("any(MAGS)", "'MAGS', which has no truth values"),
        ("any(MAGS) > 2", r"not with answers; count\(MAGS < 20\) > 2 asks how many"),
        (
            "sum(MAGS > 2) > 2",
            r"not with answers; count\(MAGS < 20\) > 2 asks how many",
        ),
        ("count(MAGS < 20)", r"count\(\) stands beside a whole number"),
        ("count(MAGS < 20) > ID", r"count\(\) stands beside a whole number"),
        ("count(MAGS < 20) > 1.5", r"count\(\) stands beside a whole number"),
        ("any()", r"any\(\) takes one argument"),
        ("any(MAGS < 1, MAGS > 2)", r"any\(\) takes one argument"),
        ("sum(MAGS, 2) > 2", r"sum\(\) takes one argument"),
        ("sum(NAMES) = 2", "has text"),
        ("any(NAMES = 2)", "cannot compare"),
        ("any(NOBODY = 2)", "NOBODY"),
    ],
)
def test_what_no_cell_has(catalog, where, why) -> None:
    with pytest.raises(ValueError, match=why):
        table.read(catalog, where=where)
    with torchfits.open(catalog) as hdus, pytest.raises(ValueError, match=why):
        hdus[1].filter(where)


def test_arrays_of_any_length(tmp_path) -> None:
    path = tmp_path / "ragged.fits"
    table.write(
        path, {"R": [np.arange(3), np.arange(1)]}, schema={"R": {"format": "PJ"}}
    )
    with pytest.raises(ValueError, match="list/VLA column 'R'"):
        table.read_torch(path, where="R[0] = 0")
    with pytest.raises(ValueError, match="list/VLA column 'R'"):
        evaluate_where(
            parse_where_expression("R[0] = 0"), {"R": [np.arange(3), np.arange(1)]}
        )


def test_a_function_can_have_the_name_of_a_column() -> None:
    data = {"any": np.arange(4), "SUM": np.arange(4), "V": np.eye(4)[:, :2]}
    for where, rows in {
        "any > 1": [2, 3],
        "SUM = 1 OR any(V = 1) AND sum(V) > SUM": [0, 1],
        "any(any > 2)": [3],
    }.items():
        mask = evaluate_where(parse_where_expression(where), data)
        assert np.flatnonzero(mask).tolist() == rows


def test_cells_without_values() -> None:
    data = {"ID": np.arange(3), "V": np.zeros((3, 0))}
    for where, count in {
        "any(V = 0)": 0,
        "all(V = 0)": 3,
        "count(V = 0) = 0": 3,
        "sum(V) IS NULL": 3,
    }.items():
        ast = parse_where_expression(where)
        assert evaluate_where(ast, data).sum() == count, where


def test_a_bracket_after_between_and_in(catalog, columns) -> None:
    where = "FLUX BETWEEN IMAGE[0, 1] AND MAGS[2] OR ID IN [3, 4, 5]"
    found = table.read(catalog, columns=["ID"], where=where)["ID"].to_pylist()
    low, high = columns["IMAGE"][:, 0, 1], columns["MAGS"][:, 2]
    expected = (columns["FLUX"] >= low) & (columns["FLUX"] <= high)
    expected[3:6] = True
    assert found == np.flatnonzero(expected).tolist()
