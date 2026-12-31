"""``where=`` with one value of a cell that has several, as in ``MAGS[2] < 20``."""

from __future__ import annotations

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
}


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


def test_a_bracket_after_between_and_in(catalog, columns) -> None:
    where = "FLUX BETWEEN IMAGE[0, 1] AND MAGS[2] OR ID IN [3, 4, 5]"
    found = table.read(catalog, columns=["ID"], where=where)["ID"].to_pylist()
    low, high = columns["IMAGE"][:, 0, 1], columns["MAGS"][:, 2]
    expected = (columns["FLUX"] >= low) & (columns["FLUX"] <= high)
    expected[3:6] = True
    assert found == np.flatnonzero(expected).tolist()
