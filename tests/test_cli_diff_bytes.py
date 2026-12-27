"""``torchfits diff`` looks at the bytes first, and at the values where these
differ. A value can have more than one form."""

from __future__ import annotations

import numpy as np
import pytest

from torchfits.cli.main import main

fits = pytest.importorskip("astropy.io.fits")


@pytest.fixture
def diff(tmp_path, capsys):
    def diff(a, b, *options):
        for name, hdus in (("a", a), ("b", b)):
            fits.HDUList([fits.PrimaryHDU(), hdus]).writeto(tmp_path / f"{name}.fits")
        paths = [str(tmp_path / "a.fits"), str(tmp_path / "b.fits")]
        code = main(["diff", *paths, *options])
        for path in paths:
            (tmp_path / path).unlink()
        lines = capsys.readouterr().err.splitlines()
        assert code == (1 if lines else 0)
        return lines

    return diff


@pytest.mark.parametrize("dtype", ["u1", "i2", "u2", "i4", "u4", "i8", "f4", "f8"])
def test_pixels_that_differ_are_counted(diff, dtype):
    a = np.arange(600).reshape(20, 30).astype(dtype)
    b = a.copy()
    assert diff(fits.ImageHDU(a), fits.ImageHDU(b)) == []
    b[3, 4:9] += 1
    lines = diff(fits.ImageHDU(a), fits.ImageHDU(b))
    assert lines == ["HDU 1 image data: 5 of 600 pixels differ"]


def test_pixels_with_other_bytes_can_be_the_same(diff):
    a = np.zeros((20, 30), dtype="f4")
    a[0, :9] = np.nan
    b = a.copy()
    b[0, :9] = -np.nan
    b[1] = -0.0
    assert a.tobytes() != b.tobytes()
    assert diff(fits.ImageHDU(a), fits.ImageHDU(b)) == []
    packed = [fits.CompImageHDU(a, compression_type=t) for t in ("GZIP_1", "GZIP_2")]
    ignored = "ZCMPTYPE,ZNAME*,ZVAL*,TFORM*,PCOUNT,NAXIS1"
    assert diff(*packed, "--ignore-keyword", ignored) == []


def test_a_tolerance_is_for_real_numbers(diff):
    a = np.full((4, 5), 100.0, dtype="f4")
    b = a.copy()
    b[0] = 100.5
    b[1, 1] = np.inf
    pair = fits.ImageHDU(a), fits.ImageHDU(b)
    assert diff(*pair, "--rtol", "0.01") == ["HDU 1 image data: 1 of 20 pixels differ"]
    assert diff(*pair, "--atol", "0.1") == ["HDU 1 image data: 6 of 20 pixels differ"]


def _table(**changes):
    n = 50
    columns = {
        "I": np.arange(n, dtype="i4"),
        "F": np.where(np.arange(n) % 9 == 0, np.nan, 1.5).astype("f4"),
        "S": np.array([f"star{i}" for i in range(n)]),
        "L": np.arange(n) % 2 == 0,
        "V": np.ones((n, 3)),
    }
    for name, rows in changes.items():
        for row in rows:
            column = columns[name]
            column[row] = {"S": "x", "L": not np.all(column[row])}.get(name, 7)
    ragged = np.empty(n, dtype=object)
    for i in range(n):
        ragged[i] = np.arange(i % 3, dtype="i2")
    formats = {"I": "J", "F": "E", "S": "8A", "L": "L", "V": "3D"}
    all_columns = [
        fits.Column(name=name, array=array, format=formats[name])
        for name, array in columns.items()
    ]
    all_columns.append(fits.Column(name="P", array=ragged, format="PI()"))
    return fits.BinTableHDU.from_columns(all_columns)


def test_rows_that_differ_are_counted_in_each_column(diff):
    assert diff(_table(), _table()) == []
    changes = {"I": [3, 8], "F": [0, 1, 2], "S": [7], "L": [1, 2, 3, 4], "V": [9]}
    lines = diff(_table(), _table(**changes))
    assert lines == [
        f"HDU 1 table column {name!r}: {len(rows)} of 50 rows differ"
        for name, rows in changes.items()
    ]
    assert diff(_table(), _table(I=[3]), "--ignore-fields", "I") == []


def test_a_card_that_changes_the_meaning_counts(diff):
    b = _table()
    b.header["TZERO1"] = 5
    assert diff(_table(), b)[1:] == ["HDU 1 table column 'I' type: int32 vs double"]
