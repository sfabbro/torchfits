"""One rule decides an ASCII-table field's null-ness, on every read path.

FITS 4.0 sec. 7.2.2: ``TNULLn`` is the string that stands for an undefined
field. The native reader and the Python sentinels now apply one rule:

- In an integer (``Iw``) field whose ``TNULLn`` is an integer of the field's
  dtype, the fields holding that integer are null, as in a binary table.
- Under any other ``TNULLn`` a field is null when its text, blanks aside, is
  the ``TNULLn``'s: NaN in a floating-point column, the dtype's minimum in an
  integer one.
- An ASCII field is decimal text: ``TSCALn`` / ``TZEROn`` are a plain linear
  map, never the unsigned conventions of a binary column, and a null field of
  a scaled column is NaN.

Before, CFITSIO decided null-ness by a prefix compare (``TNULLn = '-9'``
nulled ``'-99'``; a ``TNULLn`` was cut to 17 characters), the
Python sentinel by value (a valid ``-99.00`` under ``TNULLn = '-99'`` read as
null), and ``TZERO = 32768`` on an ``I4`` field read as uint16 with its null
fields as 0.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys

import pytest

import torchfits
import torchfits.table as table

NAN = float("nan")


def _card(key, value):
    return f"{key:<8}= {value:>20}".ljust(80).encode()


def _ascii_table(path, tform, fields, tnull=None, extra=()):
    """A one-column (``a``) ASCII table holding *fields* as they are."""
    width = len(fields[0])
    assert all(len(f) == width for f in fields)
    primary = b"".join(
        [_card("SIMPLE", "T"), _card("BITPIX", "8"), _card("NAXIS", "0")]
    )
    cards = [
        _card("XTENSION", "'TABLE   '"),
        _card("BITPIX", "8"),
        _card("NAXIS", "2"),
        _card("NAXIS1", str(width)),
        _card("NAXIS2", str(len(fields))),
        _card("PCOUNT", "0"),
        _card("GCOUNT", "1"),
        _card("TFIELDS", "1"),
        _card("TTYPE1", "'a       '"),
        _card("TBCOL1", "1"),
        _card("TFORM1", f"'{tform}'"),
    ]
    if tnull is not None:
        cards.append(_card("TNULL1", tnull))
    cards.extend(_card(key, value) for key, value in extra)
    header = b"".join(cards) + b"END".ljust(80)
    data = b"".join(field.encode() for field in fields)
    with open(path, "wb") as f:
        f.write((primary + b"END".ljust(80)).ljust(2880, b" "))
        f.write(header.ljust(2880, b" "))
        f.write(data.ljust(2880, b" "))
    return str(path)


def _same(got, want):
    if len(got) != len(want):
        return False
    for g, w in zip(got, want):
        if isinstance(w, float) and math.isnan(w):
            if not (isinstance(g, float) and math.isnan(g)):
                return False
        elif g != w or type(g) is not type(w):
            return False
    return True


def _check(path, read, torch_values, dtype):
    """*read* is what table.read gives (None for a null), *torch_values*
    what read_torch gives, in *dtype*, on every read path."""
    nulls = [i for i, v in enumerate(read) if v is None]
    assert _same(table.read(path, hdu=1)["a"].to_pylist(), read)
    got = table.read_torch(path, hdu=1)["a"]
    assert str(got.dtype) == f"torch.{dtype}"
    assert _same(got.tolist(), torch_values)
    got = torchfits.read(path, hdu=1)["a"]
    assert str(got.dtype) == f"torch.{dtype}"
    assert _same(got.tolist(), torch_values)
    scanned = [
        v
        for batch in table.scan(path, hdu=1, batch_size=2)
        for v in batch["a"].to_pylist()
    ]
    assert _same(scanned, read)
    rows = list(range(len(read)))[::-1]
    assert _same(table.read(path, hdu=1, rows=rows)["a"].to_pylist(), read[::-1])
    assert table.read(path, hdu=1, where="a IS NULL")["a"].to_pylist() == [None] * len(
        nulls
    )
    valid = [v for v in read if v is not None]
    assert _same(table.read(path, hdu=1, where="a IS NOT NULL")["a"].to_pylist(), valid)
    arrow_type = _ARROW_TYPE[dtype]
    assert str(table.schema(path, hdu=1)[0].type) == arrow_type
    assert str(table.read(path, hdu=1).schema[0].type) == arrow_type
    assert str(table.read(path, hdu=1, row_slice=(0, 0)).schema[0].type) == arrow_type


_ARROW_TYPE = {
    "int16": "int16",
    "int32": "int32",
    "int64": "int64",
    "float32": "float",
    "float64": "double",
}


# -- TSCALn / TZEROn on an ASCII field: a plain linear map --------------------

SCALED = {
    # TFORM, TNULLn, fields, cards, table.read, read_torch
    "I4 TZERO 32768": (
        "I4",
        None,
        ["  12", "  -1", "   7"],
        [("TZERO1", "32768")],
        [32780.0, 32767.0, 32775.0],
        [32780.0, 32767.0, 32775.0],
    ),
    "I4 TZERO 32768, TNULL NULL": (
        "I4",
        "'NULL'",
        ["  12", "NULL", "  -1"],
        [("TZERO1", "32768")],
        [32780.0, None, 32767.0],
        [32780.0, NAN, 32767.0],
    ),
    "I4 TZERO 32768, TNULL -1": (
        "I4",
        "'-1'",
        ["  12", "-1  ", "   7"],
        [("TZERO1", "32768")],
        [32780.0, None, 32775.0],
        [32780.0, NAN, 32775.0],
    ),
    "I9 TZERO 2**31, TNULL NULL": (
        "I9",
        "'NULL'",
        ["       12", "NULL     ", "       -1"],
        [("TZERO1", "2147483648")],
        [2147483660.0, None, 2147483647.0],
        [2147483660.0, NAN, 2147483647.0],
    ),
    "I20 TZERO 2**63, TNULL NULL": (
        "I20",
        "'NULL'",
        ["12".rjust(20), "NULL".ljust(20), "-1".rjust(20)],
        [("TZERO1", "9223372036854775808")],
        [2.0**63, None, 2.0**63],
        [2.0**63, NAN, 2.0**63],
    ),
    "I4 TZERO -128, TNULL NULL": (
        "I4",
        "'NULL'",
        ["  12", "NULL", "  -1"],
        [("TZERO1", "-128")],
        [-116.0, None, -129.0],
        [-116.0, NAN, -129.0],
    ),
}


@pytest.mark.parametrize("case", sorted(SCALED))
def test_a_scaled_ascii_field_reads_as_float64(tmp_path, case):
    tform, tnull, fields, cards, read, torch_values = SCALED[case]
    path = _ascii_table(tmp_path / "t.fits", tform, fields, tnull, cards)
    _check(path, read, torch_values, "float64")


# -- a null field is the whole TNULLn, not a prefix of it ---------------------

TEXT = {
    # TFORM, TNULLn, fields, table.read, read_torch, dtype
    "TNULL -9 is no prefix of -99": (
        "I4",
        "'-9'",
        ["  -9", "-99 ", "  12"],
        [None, -99, 12],
        [-9, -99, 12],
        "int16",
    ),
    "blank TNULL nulls only a blank I20 field": (
        "I20",
        "''",
        ["12".rjust(20), " " * 20, "3".rjust(20)],
        [12, None, 3],
        [12, -(2**63), 3],
        "int64",
    ),
    "blank TNULL nulls only a blank D field": (
        "D25.17",
        "''",
        ["1.5".rjust(25), " " * 25, "1.0000000000000000E+00".rjust(25)],
        [1.5, None, 1.0],
        [1.5, NAN, 1.0],
        "float64",
    ),
    "right-justified null word": (
        "I6",
        "'NULL'",
        ["     1", "  NULL", "     3"],
        [1, None, 3],
        [1, -(2**31), 3],
        "int32",
    ),
    "TNULL with leading blanks": (
        "I6",
        "'  N/A'",
        ["     1", "N/A   ", "     3"],
        [1, None, 3],
        [1, -(2**31), 3],
        "int32",
    ),
    "integer TNULL past the field's dtype": (
        "I4",
        "'99999'",
        ["   1", "9999", "   3"],
        [1, 9999, 3],
        [1, 9999, 3],
        "int16",
    ),
}


@pytest.mark.parametrize("case", sorted(TEXT))
def test_a_null_field_is_the_whole_tnull(tmp_path, case):
    tform, tnull, fields, read, torch_values, dtype = TEXT[case]
    path = _ascii_table(tmp_path / "t.fits", tform, fields, tnull)
    _check(path, read, torch_values, dtype)


def test_a_word_that_only_starts_with_the_tnull_is_no_null(tmp_path):
    # 'NA' is neither the TNULLn ('N') nor a number: the read refuses it, as
    # it refuses any other word, instead of taking it for a null field.
    path = _ascii_table(
        tmp_path / "t.fits", "I6", ["     1", "NA    ", "     3"], "'N'"
    )
    with pytest.raises((RuntimeError, ValueError, OSError)):
        table.read_torch(path, hdu=1)
    with pytest.raises((RuntimeError, ValueError, OSError)):
        table.read(path, hdu=1)


# -- a number in an F, E or D field is never a null by value ------------------

FLOAT = {
    "E10.3, TNULL -99": (
        "E10.3",
        "'-99'",
        [" 1.000E+00", "-9.900E+01", "-99       "],
        [1.0, -99.0, None],
        [1.0, -99.0, NAN],
        "float64",
    ),
    "F6.1, TNULL -99": (
        "F6.1",
        "'-99'",
        ["   1.0", " -99.0", "-99   "],
        [1.0, -99.0, None],
        [1.0, -99.0, NAN],
        "float32",
    ),
    "F8.2, TNULL -99": (
        "F8.2",
        "'-99'",
        ["    1.00", "  -99.00", "-99     "],
        [1.0, -99.0, None],
        [1.0, -99.0, NAN],
        "float64",
    ),
    "F8.2, TNULL 7": (
        "F8.2",
        "'7'",
        ["    1.00", "    7.00", "7       "],
        [1.0, 7.0, None],
        [1.0, 7.0, NAN],
        "float64",
    ),
}


@pytest.mark.parametrize("case", sorted(FLOAT))
def test_a_float_field_equal_to_an_integer_tnull_is_valid(tmp_path, case):
    tform, tnull, fields, read, torch_values, dtype = FLOAT[case]
    path = _ascii_table(tmp_path / "t.fits", tform, fields, tnull)
    _check(path, read, torch_values, dtype)
    below = [v for v in read if v is not None and v < 0]
    assert table.read(path, hdu=1, where="a < 0")["a"].to_pylist() == below


# -- the rows come through CFITSIO with TORCHFITS_TABLE_BUFFERED=0 ------------

_READ = """
import sys, torch, torchfits.table as table
torch.save(table.read_torch(sys.argv[1], hdu=1), sys.argv[2])
"""


def test_the_null_rule_holds_with_buffered_reads_off(tmp_path):
    import torch

    path = _ascii_table(
        tmp_path / "t.fits",
        "I20",
        ["-9".rjust(20), "-99".ljust(20), "123456789012".rjust(20)],
        "'-9'",
    )
    dest = tmp_path / "out.pt"
    env = dict(os.environ, TORCHFITS_TABLE_BUFFERED="0")
    subprocess.run(
        [sys.executable, "-c", _READ, path, str(dest)],
        check=True,
        env=env,
        timeout=120,
    )
    off = torch.load(dest)["a"].tolist()
    assert off == [-9, -99, 123456789012]
    assert table.read_torch(path, hdu=1)["a"].tolist() == off
