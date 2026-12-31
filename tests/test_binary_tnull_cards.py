"""Every binary-table writer writes a ``TNULLn`` as an integer card.

A binary table's ``TNULLn`` is an integer, the stored value of an integer
column's null (FITS 4.0 sec. 7.3.2); CFITSIO and astropy take no other card
for a null. The rule for the ``TNULLn`` a header given to a binary-table
writer (``table.write``, ``torchfits.write``, ``table.writer``, an
``HDUList``'s tables, ``insert_hdu``, ``replace_hdu``) keeps for a written
integer column:

- an integer stays;
- an integer's text (``'-5'``) or an integral float (``-5.0``) is written
  as the integer;
- the null string of an ASCII table's header (``XTENSION = 'TABLE'``:
  ``'NULL'``, ``'*'``) over a signed integer column the header does not
  scale is written as the value ``read_torch`` reads the null fields as (the
  dtype's minimum), when the column holds it;
- any other card goes.

Before (1.4.0 too), a text card was written as text, which torchfits read
as its integer and CFITSIO and astropy as no null, and an ASCII table read
with ``read_torch`` and written to a binary table under its own header lost
its nulls: its null fields read back as numbers (-2147483648).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import torchfits
import torchfits.table as table

fits = pytest.importorskip("astropy.io.fits")
Table = pytest.importorskip("astropy.table").Table


def _card(key, value):
    return f"{key:<8}= {value:>20}".ljust(80).encode()


def _ascii_table(path, columns, rows):
    """An ASCII table of *columns* ``(name, tform, width, tnull, extra)``
    holding the fields *rows* as they are."""
    primary = b"".join(
        [_card("SIMPLE", "T"), _card("BITPIX", "8"), _card("NAXIS", "0")]
    )
    cards = [
        _card("XTENSION", "'TABLE   '"),
        _card("BITPIX", "8"),
        _card("NAXIS", "2"),
        _card("NAXIS1", str(sum(c[2] for c in columns))),
        _card("NAXIS2", str(len(rows))),
        _card("PCOUNT", "0"),
        _card("GCOUNT", "1"),
        _card("TFIELDS", str(len(columns))),
    ]
    start = 1
    for n, (name, tform, width, tnull, extra) in enumerate(columns, 1):
        cards += [
            _card(f"TTYPE{n}", f"'{name}'"),
            _card(f"TBCOL{n}", str(start)),
            _card(f"TFORM{n}", f"'{tform}'"),
        ]
        if tnull is not None:
            cards.append(_card(f"TNULL{n}", tnull))
        cards += [_card(f"{key}{n}", value) for key, value in extra]
        start += width
    for row in rows:
        assert [len(f) for f in row] == [c[2] for c in columns]
    header = b"".join(cards) + b"END".ljust(80)
    data = b"".join(f.encode() for row in rows for f in row)
    with open(path, "wb") as f:
        for unit in (primary + b"END".ljust(80), header, data):
            # Each unit fills whole 2880-byte blocks.
            f.write(unit + b" " * (-len(unit) % 2880))
    return str(path)


# (column, null field, the binary TNULLn its nulls are written under): the
# valid fields are 1 and 3 (1.5 and 2.5 in F8.2), and each table's second
# row is null.
COLUMNS = [
    (("i", "I6", 6, "'NULL'", ()), "NULL  ", -(2**31)),
    (("h", "I4", 4, "'*'", ()), "*   ", -(2**15)),
    (("w", "I12", 12, "'NULL'", ()), "NULL        ", -(2**63)),
    (("v", "I6", 6, "-99", ()), "-99   ", -99),
    (("t", "I6", 6, "'-7'", ()), "-7    ", -7),
    (
        ("u", "I6", 6, "'NULL'", (("TSCAL", "1.0"), ("TZERO", "0"))),
        "NULL  ",
        -(2**31),
    ),
    (("f", "F8.2", 8, "'NULL'", ()), "NULL    ", None),
    (("s", "I6", 6, "'NULL'", (("TSCAL", "2.0"),)), "NULL  ", None),
]


def _ascii_source(tmp_path):
    def field(column, value):
        name, tform, width = column[:3]
        if tform.startswith("F"):
            return f"{value + 0.5:{width}.2f}"
        return f"{value:{width}d}"

    columns = [c for c, _, _ in COLUMNS]
    rows = [
        [field(c, 1) for c in columns],
        [null for _, null, _ in COLUMNS],
        [field(c, 3) for c in columns],
    ]
    return _ascii_table(tmp_path / "src.fits", columns, rows)


def _write(writer, path, data, header):
    if writer == "table.write":
        table.write(path, data, header=header)
    elif writer == "torchfits.write":
        torchfits.write(path, data, header=header)
    elif writer == "table.writer":
        with table.writer(path, header=header) as w:
            w.write(data)
    elif writer == "insert_hdu":
        torchfits.write(path, np.zeros(2, dtype=np.float32))
        torchfits.insert_hdu(path, data, index=1, header=header)
    else:
        table.write(path, {"x": np.arange(3)})
        torchfits.replace_hdu(path, 1, data, header=header)


WRITERS = [
    "table.write",
    "torchfits.write",
    "table.writer",
    "insert_hdu",
    "replace_hdu",
]


def _same(got, expected):
    return len(got) == len(expected) and all(
        (
            isinstance(a, float)
            and isinstance(b, float)
            and math.isnan(a)
            and math.isnan(b)
        )
        or a == b
        for a, b in zip(got, expected)
    )


def _check_nulls_kept(path):
    hdr = fits.getheader(path, 1)
    values = table.read(path, hdu=1).to_pydict()
    masked = Table.read(path, hdu=1)
    for (column, _, tnull), n in zip(COLUMNS, range(1, len(COLUMNS) + 1)):
        name = column[0]
        if tnull is None:
            # A floating-point column: its null is NaN, and it has no TNULLn.
            assert f"TNULL{n}" not in hdr, name
            assert math.isnan(values[name][1]), name
            continue
        assert hdr[f"TNULL{n}"] == tnull, name
        assert type(hdr[f"TNULL{n}"]) is int, name
        assert values[name] == [1, None, 3], name
        # astropy (and CFITSIO) take the card for the column's null too.
        assert list(masked[name].mask) == [False, True, False], name


@pytest.mark.parametrize("writer", WRITERS)
def test_an_ascii_tables_null_string_is_written_as_the_binary_null(tmp_path, writer):
    src = _ascii_source(tmp_path)
    out = str(tmp_path / "out.fits")
    _write(
        writer,
        out,
        table.read_torch(src, hdu=1),
        torchfits.read_header(src, hdu=1),
    )
    assert fits.getheader(out, 1)["XTENSION"] == "BINTABLE"
    _check_nulls_kept(out)


def test_an_hdu_list_round_trip_of_an_ascii_table_keeps_its_nulls(tmp_path):
    src = _ascii_source(tmp_path)
    out = str(tmp_path / "out.fits")
    hdul = torchfits.HDUList.fromfile(src)
    hdul.write(out)
    with open(src, "rb") as old, open(out, "rb") as new:
        assert new.read() == old.read()
    # A part of the table is a new one.
    torchfits.HDUList([hdul[0], hdul[1].head(3)]).write(out, overwrite=True)
    _check_nulls_kept(out)


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("value", ["-5", " -5 ", -5.0])
def test_a_tnull_given_as_an_integers_text_or_float_is_the_integer(
    tmp_path, writer, value
):
    out = str(tmp_path / "out.fits")
    _write(writer, out, {"a": np.array([1, -5, 3], np.int32)}, {"TNULL1": value})
    hdr = fits.getheader(out, 1)
    assert hdr["TNULL1"] == -5 and type(hdr["TNULL1"]) is int
    assert table.read(out, hdu=1).column("a").to_pylist() == [1, None, 3]
    assert list(Table.read(out, hdu=1)["a"].mask) == [False, True, False]


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("value", ["NULL", "*", 2.5, True])
def test_a_tnull_that_names_no_integer_is_dropped(tmp_path, writer, value):
    out = str(tmp_path / "out.fits")
    data = {"a": np.array([1, -(2**31), -5], np.int32)}
    _write(writer, out, data, {"TNULL1": value})
    assert "TNULL1" not in fits.getheader(out, 1)
    assert table.read(out, hdu=1).column("a").to_pylist() == [1, -(2**31), -5]


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("dtype", ["int16", "uint16", "int8", "uint8"])
def test_an_ascii_null_string_goes_over_a_column_that_cannot_hold_its_null(
    tmp_path, writer, dtype
):
    # read_torch reads an I6 field's nulls as -2147483648: none of these
    # columns holds that value, so they have no null.
    header = {"XTENSION": "TABLE", "TFORM1": "I6", "TNULL1": "NULL"}
    out = str(tmp_path / "out.fits")
    _write(writer, out, {"a": np.array([1, 2, 3], dtype=dtype)}, header)
    assert "TNULL1" not in fits.getheader(out, 1)
    assert table.read(out, hdu=1).column("a").to_pylist() == [1, 2, 3]


@pytest.mark.parametrize("writer", WRITERS)
def test_an_ascii_null_string_without_a_tform_is_the_columns_minimum(tmp_path, writer):
    header = {"XTENSION": "TABLE", "TNULL1": "NULL"}
    out = str(tmp_path / "out.fits")
    data = {"a": torch.tensor([1, -(2**15), 3], dtype=torch.int16)}
    _write(writer, out, data, header)
    assert fits.getheader(out, 1)["TNULL1"] == -(2**15)
    assert table.read(out, hdu=1).column("a").to_pylist() == [1, None, 3]


@pytest.mark.parametrize("reader", ["read_torch", "read"])
def test_an_ascii_write_keeps_the_null_strings(tmp_path, reader):
    # An ASCII table's TNULLn is text. The scaled integer column 's' reads
    # as floats and is written as a float field under its 'NULL', which no
    # float value can be (the write was refused: "has no TNULLn"). astropy
    # 8.0 reads no ASCII table with a TNULLn on an integer column.
    src = _ascii_source(tmp_path)
    out = str(tmp_path / "out.fits")
    table.write(
        out,
        getattr(table, reader)(src, hdu=1),
        header=torchfits.read_header(src, hdu=1),
        table_type="ascii",
    )
    hdr = fits.getheader(out, 1)
    assert hdr["XTENSION"] == "TABLE"
    assert [hdr[f"TNULL{n}"] for n in (1, 2, 3, 6, 7, 8)] == ["NULL", "*", "NULL"] + [
        "NULL"
    ] * 3
    assert table.read(out, hdu=1).to_pydict() == {
        **{c[0][0]: [1, None, 3] for c in COLUMNS[:6]},
        "f": [1.5, None, 3.5],
        "s": [2.0, None, 6.0],
    }
