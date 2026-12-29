"""ASCII-table columns read the same whichever way their rows are read.

The native reader reads an ASCII table's row span at once and converts each
field with CFITSIO's own converters (64-bit integer fields are parsed exactly,
where CFITSIO rounds them past 2**53). The rows come from one ``pread`` on a
local file, and natively (``fits_read_tblbytes``) with
``TORCHFITS_TABLE_BUFFERED=0`` or for a gzipped file. Both must give the same
values, dtypes and errors for every TFORM an ASCII table may carry.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import torchfits

_BLOCK = 2880


def _card(key: str, value: object) -> bytes:
    if isinstance(value, bool):
        text = "T" if value else "F"
    elif isinstance(value, str):
        text = f"'{value:<8}'"
    else:
        text = str(value)
    return f"{key:<8}= {text:>20}".ljust(80).encode()


def _pad(data: bytes, fill: bytes = b"\0") -> bytes:
    return data + fill * (-len(data) % _BLOCK)


_PRIMARY = _pad(
    b"".join(
        [_card("SIMPLE", True), _card("BITPIX", 8), _card("NAXIS", 0), b"END".ljust(80)]
    ),
    b" ",
)


def _row(columns: list[tuple], fields: list[str | bytes]) -> bytes:
    """One record: numbers right-justified, strings left-justified."""
    out = b""
    for (_, tform, width), field in zip(columns, fields, strict=True):
        field = field.encode() if isinstance(field, str) else field
        assert len(field) <= width
        out += field.ljust(width) if tform.startswith("A") else field.rjust(width)
    return out


def _ascii_file(path: Path, columns: list[tuple], rows: list, extra=()) -> str:
    """columns: (name, tform, width); rows: each a list of field texts."""
    naxis1 = sum(width for _, _, width in columns)
    rows = [_row(columns, fields) for fields in rows]
    cards = [
        _card("XTENSION", "TABLE"),
        _card("BITPIX", 8),
        _card("NAXIS", 2),
        _card("NAXIS1", naxis1),
        _card("NAXIS2", len(rows)),
        _card("PCOUNT", 0),
        _card("GCOUNT", 1),
        _card("TFIELDS", len(columns)),
    ]
    tbcol = 1
    for i, (name, tform, width) in enumerate(columns, 1):
        cards += [
            _card(f"TTYPE{i}", name),
            _card(f"TFORM{i}", tform),
            _card(f"TBCOL{i}", tbcol),
        ]
        tbcol += width
    cards += [_card(k, v) for k, v in extra]
    header = _pad(b"".join(cards) + b"END".ljust(80), b" ")
    assert all(len(r) == naxis1 for r in rows)
    path.write_bytes(_PRIMARY + header + _pad(b"".join(rows), b" "))
    return str(path)


_OLD_PATH = """
import sys, torch, torchfits
kw = eval(sys.argv[3])
try:
    out = {k: v for k, v in torchfits.table.read_torch(sys.argv[1], hdu=1, **kw).items()}
except Exception as exc:
    out = {"__error__": type(exc).__name__}
torch.save(out, sys.argv[2])
"""


def _old_path(path: str, tmp_path: Path, **kw) -> dict:
    """The same read with the rows read through CFITSIO."""
    dest = tmp_path / "old.pt"
    env = dict(os.environ, TORCHFITS_TABLE_BUFFERED="0")
    subprocess.run(
        [sys.executable, "-c", _OLD_PATH, path, str(dest), repr(kw)],
        check=True,
        env=env,
        timeout=120,
    )
    return torch.load(dest)


def _same(path: str, tmp_path: Path, **kw) -> dict:
    old = _old_path(path, tmp_path, **kw)
    new = torchfits.table.read_torch(path, hdu=1, **kw)
    assert set(new) == set(old)
    for name, value in old.items():
        assert new[name].dtype == value.dtype, name
        assert torch.equal(new[name], value), name
    return new


def test_every_ascii_number_format_reads_as_fits_read_col_reads_it(tmp_path):
    columns = [
        ("SHORT", "I4", 4),  # TSHORT (width <= 4)
        ("LONG", "I8", 8),  # TLONG
        ("F", "F8.3", 8),  # TFLOAT, explicit and implied decimals
        ("FD", "F12.4", 12),  # TDOUBLE (F wider than 7)
        ("E", "E10.3", 10),  # with exponents: float64
        ("D", "D14.6", 14),  # TDOUBLE with D exponents
        ("NAME", "A6", 6),
    ]
    rows = [
        ["12", "-42", "1.500", "12345678", "1.25E+02", "1.000000D+03", "label1"],
        ["-  3", "-  12345", "42", "-1.5", "-2.5E-1", "-3.5D-2", "label2"],
        ["", "0", "0", "0", "0", "0", ""],
        [
            "9999",
            "99999999",
            "-999.999",
            "-9999999.999",
            "9.999E+30",
            "-9.99999D+99",
            "zzzzzz",
        ],
        ["+7", "+123", "+.25", "+.0001", "+1E1", "+1D1", "ab cd"],
        ["1", "2", "1500", "5", "125", "1", "x"],  # implied decimals
    ]
    path = _ascii_file(tmp_path / "formats.fits", columns, rows)
    new = _same(path, tmp_path)
    assert new["SHORT"].dtype == torch.int16 and new["LONG"].dtype == torch.int32
    assert new["SHORT"].tolist()[:3] == [12, -3, 0]
    # A field without a decimal point takes the TFORM's implied decimals.
    assert new["FD"][0].item() == pytest.approx(1234.5678)
    assert new["F"][5].item() == pytest.approx(1.5)
    assert new["E"][5].item() == 0.125 and new["E"].dtype == torch.float64


def test_scaled_and_windowed_ascii_reads_match(tmp_path):
    columns = [("N", "I6", 6), ("X", "F10.2", 10)]
    rows = [[f"{i}", f"{i * 0.25:.2f}"] for i in range(-50, 250)]
    path = _ascii_file(
        tmp_path / "scaled.fits",
        columns,
        rows,
        extra=[("TSCAL1", 0.5), ("TZERO1", 100.0)],
    )
    _same(path, tmp_path)
    _same(path, tmp_path, start_row=37, num_rows=101)
    _same(path, tmp_path, columns=["X"], where="X > 10")


def test_columns_with_and_without_tnull_match(tmp_path):
    """Columns with a TNULLn and without one read alike either way."""
    columns = [("S", "A5", 5), ("T", "A5", 5), ("N", "I3", 3), ("M", "I5", 5)]
    rows = [
        [b"ab\0cd", "NULL", "1", "10"],
        ["  x", "NULL", "2", "-20"],
        ["", "abc", "3", "30"],
        ["hello", "world", "4", "0"],
    ]
    path = _ascii_file(
        tmp_path / "strings.fits",
        columns,
        rows,
        extra=[("TNULL2", "NULL"), ("TNULL4", "-999")],
    )
    new = _same(path, tmp_path)
    assert bytes(new["S"][0].tolist()) == b"ab   "  # up to the NUL, then blanks
    assert new["N"].tolist() == [1, 2, 3, 4]
    assert new["M"].tolist() == [10, -20, 30, 0]


def test_a_table_larger_than_one_chunk_matches(tmp_path):
    """Past 8 MiB of rows the span is read and converted in chunks."""
    n = 330_000
    rows = [[f"{i}", f"{(i % 997) * 0.5:.1f}", f"{i % 7}"] for i in range(n)]
    path = _ascii_file(
        tmp_path / "big.fits",
        [("I", "I9", 9), ("F", "F12.1", 12), ("J", "I9", 9)],
        rows,
    )
    new = _same(path, tmp_path)
    assert new["I"].tolist() == list(range(n))


def test_a_malformed_ascii_number_raises_on_both_paths(tmp_path):
    path = _ascii_file(tmp_path / "bad.fits", [("N", "I4", 4)], [["12"], ["1x34"]])
    old = _old_path(path, tmp_path)
    assert "__error__" in old
    with pytest.raises((RuntimeError, OSError, ValueError)):
        torchfits.table.read_torch(path, hdu=1)


def test_a_gzipped_ascii_table_matches(tmp_path):
    """No raw descriptor: the rows come through fits_read_tblbytes."""
    import gzip

    columns = [("N", "I6", 6), ("X", "E12.5", 12), ("S", "A4", 4)]
    rows = [[f"{i}", f"{i / 7:.5E}", f"s{i % 100}"] for i in range(2000)]
    plain = _ascii_file(tmp_path / "plain.fits", columns, rows)
    packed = tmp_path / "packed.fits.gz"
    packed.write_bytes(gzip.compress(Path(plain).read_bytes()))
    new = _same(str(packed), tmp_path, start_row=11, num_rows=1500)
    assert new["N"].tolist() == list(range(10, 1510))


def test_wide_ascii_integers_read_as_int64_on_both_paths(tmp_path):
    # I10 holds 2147483648: it was typed int32, the row path raised "unknown
    # error status" (CFITSIO's internal -11) and fits_read_col an overflow.
    columns = [("N", "I10", 10), ("W", "I20", 20)]
    rows = [["2147483648", "-999999999999"], ["-999999999", "7"]]
    path = _ascii_file(tmp_path / "wide.fits", columns, rows)
    new = _same(path, tmp_path)
    assert new["N"].dtype == torch.int64
    assert new["N"].tolist() == [2147483648, -999999999]
    assert new["W"].tolist() == [-999999999999, 7]


def test_an_ascii_integer_past_int64_names_the_overflow(tmp_path):
    columns = [("N", "I20", 20)]
    path = _ascii_file(tmp_path / "ovf.fits", columns, [["99999999999999999999"]])
    assert _old_path(path, tmp_path) == {"__error__": "RuntimeError"}
    with pytest.raises(RuntimeError, match="datatype conversion overflow"):
        torchfits.table.read_torch(path, hdu=1)


def test_ascii_schema_types_agree_with_the_read(tmp_path):
    # I6 (40000) and E15.7 were described as int16 and float32 by schema and
    # by an empty read, while read returned int32 and float64.
    columns = [
        ("I4", "I4", 4),
        ("I6", "I6", 6),
        ("I10", "I10", 10),
        ("E10", "E10.3", 10),
        ("E15", "E15.7", 15),
        ("D25", "D25.17", 25),
    ]
    rows = [["1", "40000", "2147483648", "2.5", "1.5", "7.5"]]
    path = _ascii_file(tmp_path / "types.fits", columns, rows)
    want = {
        "I4": "int16",
        "I6": "int32",
        "I10": "int64",
        "E10": "double",
        "E15": "double",
        "D25": "double",
    }
    for schema in (
        torchfits.table.schema(path, hdu=1),
        torchfits.table.read(path, hdu=1, row_slice=(0, 0)).schema,
        torchfits.table.read(path, hdu=1).schema,
    ):
        assert {f.name: str(f.type) for f in schema} == want
    assert torchfits.table.read(path, hdu=1)["I6"].to_pylist() == [40000]


def test_ascii_integers_with_tzero_32768_are_not_read_as_uint16(tmp_path):
    # TZERO = 32768 is the unsigned convention of a binary 1I column only. On
    # an ASCII Iw field the Arrow reader took it as one and cast the scaled
    # values to uint16: 1000000 read back as 16960 and -7232 as 58304.
    columns = [("X", "I10", 10), ("Y", "I6", 6)]
    rows = [["967232", "0"], ["-40000", "1"], ["0", "-32768"]]
    path = _ascii_file(
        tmp_path / "tzero.fits",
        columns,
        rows,
        extra=[("TZERO1", 32768), ("TZERO2", 32768)],
    )
    want = {"X": [1000000.0, -7232.0, 32768.0], "Y": [32768.0, 32769.0, 0.0]}
    got = torchfits.table.read_torch(path, hdu=1)
    assert {k: v.tolist() for k, v in got.items()} == want
    table = torchfits.table.read(path, hdu=1)
    assert {f.name: str(f.type) for f in table.schema} == {"X": "double", "Y": "double"}
    assert table.to_pydict() == want
    assert torchfits.table.read(path, hdu=1, row_slice=(1, 2)).to_pydict() == {
        "X": [-7232.0],
        "Y": [32769.0],
    }
    assert torchfits.table.read(path, hdu=1, columns=["X"]).to_pydict() == {
        "X": want["X"]
    }
    assert torchfits.table.read(path, hdu=1, where="Y > 30000").to_pydict() == {
        "X": [1000000.0, -7232.0],
        "Y": [32768.0, 32769.0],
    }


def test_ascii_tnull_next_to_tzero_32768_nulls_only_its_own_cells(tmp_path):
    # The Arrow reader took TNULL1 = '40000' on an I10 field with TZERO = 32768
    # for a "legacy decoded" unsigned TNULL: the cell that decodes to 40000
    # (stored 7232) read as null too, and a where filter dropped it.
    path = _ascii_file(
        tmp_path / "tnull.fits",
        [("X", "I10", 10)],
        [["40000"], ["7232"], ["1"]],
        extra=[("TZERO1", 32768), ("TNULL1", "40000")],
    )
    got = torchfits.table.read_torch(path, hdu=1)["X"]
    assert got.isnan().tolist() == [True, False, False]
    assert got[1:].tolist() == [40000.0, 32769.0]
    assert torchfits.table.read(path, hdu=1).to_pydict() == {
        "X": [None, 40000.0, 32769.0]
    }
    assert torchfits.table.read(path, hdu=1, where="X > 0").to_pydict() == {
        "X": [40000.0, 32769.0]
    }
