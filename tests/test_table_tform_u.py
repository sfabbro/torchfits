"""TFORM 'U' (CFITSIO's unsigned 16-bit code) reads as uint16 on every path."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pytest
import torch

import torchfits
import torchfits._C as cpp
from test_table_tform_v import _BLOCK, _card, _header

U_VALUES = [1, 40000, 7, 65535, 32768]
I_VALUES = [2, -3, 4, 5, -6]


def _u_table(path: Path, tform: str = "1U", sibling: str = "1I", cards=()) -> str:
    repeat = int(tform[:-1])
    n = len(U_VALUES)
    if sibling == "1I":
        sibling_dtype, sibling_cells = ">i2", I_VALUES
    else:
        sibling_dtype, sibling_cells = "u1", [1, 2, 3, 4, 255]
    rows = np.zeros(n, dtype=[("U", ">u2", (repeat,)), ("S", sibling_dtype)])
    rows["U"] = [[u] * repeat for u in U_VALUES]
    rows["S"] = sibling_cells
    primary = _header([_card("SIMPLE", True), _card("BITPIX", 8), _card("NAXIS", 0)])
    extension = _header(
        [
            _card("XTENSION", "BINTABLE"),
            _card("BITPIX", 8),
            _card("NAXIS", 2),
            _card("NAXIS1", rows.itemsize),
            _card("NAXIS2", n),
            _card("PCOUNT", 0),
            _card("GCOUNT", 1),
            _card("TFIELDS", 2),
            _card("TTYPE1", "U"),
            _card("TFORM1", tform),
            _card("TTYPE2", "S"),
            _card("TFORM2", sibling),
            *cards,
        ]
    )
    data = rows.tobytes()
    path.write_bytes(primary + extension + data + b"\0" * (-len(data) % _BLOCK))
    return str(path)


@pytest.mark.parametrize("tform", ["1U", "2U"])
def test_u_cells_read_as_uint16(tmp_path, tform):
    path = _u_table(tmp_path / "u.fits", tform)
    want = U_VALUES if tform == "1U" else [[u, u] for u in U_VALUES]
    arrow_type = pa.uint16() if tform == "1U" else pa.list_(pa.uint16(), 2)
    assert torchfits.table.schema(path, hdu=1).field("U").type == arrow_type
    got = torchfits.table.read(path, hdu=1)["U"]
    assert got.type == arrow_type and got.to_pylist() == want
    batches = list(torchfits.table.scan(path, hdu=1, batch_size=2))
    assert [v for b in batches for v in b["U"].to_pylist()] == want
    for tensor in (
        torchfits.table.read_torch(path, hdu=1, mmap=True)["U"],
        torchfits.table.read_torch(path, hdu=1, mmap=False)["U"],
        torchfits.read(path, hdu=1)["U"],
        cpp.read_fits_table(path, 1)["U"],
    ):
        assert tensor.dtype == torch.uint16
        assert tensor.tolist() == want


@pytest.mark.parametrize(
    ("op", "literal", "predicate"),
    [
        (">", 5, lambda u: u > 5),
        ("<", 32768, lambda u: u < 32768),
        ("==", 40000, lambda u: u == 40000),
        ("!=", 65535, lambda u: u != 65535),
        ("==", -1, lambda u: False),
        (">=", -5, lambda u: True),
    ],
)
def test_where_compares_u_cells_as_unsigned(tmp_path, op, literal, predicate):
    path = _u_table(tmp_path / "u.fits")
    want = [u for u in U_VALUES if predicate(u)]
    for filters in ([("U", op, literal)], [("S", ">", -100), ("U", op, literal)]):
        got = cpp.read_fits_table_filtered(path, 1, ["U"], filters)["U"]
        assert got.tolist() == want
    where = f"U {op} {literal}"
    assert torchfits.table.read(path, hdu=1, where=where)["U"].to_pylist() == want
    for mmap in (True, False):
        got = torchfits.table.read_torch(path, hdu=1, mmap=mmap, where=where)["U"]
        assert got.tolist() == want


def test_u_cells_read_beside_a_cfitsio_column(tmp_path):
    path = _u_table(tmp_path / "u.fits", sibling="8X")
    for got in (
        cpp.read_fits_table(path, 1)["U"],
        torchfits.table.read_torch(path, hdu=1, mmap=False)["U"],
    ):
        assert got.dtype == torch.uint16
        assert got.tolist() == U_VALUES
    batches = list(torchfits.table.scan(path, hdu=1, batch_size=2))
    assert [v for b in batches for v in b["U"].to_pylist()] == U_VALUES


_BUFFERED_OFF = """
import sys, torchfits._C as cpp
got = cpp.read_fits_table_rows(sys.argv[1], 1, ["U"], 2, 3, False)["U"]
print(got.dtype, got.tolist())
"""


def test_u_cells_read_with_buffered_reads_off(tmp_path):
    path = _u_table(tmp_path / "u.fits")
    env = dict(os.environ, TORCHFITS_TABLE_BUFFERED="0")
    out = subprocess.run(
        [sys.executable, "-c", _BUFFERED_OFF, path],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout
    assert out.strip() == f"torch.uint16 {U_VALUES[1:4]}"


def test_u_column_under_the_tzero_convention_keeps_its_values(tmp_path):
    # TZERO = 32768 on a 'U' column reads as on 'I': signed storage plus
    # the offset (the uint16 cell with its sign bit flipped).
    path = _u_table(tmp_path / "u.fits", cards=[_card("TZERO1", 32768)])
    want = [u ^ 0x8000 for u in U_VALUES]
    for mmap in (True, False):
        got = torchfits.table.read_torch(path, hdu=1, mmap=mmap)["U"]
        assert got.dtype == torch.uint16 and got.tolist() == want
    got = torchfits.table.read_torch(path, hdu=1, where="U > 32768")["U"]
    assert got.tolist() == [u for u in want if u > 32768]


@pytest.mark.parametrize(
    ("code", "dtype", "offset"),
    [
        ("S", np.int8, 0),
        ("S", np.int8, -128),
        ("U", np.uint16, 0),
        ("U", np.int16, 32768),
        ("V", np.uint32, 0),
        ("V", np.uint32, 1 << 31),
    ],
)
def test_edits_write_the_values_a_read_returns(tmp_path, code, dtype, offset):
    width = np.dtype(dtype).itemsize
    primary = _header([_card("SIMPLE", True), _card("BITPIX", 8), _card("NAXIS", 0)])
    cards = [
        _card("XTENSION", "BINTABLE"),
        _card("BITPIX", 8),
        _card("NAXIS", 2),
        _card("NAXIS1", width),
        _card("NAXIS2", 5),
        _card("PCOUNT", 0),
        _card("GCOUNT", 1),
        _card("TFIELDS", 1),
        _card("TTYPE1", "C"),
        _card("TFORM1", "1" + code),
    ]
    if offset:
        cards.append(_card("TZERO1", offset))
    data = bytes(range(5 * width))
    path = str(tmp_path / "t.fits")
    Path(path).write_bytes(primary + _header(cards) + data.ljust(_BLOCK, b"\0"))

    def read():
        return torchfits.table.read_torch(path)["C"].numpy()

    want = read()
    if not offset:
        assert want.dtype == dtype
    low, high = np.iinfo(dtype).min + offset, np.iinfo(dtype).max + offset
    new = np.array([high, low, low + 3], dtype=want.dtype)
    for mmap in True, "auto", False:
        new = new[::-1].copy()
        torchfits.table.update_rows(path, {"C": new}, slice(1, 4), mmap=mmap)
        want[1:4] = new
        assert read().tolist() == want.tolist()
    torchfits.table.append_rows(path, {"C": new})
    torchfits.table.insert_rows(path, {"C": new}, row=0)
    assert read().tolist() == [*new, *want, *new]
    assert torchfits.read_header(path, 1)["TFORM1"].strip() == "1" + code
