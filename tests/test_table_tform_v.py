"""TFORM 'V' (CFITSIO's unsigned 32-bit code) on every native table read.

A '1V' column reads as uint32 (test_hostile_table_geometry). The other
native paths must agree: the filtered scan compares the cells as unsigned,
the non-mmap read gathers them like any 4-byte column, also beside columns
of other kinds and when the rows come through rawlight.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

import torchfits
import torchfits._C as cpp

_BLOCK = 2880


def _card(key: str, value: object) -> bytes:
    if isinstance(value, bool):
        text = "T" if value else "F"
    elif isinstance(value, str):
        text = f"'{value:<8}'"
    else:
        text = str(value)
    return f"{key:<8}= {text:>20}".ljust(80).encode()


def _header(cards: list[bytes]) -> bytes:
    data = b"".join(cards) + b"END".ljust(80)
    return data + b" " * (-len(data) % _BLOCK)


V_VALUES = [1, 3_000_000_000, 7, 4_294_967_295, 2_147_483_648]
I_VALUES = [2, -3, 4, 5, -6]


def _v_table(path: Path) -> str:
    primary = _header([_card("SIMPLE", True), _card("BITPIX", 8), _card("NAXIS", 0)])
    extension = _header(
        [
            _card("XTENSION", "BINTABLE"),
            _card("BITPIX", 8),
            _card("NAXIS", 2),
            _card("NAXIS1", 6),
            _card("NAXIS2", len(V_VALUES)),
            _card("PCOUNT", 0),
            _card("GCOUNT", 1),
            _card("TFIELDS", 2),
            _card("TTYPE1", "V"),
            _card("TFORM1", "1V"),
            _card("TTYPE2", "I"),
            _card("TFORM2", "1I"),
        ]
    )
    rows = np.zeros(len(V_VALUES), dtype=[("V", ">u4"), ("I", ">i2")])
    rows["V"] = V_VALUES
    rows["I"] = I_VALUES
    data = rows.tobytes()
    path.write_bytes(primary + extension + data + b"\0" * (-len(data) % _BLOCK))
    return str(path)


def _rows(predicate) -> dict[str, list[int]]:
    keep = [i for i, v in enumerate(V_VALUES) if predicate(v)]
    return {"V": [V_VALUES[i] for i in keep], "I": [I_VALUES[i] for i in keep]}


@pytest.mark.parametrize(
    ("op", "literal", "predicate"),
    [
        (">", 5, lambda v: v > 5),
        ("<", 3_000_000_000, lambda v: v < 3_000_000_000),
        (">=", 2_147_483_648, lambda v: v >= 2_147_483_648),
        ("<=", 7, lambda v: v <= 7),
        ("==", 3_000_000_000, lambda v: v == 3_000_000_000),
        ("==", 4_294_967_295, lambda v: v == 4_294_967_295),
        ("!=", 3_000_000_000, lambda v: v != 3_000_000_000),
        ("==", -1, lambda v: False),
        ("!=", 4_294_967_296, lambda v: True),
        (">", -5, lambda v: True),
    ],
)
def test_filtered_scan_compares_v_cells_as_unsigned(tmp_path, op, literal, predicate):
    # The scan read a V cell as int32: 3000000000 compared as -1294967296,
    # so "V > 5" dropped it and "V == 3000000000" matched nothing.
    path = _v_table(tmp_path / "v.fits")
    want = _rows(predicate)
    got = cpp.read_fits_table_filtered(path, 1, ["V", "I"], [("V", op, literal)])
    assert {k: v.tolist() for k, v in got.items()} == want
    # As the second filter, V goes through the per-row refinement.
    got = cpp.read_fits_table_filtered(
        path, 1, ["V", "I"], [("I", ">", -100), ("V", op, literal)]
    )
    assert {k: v.tolist() for k, v in got.items()} == want


def test_read_torch_where_on_a_v_column(tmp_path):
    path = _v_table(tmp_path / "v.fits")
    for mmap in (True, False):
        got = torchfits.table.read_torch(path, hdu=1, mmap=mmap, where="V > 5")
        assert {k: v.tolist() for k, v in got.items()} == _rows(lambda v: v > 5)
        assert got["V"].dtype == torch.uint32


def test_non_mmap_read_gathers_v_cells(tmp_path):
    path = _v_table(tmp_path / "v.fits")
    want = {"V": V_VALUES, "I": I_VALUES}
    for got in (
        cpp.read_fits_table(path, 1),
        torchfits.table.read_torch(path, hdu=1, mmap=False),
        torchfits.table.read_torch(path, hdu=1, mmap=False, start_row=2, num_rows=3),
    ):
        assert got["V"].dtype == torch.uint32
        rows = len(got["V"])
        first = 1 if rows == 3 else 0
        assert {k: v.tolist() for k, v in got.items()} == {
            k: v[first : first + rows] for k, v in want.items()
        }


def _v_table_beside(path: Path, sibling: str) -> str:
    """'1V' next to bits, complex numbers or a variable-length array (row i
    holds i elements)."""
    n = len(V_VALUES)
    heap = b""
    if sibling == "8X":
        cells: object = [1, 2, 3, 4, 255]
        cell_dtype: object = "u1"
    elif sibling == "1C":
        cells = [complex(i, -i) for i in range(n)]
        cell_dtype = ">c8"
    else:
        cells, cell_dtype = [], (">i4", 2)
        for i in range(n):
            cells.append((i, len(heap)))
            heap += np.arange(i, dtype=">i4").tobytes()
    rows = np.zeros(n, dtype=[("V", ">u4"), ("S", cell_dtype)])
    rows["V"] = V_VALUES
    rows["S"] = cells
    primary = _header([_card("SIMPLE", True), _card("BITPIX", 8), _card("NAXIS", 0)])
    extension = _header(
        [
            _card("XTENSION", "BINTABLE"),
            _card("BITPIX", 8),
            _card("NAXIS", 2),
            _card("NAXIS1", rows.itemsize),
            _card("NAXIS2", n),
            _card("PCOUNT", len(heap)),
            _card("GCOUNT", 1),
            _card("TFIELDS", 2),
            _card("TTYPE1", "V"),
            _card("TFORM1", "1V"),
            _card("TTYPE2", "S"),
            _card("TFORM2", sibling),
        ]
    )
    data = rows.tobytes() + heap
    path.write_bytes(primary + extension + data + b"\0" * (-len(data) % _BLOCK))
    return str(path)


@pytest.mark.parametrize("sibling", ["8X", "1C", "1PJ"])
def test_v_cells_read_beside_other_columns(tmp_path, sibling):
    path = _v_table_beside(tmp_path / "v.fits", sibling)
    for got in (
        cpp.read_fits_table(path, 1)["V"],
        torchfits.table.read_torch(path, hdu=1, mmap=False)["V"],
        torchfits.table.read_torch(path, hdu=1, mmap=False, start_row=2, num_rows=3)[
            "V"
        ],
    ):
        assert got.dtype == torch.uint32
        want = V_VALUES[1:4] if len(got) == 3 else V_VALUES
        assert got.tolist() == want
    assert len(torchfits.table.read_torch(path, hdu=1, mmap=False)["S"]) == 5
    if sibling != "1C":  # the Arrow APIs refuse complex columns
        batches = list(torchfits.table.scan(path, hdu=1, batch_size=2))
        assert [v for b in batches for v in b["V"].to_pylist()] == V_VALUES


_BUFFERED_OFF = """
import sys, torchfits, torchfits._C as cpp
path = sys.argv[1]
rows = cpp.read_fits_table_rows(path, 1, ["V", "I"], 2, 3, False)
full = torchfits.table.read_torch(path, hdu=1, mmap=False)
print(rows["V"].dtype, rows["V"].tolist(), full["V"].tolist(), full["I"].tolist())
"""


def test_v_cells_read_with_buffered_reads_off(tmp_path):
    path = _v_table(tmp_path / "v.fits")
    env = dict(os.environ, TORCHFITS_TABLE_BUFFERED="0")
    out = subprocess.run(
        [sys.executable, "-c", _BUFFERED_OFF, path],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout.split(" ", 1)
    assert out[0] == "torch.uint32"
    assert out[1].strip() == f"{V_VALUES[1:4]} {V_VALUES} {I_VALUES}"
