"""A table with a column of repeat 0, such as ``0A``.

FITS allows it (the column has no bytes in the row) and other programs write it
for empty strings. Every read of the table failed, also of its other columns.
"""

from __future__ import annotations

import contextlib
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

import torchfits

_NAMES = ["A", "Z", "S", "V"]


def _hdu(data: bytes, **keywords: object) -> bytes:
    cards = [f"{key:<8}= {value:>20}".ljust(80) for key, value in keywords.items()]
    header = "".join([*cards, "END"]).encode()
    return b"".join(
        [
            header.ljust(-(-len(header) // 2880) * 2880),
            data.ljust(-(-len(data) // 2880) * 2880, b"\0"),
        ]
    )


@pytest.fixture
def table(tmp_path: Path):
    """Writes three rows of ``A`` (1J), ``Z`` (*tform*), ``S`` (3A) and ``V`` (1I)."""

    def write(tform: str, **keywords: object) -> str:
        rows = b"".join(struct.pack(">i3sh", i, b"x%dy" % i, 10 * i) for i in range(3))
        columns = dict(enumerate(zip(_NAMES, ["1J", tform, "3A", "1I"]), start=1))
        cards = {f"TTYPE{i}": f"'{name}'" for i, (name, _) in columns.items()}
        cards |= {f"TFORM{i}": f"'{form}'" for i, (_, form) in columns.items()}
        path = tmp_path / "table.fits"
        path.write_bytes(
            _hdu(b"", SIMPLE="T", BITPIX=8, NAXIS=0)
            + _hdu(
                rows,
                XTENSION="'BINTABLE'",
                BITPIX=8,
                NAXIS=2,
                NAXIS1=9,
                NAXIS2=3,
                PCOUNT=0,
                GCOUNT=1,
                TFIELDS=4,
                **cards,
                **keywords,
            )
        )
        return str(path)

    return write


@pytest.mark.parametrize("mmap", [True, False])
@pytest.mark.parametrize(
    ("tform", "dtype"),
    [
        ("0A", torch.uint8),
        ("0X", torch.bool),
        ("0L", torch.bool),
        ("0B", torch.uint8),
        ("0J", torch.int32),
        ("0E", torch.float32),
        ("0M", torch.complex128),
    ],
)
def test_read_torch(table, tform: str, dtype: torch.dtype, mmap: bool) -> None:
    data = torchfits.table.read_torch(table(tform), hdu=1, mmap=mmap)
    assert list(data) == _NAMES
    assert (data["Z"].shape, data["Z"].dtype) == ((3, 0), dtype)
    assert data["A"].tolist() == [0, 1, 2]
    assert bytes(data["S"].numpy()) == b"x0yx1yx2y"
    assert data["V"].tolist() == [0, 10, 20]


@pytest.mark.parametrize("tform", ["0A", "0X", "0L", "0I", "0K", "0D"])
def test_read_arrow(table, tform: str) -> None:
    path = table(tform)
    empty = "" if tform == "0A" else []
    read = torchfits.table.read(path, hdu=1)
    assert read.to_pydict() == {
        "A": [0, 1, 2],
        "Z": [empty] * 3,
        "S": ["x0y", "x1y", "x2y"],
        "V": [0, 10, 20],
    }
    assert read.schema.equals(torchfits.table.schema(path, hdu=1))
    batches = list(torchfits.table.scan(path, hdu=1, batch_size=2))
    assert [batch.num_rows for batch in batches] == [2, 1]
    some = torchfits.table.read(path, hdu=1, where="V >= 10")
    assert some.to_pydict()["Z"] == [empty] * 2
    others = torchfits.table.read(path, hdu=1, columns=["V", "S"])
    assert others.to_pydict() == {"V": [0, 10, 20], "S": ["x0y", "x1y", "x2y"]}


@pytest.mark.parametrize(
    ("keywords", "dtype"),
    [({"TZERO2": 32768}, torch.uint16), ({"TSCAL2": 0.5}, torch.float64)],
)
def test_scaled_column(table, keywords: dict, dtype: torch.dtype) -> None:
    path = table("0I", **keywords)
    assert torchfits.table.read_torch(path, hdu=1)["Z"].dtype == dtype
    schema = torchfits.table.read(path, hdu=1).schema
    assert schema.equals(torchfits.table.schema(path, hdu=1))


def test_edits_of_the_other_columns(table) -> None:
    path = table("0A")
    torchfits.table.update_rows(
        path, {"V": np.array([7, 8], "i2")}, row_slice=(0, 2), hdu=1
    )
    torchfits.table.delete_rows(path, (1, 2), hdu=1)
    read = torchfits.table.read(path, hdu=1).to_pydict()
    assert read == {"A": [0, 2], "Z": ["", ""], "S": ["x0y", "x2y"], "V": [7, 20]}


@pytest.mark.parametrize("mmap", [True, False, "auto"])
@pytest.mark.parametrize("width", [0, 1])
def test_update_of_the_column_leaves_the_file_alone(table, width: int, mmap) -> None:
    """Its cell is that of the next column."""
    path = table("0B")
    before = Path(path).read_bytes()
    values = {"Z": torch.ones(2, width, dtype=torch.uint8)}
    # A value without elements fits, and there is nothing to write.
    fits = contextlib.nullcontext() if width == 0 else pytest.raises(RuntimeError)
    with fits:
        torchfits.table.update_rows(path, values, row_slice=(0, 2), hdu=1, mmap=mmap)
    assert Path(path).read_bytes() == before
