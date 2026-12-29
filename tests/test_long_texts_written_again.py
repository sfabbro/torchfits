"""Texts of any length (``PA``, ``QA``) are still texts when a table is written again."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import torchfits
from torchfits import HDUList, TensorHDU

TEXTS = ["abc", "", "hello", "a somewhat longer text"]
BYTES = [torch.arange(n, dtype=torch.uint8) for n in (3, 0, 1, 2)]


@pytest.fixture(params=["PA", "QA", "1PA(30)"])
def source(request, tmp_path) -> str:
    path = str(tmp_path / "source.fits")
    torchfits.table.write(
        path,
        {"N": [1, 2, 3, 4], "S": TEXTS, "B": BYTES, "W": ["x", "y", "z", "zz"]},
        schema={"S": {"format": request.param, "unit": "name"}},
    )
    return path


def read_whole(path: str, source: str) -> None:
    with torchfits.open(source) as given, torchfits.open(path) as hdul:
        was, header = given[1].header, hdul[1].header
        assert header["TFORM2"].lstrip("1") == was["TFORM2"].lstrip("1")
        assert header["TFORM2"].lstrip("1")[:3] in ("PA(", "QA(")
        assert header["TFORM3"] == "1PB(3)"
        assert header["TUNIT2"] == "name"
        assert (header["TTYPE2"], header["TTYPE4"]) == ("S", "W")
    back = torchfits.table.read(path)
    assert back["S"].to_pylist() == TEXTS
    assert back["B"].to_pylist() == [cell.tolist() for cell in BYTES]
    assert back["W"].to_pylist() == ["x", "y", "z", "zz"]


def test_open_table(source: str, tmp_path: Path) -> None:
    out = str(tmp_path / "out.fits")
    with torchfits.open(source) as hdul:
        hdul.write(out)
        read_whole(out, source)
        HDUList([TensorHDU(), hdul[1]]).write(out, overwrite=True)
        read_whole(out, source)
        HDUList([TensorHDU(), hdul[1].materialize()]).write(out, overwrite=True)
        read_whole(out, source)


def test_dict_and_header(source: str, tmp_path: Path) -> None:
    out = str(tmp_path / "out.fits")
    data, header = torchfits.read(source, hdu=1, mode="table", return_header=True)
    torchfits.table.write(out, data, header=header)
    read_whole(out, source)
    torchfits.write(out, data, header=header, overwrite=True)
    read_whole(out, source)
    with torchfits.table.writer(out, header=header, overwrite=True) as writer:
        for rows in (slice(0, 1), slice(1, 2), slice(2, 4)):
            writer.write({name: column[rows] for name, column in data.items()})
    with torchfits.open(out) as hdul:
        assert hdul[1].header["TFORM2"].lstrip("1")[:2] in ("PA", "QA")
    assert torchfits.table.read(out)["S"].to_pylist() == TEXTS


def test_who_asks_for_bytes_gets_them(source: str, tmp_path: Path) -> None:
    out = str(tmp_path / "out.fits")
    data, header = torchfits.read(source, hdu=1, mode="table", return_header=True)
    torchfits.table.write(out, data, header=header, schema={"S": {"format": "PB"}})
    assert torchfits.table.read(out)["S"].to_pylist()[0] == [97, 98, 99]
    # Another column with that name is no text.
    data["S"] = [torch.arange(n) for n in (1, 0, 2, 3)]
    torchfits.table.write(out, data, header=header, overwrite=True)
    assert torchfits.table.read(out)["S"].to_pylist() == [[0], [], [0, 1], [0, 1, 2]]


def test_a_column_of_empty_texts(tmp_path: Path) -> None:
    source, out = str(tmp_path / "source.fits"), str(tmp_path / "out.fits")
    torchfits.table.write(source, {"S": ["", ""]}, schema={"S": {"format": "PA"}})
    data, header = torchfits.read(source, hdu=1, mode="table", return_header=True)
    torchfits.table.write(out, data, header=header)
    assert torchfits.table.read(out)["S"].to_pylist() == ["", ""]


@pytest.fixture
def without_rows(source: str, tmp_path: Path) -> str:
    path = str(tmp_path / "empty.fits")
    data, header = torchfits.read(source, hdu=1, mode="table", return_header=True)
    schema = {"S": {"format": header["TFORM2"][:3].lstrip("1").rstrip("(")}}
    none = {name: column[:0] for name, column in data.items()}
    torchfits.table.write(path, none, header=header, schema=schema)
    assert forms(path)["S"] in ("PA", "QA")
    return path


def forms(path: str) -> dict[str, str]:
    header = torchfits.read_header(path, 1)
    count = header["TFIELDS"] + 1
    return {
        header[f"TTYPE{n}"]: header[f"TFORM{n}"].lstrip("1").partition("(")[0]
        for n in range(1, count)
    }


def test_a_table_without_rows(without_rows: str, source: str, tmp_path: Path) -> None:
    """``PA`` and ``PB`` became ``1D``, and no text could follow."""
    out, expected = str(tmp_path / "out.fits"), forms(source)
    data, header = torchfits.read(without_rows, hdu=1, mode="table", return_header=True)
    with torchfits.open(without_rows) as hdul:
        hdul.write(out)
    assert forms(out) == expected
    torchfits.table.append_rows(
        out, {"N": [1], "S": ["abc"], "B": [BYTES[0]], "W": "x"}
    )
    assert torchfits.table.read(out)["S"].to_pylist() == ["abc"]
    torchfits.table.write(out, data, header=header, overwrite=True)
    assert forms(out) == expected
    with torchfits.table.writer(out, header=header, overwrite=True) as writer:
        writer.write(data)
    assert forms(out) == expected
    assert torchfits.table.read(out)["S"].to_pylist() == []


def test_a_first_batch_without_rows(source: str, tmp_path: Path) -> None:
    """It made the texts of all later ones into lists of numbers."""
    out = str(tmp_path / "out.fits")
    data, header = torchfits.read(source, hdu=1, mode="table", return_header=True)
    with torchfits.table.writer(out, header=header, overwrite=True) as writer:
        for rows in (slice(0, 0), slice(0, 0), slice(0, 2), slice(2, 2), slice(2, 4)):
            writer.write({name: column[rows] for name, column in data.items()})
    assert forms(out) == forms(source)
    back = torchfits.table.read(out)
    assert back["S"].to_pylist() == TEXTS
    assert back["B"].to_pylist() == [cell.tolist() for cell in BYTES]
    assert back["W"].to_pylist() == ["x", "y", "z", "zz"]
