"""Writing a table HDU read from a file keeps its string columns as strings.

A file-backed or materialized ``TableHDU`` holds a 'wA' column as a
(rows, width) uint8 matrix. Writing that HDU again (``write(dst,
open(src))``, an ``HDUList`` holding it, ``insert_hdu``, ``replace_hdu``)
laid the column down as 'wB', so the copy read back byte vectors
(``[97, 32, 32, 32]``) where the source had the string ``'a'``.
"""

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table

STRINGS = ["a", "bb", "", "dddd"]


def _source(tmp_path):
    path = str(tmp_path / "src.fits")
    data = {"s": np.array(STRINGS), "n": np.arange(4, dtype=np.int16)}
    table.write(path, data, overwrite=True)
    return path


def _write_opened_file(src, dst):
    with torchfits.open(src) as hdul:
        torchfits.write(dst, hdul, overwrite=True)


def _write_list_holding_the_hdu(src, dst):
    with torchfits.open(src) as hdul:
        primary = torchfits.TensorHDU(torch.zeros(1))
        torchfits.write(dst, torchfits.HDUList([primary, hdul[1]]), overwrite=True)


def _insert_materialized_hdu(src, dst):
    torchfits.write(dst, torch.zeros(1), overwrite=True)
    with torchfits.open(src) as hdul:
        torchfits.insert_hdu(dst, hdul[1].materialize(), index=1)


def _replace_with_materialized_hdu(src, dst):
    other = torchfits.TableHDU({"x": torch.zeros(1)})
    hdus = torchfits.HDUList([torchfits.TensorHDU(torch.zeros(1)), other])
    torchfits.write(dst, hdus, overwrite=True)
    with torchfits.open(src) as hdul:
        torchfits.replace_hdu(dst, 1, hdul[1].materialize())


@pytest.mark.parametrize(
    "copy",
    [
        _write_opened_file,
        _write_list_holding_the_hdu,
        _insert_materialized_hdu,
        _replace_with_materialized_hdu,
    ],
)
def test_written_table_hdu_keeps_string_columns(tmp_path, copy):
    src = _source(tmp_path)
    dst = str(tmp_path / "dst.fits")
    copy(src, dst)

    assert torchfits.read_header(dst, 1)["TFORM1"] == "4A"
    got = table.read(dst, hdu=1)
    assert got["s"].to_pylist() == STRINGS
    assert got["n"].to_pylist() == [0, 1, 2, 3]
    # Byte for byte the source's cells (the padding included).
    before = torchfits.read(src, hdu=1, mode="table")["s"]
    after = torchfits.read(dst, hdu=1, mode="table")["s"]
    assert torch.equal(before, after)


def test_written_ascii_table_hdu_keeps_string_columns(tmp_path):
    # An ASCII table's 'A4' field is copied into a binary table as '4A', if some of its
    # rows are.
    src = str(tmp_path / "src.fits")
    data = {"s": np.array(STRINGS), "n": np.arange(4, dtype=np.int16)}
    table.write(src, data, table_type="ascii", overwrite=True)
    assert torchfits.read_header(src, 1)["TFORM1"] == "A4"
    dst = str(tmp_path / "dst.fits")
    _write_opened_file(src, dst)
    assert torchfits.read_header(dst, 1)["TFORM1"] == "A4"
    assert table.read(dst, hdu=1)["s"].to_pylist() == STRINGS

    with torchfits.open(src) as hdul:
        some = torchfits.HDUList([hdul[0], hdul[1].head(3)])
        some.write(dst, overwrite=True)
    assert torchfits.read_header(dst, 1)["TFORM1"] == "4A"
    assert table.read(dst, hdu=1)["s"].to_pylist() == STRINGS[:3]


def _patch_cells(path, old, new):
    raw = bytearray(open(path, "rb").read())
    at = raw.find(old)
    assert at > 0 and len(old) == len(new)
    raw[at : at + len(old)] = new
    open(path, "wb").write(bytes(raw))


def test_written_table_hdu_keeps_nul_padded_strings(tmp_path):
    src = str(tmp_path / "src.fits")
    table.write(src, {"s": np.array(["wxyz", "abcd", "efgh"])}, overwrite=True)
    _patch_cells(src, b"wxyzabcdefgh", b"w\0\0\0ab\0\0\0\0\0\0")
    dst = str(tmp_path / "dst.fits")
    _write_opened_file(src, dst)

    assert torchfits.read_header(dst, 1)["TFORM1"] == "4A"
    assert table.read(dst, hdu=1)["s"].to_pylist() == ["w", "ab", ""]


@pytest.mark.parametrize("cells", [b"w\0y\0abcd", b"\xe9xyzabcd", b"\tbcdabcd"])
def test_written_table_hdu_keeps_bytes_the_writer_cannot_take(tmp_path, cells):
    # A NUL inside a cell, a non-ASCII or a control byte: not text the
    # writer takes, so the cells are copied as they are.
    src = str(tmp_path / "src.fits")
    table.write(src, {"s": np.array(["wxyz", "abcd"])}, overwrite=True)
    _patch_cells(src, b"wxyzabcd", cells)
    dst = str(tmp_path / "dst.fits")
    _write_opened_file(src, dst)

    before = torchfits.read(src, hdu=1, mode="table")["s"]
    after = torchfits.read(dst, hdu=1, mode="table")["s"]
    assert torch.equal(before, after)
