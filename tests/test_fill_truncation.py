"""A file cut inside its last HDU's fill still holds every declared byte.

FITS pads each HDU to whole 2880-byte records, and that fill is not data.
A copy that stops inside the fill, or never wrote it, reads like the whole
file. A copy that stops inside the declared data raises TruncatedFITSError
on every read path. See GitHub #296.

Before 1.4.1:
- small and scaled images and cutouts failed with ``status=108``, because
  CFITSIO loads its I/O buffer a whole record at a time;
- the table readers raised a bare RuntimeError for a cut data unit;
- a compressed cutout of a file cut inside its tiles returned the pixels
  of the tiles that were whole.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import torchfits
import torchfits.table as table
from torchfits._errors import TruncatedFITSError
from torchfits._fits_structure import iter_fits_hdus
from torchfits.hdu import RandomGroups

BLOCK = 2880
BITPIX = {
    "uint8": 8,
    "int16": 16,
    "int32": 32,
    "int64": 64,
    "float32": -32,
    "float64": -64,
}


def _card(key: str, value: object) -> str:
    text = ("T" if value else "F") if isinstance(value, bool) else str(value)
    return f"{key:<8}= {text:>20}".ljust(80)


def _primary_image(arr: np.ndarray, *extra: tuple[str, object]) -> bytes:
    """A primary image HDU holding ``arr``, without the fill after its data."""
    cards = [
        _card("SIMPLE", True),
        _card("BITPIX", BITPIX[arr.dtype.name]),
        _card("NAXIS", arr.ndim),
    ]
    cards += [_card(f"NAXIS{i}", n) for i, n in enumerate(reversed(arr.shape), 1)]
    cards += [_card(key, value) for key, value in extra]
    header = "".join(cards).encode() + b"END".ljust(80)
    header += b" " * (-len(header) % BLOCK)
    return header + arr.astype(arr.dtype.newbyteorder(">")).tobytes()


def _data_end(path: Path) -> int:
    """Where the last HDU's declared data ends."""
    size = path.stat().st_size
    with path.open("rb") as handle:
        last = list(iter_fits_hdus(handle, size))[-1]
    return last.data_start + last.data_size


def _cuts(path: Path) -> dict[str, str]:
    """Copies of ``path`` cut halfway into the fill, at the data end, and
    one byte inside the data."""
    raw = path.read_bytes()
    end = _data_end(path)
    assert end < len(raw), "the last HDU needs fill to cut"
    out = {}
    for name, size in (
        ("fill", (end + len(raw)) // 2),
        ("unfilled", end),
        ("data", end - 1),
    ):
        cut = path.with_name(f"{path.stem}-{name}.fits")
        cut.write_bytes(raw[:size])
        out[name] = str(cut)
    return out


def _same(got: Any, expected: Any) -> None:
    torch.testing.assert_close(got, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("fill", ["half", "none"])
@pytest.mark.parametrize("side", [3, 32, 100])
@pytest.mark.parametrize("dtype", list(BITPIX))
def test_image_cut_inside_its_fill_reads_whole(
    tmp_path: Path, dtype: str, side: int, fill: str
) -> None:
    arr = (np.arange(side * side) % 100).reshape(side, side).astype(dtype)
    raw = _primary_image(arr)
    pad = -len(raw) % BLOCK
    path = tmp_path / "cut.fits"
    path.write_bytes(raw + b"\0" * (pad // 2 if fill == "half" else 0))
    for mmap in (True, False):
        got = torchfits.read(str(path), hdu=0, mmap=mmap)
        np.testing.assert_array_equal(got.numpy(), arr)


@pytest.mark.parametrize("side", [3, 100])
@pytest.mark.parametrize("dtype", ["uint8", "int16", "float32", "float64"])
def test_image_cut_inside_its_data_is_truncated(
    tmp_path: Path, dtype: str, side: int
) -> None:
    arr = (np.arange(side * side) % 100).reshape(side, side).astype(dtype)
    path = tmp_path / "cut.fits"
    path.write_bytes(_primary_image(arr)[:-1])
    for mmap in (True, False):
        with pytest.raises(TruncatedFITSError):
            torchfits.read(str(path), hdu=0, mmap=mmap)


# 2881 one-byte pixels after a one-record header leave a single data byte in
# the last record, which CFITSIO's disk driver takes for an end-of-file mark
# when it is read on its own.
LONE_BYTE = (np.arange(2881) % 251).astype(np.uint8)
SCALED: dict[str, tuple[np.ndarray, tuple[str, object]]] = {
    "int16 BSCALE": (np.arange(64, dtype=np.int16).reshape(8, 8), ("BSCALE", 2.0)),
    "float32 BSCALE": (np.arange(64, dtype=np.float32).reshape(8, 8), ("BSCALE", 2.0)),
    "uint8 BSCALE, lone data byte": (LONE_BYTE, ("BSCALE", 2.0)),
    "uint8 BLANK, lone data byte": (LONE_BYTE, ("BLANK", 7)),
}


@pytest.mark.parametrize("case", list(SCALED))
def test_scaled_image_cut_inside_its_fill_reads_whole(
    tmp_path: Path, case: str
) -> None:
    arr, card = SCALED[case]
    raw = _primary_image(arr, card)
    whole = tmp_path / "whole.fits"
    whole.write_bytes(raw + b"\0" * (-len(raw) % BLOCK))
    cut = tmp_path / "cut.fits"
    cut.write_bytes(raw)
    for mmap in (True, False):
        _same(
            torchfits.read(str(cut), hdu=0, mmap=mmap),
            torchfits.read(str(whole), hdu=0, mmap=mmap),
        )


def test_lone_byte_short_of_the_data_is_truncated(tmp_path: Path) -> None:
    """The last record holds one byte of data, but the data needs two."""
    arr = (np.arange(2882) % 251).astype(np.uint8)
    path = tmp_path / "cut.fits"
    path.write_bytes(_primary_image(arr, ("BSCALE", 2.0))[:-1])
    assert path.stat().st_size % BLOCK == 1
    for mmap in (True, False):
        with pytest.raises(TruncatedFITSError):
            torchfits.read(str(path), hdu=0, mmap=mmap)


def test_cutout_of_image_cut_inside_its_fill(tmp_path: Path) -> None:
    small = np.arange(64, dtype=np.float32).reshape(8, 8)
    scaled = (np.arange(161 * 161) % 251).astype(np.uint8).reshape(161, 161)
    for name, raw, box in (
        ("small", _primary_image(small), (1, 1, 4, 4)),
        # 161 * 161 % 2880 == 1: a lone data byte in the last record
        ("scaled", _primary_image(scaled, ("BSCALE", 2.0)), (150, 150, 161, 161)),
    ):
        whole = tmp_path / f"{name}.fits"
        whole.write_bytes(raw + b"\0" * (-len(raw) % BLOCK))
        for cut_name, path in _cuts(whole).items():
            if cut_name == "data":
                with pytest.raises(TruncatedFITSError):
                    torchfits.read_subset(path, 0, *box)
            else:
                _same(
                    torchfits.read_subset(path, 0, *box),
                    torchfits.read_subset(str(whole), 0, *box),
                )


def _polars(path: str) -> Any:
    pytest.importorskip("polars")
    return table.read_polars(path, hdu=1)


def _astropy(path: str) -> Any:
    pytest.importorskip("astropy")
    return table.read_astropy(path, hdu=1)


TABLE_READS: dict[str, Callable[[str], Any]] = {
    "table.read": lambda p: table.read(p, hdu=1),
    "table.read mmap=False": lambda p: table.read(p, hdu=1, mmap=False),
    "table.read where": lambda p: table.read(p, hdu=1, where="A > 0"),
    "table.read rows": lambda p: table.read(p, hdu=1, rows=[0, 2]),
    "read_arrow": lambda p: table.read_arrow(p, hdu=1),
    "read_torch": lambda p: table.read_torch(p, hdu=1),
    "read_polars": _polars,
    "read_astropy": _astropy,
    "scan": lambda p: list(table.scan(p, hdu=1)),
    "scan_torch": lambda p: list(table.scan_torch(p, hdu=1)),
    "reader": lambda p: list(table.reader(p, hdu=1)),
    "torchfits.read": lambda p: torchfits.read(p, hdu=1),
}


@pytest.fixture
def table_cuts(tmp_path: Path) -> dict[str, str]:
    path = tmp_path / "table.fits"
    table.write(
        str(path),
        {"A": np.arange(3, dtype=np.int32), "B": np.array([1.5, 2.5, 3.5])},
        overwrite=True,
    )
    return {"whole": str(path), **_cuts(path)}


@pytest.mark.parametrize("name", list(TABLE_READS))
def test_table_cut_inside_its_fill_reads(table_cuts: dict[str, str], name: str) -> None:
    read = TABLE_READS[name]
    read(table_cuts["fill"])
    read(table_cuts["unfilled"])


def test_table_cut_inside_its_fill_reads_whole(table_cuts: dict[str, str]) -> None:
    expected = table.read(table_cuts["whole"], hdu=1)
    for name in ("fill", "unfilled"):
        got = table.read(table_cuts[name], hdu=1)
        for column in ("A", "B"):
            np.testing.assert_array_equal(
                np.asarray(got[column]), np.asarray(expected[column])
            )


@pytest.mark.parametrize("name", list(TABLE_READS))
def test_table_cut_inside_its_data_is_truncated(
    table_cuts: dict[str, str], name: str
) -> None:
    path = table_cuts["data"]
    with pytest.raises(TruncatedFITSError, match="truncated") as info:
        TABLE_READS[name](path)
    assert info.value.hdu == 1
    assert info.value.path == path


def test_ascii_table_cut_inside_its_fill(tmp_path: Path) -> None:
    path = tmp_path / "ascii.fits"
    table.write(
        str(path),
        {"X": np.arange(5, dtype=np.int32), "S": np.array(list("abcde"))},
        overwrite=True,
        table_type="ascii",
    )
    expected = table.read(str(path), hdu=1)
    cuts = _cuts(path)
    for name in ("fill", "unfilled"):
        got = table.read(cuts[name], hdu=1)
        np.testing.assert_array_equal(np.asarray(got["X"]), np.asarray(expected["X"]))
        assert list(got["S"]) == list(expected["S"])
    for read in (table.read, torchfits.read):
        with pytest.raises(TruncatedFITSError):
            read(cuts["data"], hdu=1)


def test_compressed_image_cut_inside_its_tiles_is_truncated(tmp_path: Path) -> None:
    img = (np.arange(16 * 16) % 50).reshape(16, 16).astype(np.int16)
    path = tmp_path / "rice.fits"
    torchfits.write(str(path), torch.from_numpy(img), compress="RICE", overwrite=True)
    cuts = _cuts(path)
    for name in ("fill", "unfilled"):
        np.testing.assert_array_equal(torchfits.read(cuts[name], hdu=1).numpy(), img)
        np.testing.assert_array_equal(
            torchfits.read_subset(cuts[name], 1, 2, 2, 6, 6).numpy(), img[2:6, 2:6]
        )
    with pytest.raises(TruncatedFITSError):
        torchfits.read(cuts["data"], hdu=1)
    with pytest.raises(TruncatedFITSError):
        torchfits.read_subset(cuts["data"], 1, 2, 2, 6, 6)


def test_random_groups_cut_inside_their_fill(tmp_path: Path) -> None:
    path = tmp_path / "groups.fits"
    groups = RandomGroups(
        torch.arange(12, dtype=torch.float32).reshape(3, 2, 2),
        torch.arange(3, dtype=torch.float32).reshape(3, 1),
        ("U",),
    )
    torchfits.write(str(path), groups, overwrite=True)
    expected = torchfits.read(str(path))
    cuts = _cuts(path)
    for name in ("fill", "unfilled"):
        got = torchfits.read(cuts[name])
        _same(got.data, expected.data)
        _same(got.par_array, expected.par_array)
    with pytest.raises(TruncatedFITSError):
        torchfits.read(cuts["data"])


# ---- edits in place ---------------------------------------------------------
#
# Closing a file that was open for writing pads the last record of a data unit
# with its fill, also when the file ended inside of that record before.


@pytest.mark.parametrize("cut", ["fill", "unfilled"])
def test_header_edit_of_image_cut_inside_its_fill_pads_it(
    tmp_path: Path, cut: str
) -> None:
    arr = np.arange(19 * BLOCK + 100, dtype=np.uint8)
    raw = _primary_image(arr)
    path = tmp_path / "cut.fits"
    path.write_bytes(raw + (bytes(50) if cut == "fill" else b""))
    torchfits.update_header(str(path), {"EDITED": 1})
    assert path.read_bytes()[len(raw) :] == bytes(-len(raw) % BLOCK)
    assert torchfits.read_header(str(path))["EDITED"] == 1
    _same(torchfits.read(str(path)), torch.from_numpy(arr))


def test_header_edit_of_table_cut_inside_its_fill_pads_it(
    table_cuts: dict[str, str],
) -> None:
    expected = table.read(table_cuts["whole"], hdu=1)
    for name in ("fill", "unfilled"):
        path = table_cuts[name]
        torchfits.update_header(path, {"EDITED": 1}, hdu=1)
        assert Path(path).stat().st_size == Path(table_cuts["whole"]).stat().st_size
        got = table.read(path, hdu=1)
        for column in ("A", "B"):
            np.testing.assert_array_equal(
                np.asarray(got[column]), np.asarray(expected[column])
            )


def test_checksums_grow_a_full_header_over_a_stray_byte(tmp_path: Path) -> None:
    # 31 keys fill the header's one record (36 cards with END), so the
    # checksum cards need a new one: CFITSIO moves every record down a
    # block, the last over the record of the stray byte after the data.
    arr = np.arange(20 * BLOCK, dtype=np.uint8)
    path = tmp_path / "stray.fits"
    path.write_bytes(
        _primary_image(arr, *[(f"K{i:03d}", i) for i in range(31)]) + b"\n"
    )
    torchfits.write_checksums(str(path))
    assert path.stat().st_size == 22 * BLOCK
    _same(torchfits.read(str(path)), torch.from_numpy(arr))
    result = torchfits.verify_checksums(str(path))
    assert result["present"] and result["ok"], result


# A data unit cut inside its data is refused before anything is written.
# CFITSIO completes the data unit a handle open for writing leaves, on close
# or on a move to another HDU, writing the records the file lacks as zeros:
# the file would then read as whole, its lost data as zeros. 1.4.0 wrote
# those zeros from where the file ended, out of place, whether the edit was
# made or raised: a cut table then read without an error, with zeros for
# the rows it had lost.


@pytest.fixture
def image_cuts(tmp_path: Path) -> dict[str, str]:
    path = tmp_path / "image.fits"
    raw = _primary_image(np.arange(19 * BLOCK + 100, dtype=np.uint8), ("DROPME", 1))
    path.write_bytes(raw + bytes(-len(raw) % BLOCK))
    return {"whole": str(path), **_cuts(path)}


IMAGE_EDITS: dict[str, Callable[[str], Any]] = {
    "update_header": lambda p: torchfits.update_header(p, {"EDITED": 1}),
    "update_header delete": lambda p: torchfits.update_header(p, delete="DROPME"),
    "update_header rewrite": lambda p: torchfits.update_header(
        p, {f"K{i:03d}": i for i in range(40)}
    ),
    "write_checksums": lambda p: torchfits.write_checksums(p),
}

TABLE_EDITS: dict[str, Callable[[str], Any]] = {
    "update_header": lambda p: torchfits.update_header(p, {"EDITED": 1}, hdu=1),
    "write_checksums": lambda p: torchfits.write_checksums(p, hdu=1),
    "append_rows": lambda p: table.append_rows(
        p, {"A": np.array([9], np.int32), "B": np.array([9.5])}
    ),
    "insert_rows": lambda p: table.insert_rows(
        p, {"A": np.array([9], np.int32), "B": np.array([9.5])}, row=0
    ),
    "update_rows": lambda p: table.update_rows(
        p, {"A": np.array([9], np.int32)}, (0, 1)
    ),
    "delete_rows": lambda p: table.delete_rows(p, 0),
    "rename_columns": lambda p: table.rename_columns(p, {"A": "C"}),
    "drop_columns": lambda p: table.drop_columns(p, ["B"]),
}


@pytest.mark.parametrize("name", list(IMAGE_EDITS))
def test_edit_of_image_cut_inside_its_data_is_refused(
    image_cuts: dict[str, str], name: str
) -> None:
    path = Path(image_cuts["data"])
    before = path.read_bytes()
    with pytest.raises(TruncatedFITSError, match="truncated") as info:
        IMAGE_EDITS[name](str(path))
    assert info.value.hdu == 0
    assert path.read_bytes() == before


@pytest.mark.parametrize("name", list(TABLE_EDITS))
def test_edit_of_table_cut_inside_its_data_is_refused(
    table_cuts: dict[str, str], name: str
) -> None:
    path = Path(table_cuts["data"])
    before = path.read_bytes()
    with pytest.raises(TruncatedFITSError, match="truncated") as info:
        TABLE_EDITS[name](str(path))
    assert info.value.hdu == 1
    assert path.read_bytes() == before


def test_edit_of_the_hdu_before_a_cut_one_is_made(table_cuts: dict[str, str]) -> None:
    path = Path(table_cuts["data"])
    size = path.stat().st_size
    torchfits.update_header(str(path), {"EDITED": 1}, hdu=0)
    assert torchfits.read_header(str(path), hdu=0)["EDITED"] == 1
    assert path.stat().st_size == size
    with pytest.raises(TruncatedFITSError):
        table.read(str(path), hdu=1)


def test_rows_that_have_room_go_before_a_cut_hdu(tmp_path: Path) -> None:
    path = tmp_path / "two.fits"
    table.write(str(path), {"A": np.arange(2, dtype=np.int32)})
    torchfits.insert_hdu(str(path), {"A": np.arange(2000, dtype=np.int32)}, 2)
    path.write_bytes(path.read_bytes()[:-4000])
    size = path.stat().st_size
    table.append_rows(str(path), {"A": np.array([7], np.int32)})
    assert table.read(str(path), hdu=1)["A"].to_pylist() == [0, 1, 7]
    assert path.stat().st_size == size
