"""Bulk VLA heap decode: rows located by their own descriptors.

The heap is read in coalesced runs and split into rows without a per-row
CFITSIO call. Descriptors may point anywhere: in any order, at shared or
overlapping cells, with gaps, before a THEAP gap, at cells larger than one
staged read. Each layout must decode exactly as the descriptors say, on the
torch, Arrow and window paths and through a gzip-compressed copy.
"""

from __future__ import annotations

import gzip
import struct

import numpy as np
import pytest

import torchfits
import torchfits.table as T

BLOCK = 2880


def _card(key, value=None):
    if isinstance(value, bool):
        text = ("T" if value else "F").rjust(20)
    elif isinstance(value, str):
        text = ("'" + value.ljust(8) + "'").ljust(20)
    else:
        text = str(value).rjust(20)
    return (key.ljust(8) + "= " + text).ljust(80)


def _write(path, tform, cells, heap, *, descriptor="P", theap_gap=0, extra=None):
    """One VLA column (plus optional extra cards) with hand-placed cells."""
    fmt = ">ii" if descriptor == "P" else ">qq"
    width = 8 if descriptor == "P" else 16
    rows = b"".join(struct.pack(fmt, n, off) for n, off in cells)
    cards = [
        _card("XTENSION", "BINTABLE"),
        _card("BITPIX", 8),
        _card("NAXIS", 2),
        _card("NAXIS1", width),
        _card("NAXIS2", len(cells)),
        _card("PCOUNT", theap_gap + len(heap)),
        _card("GCOUNT", 1),
        _card("TFIELDS", 1),
        _card("TTYPE1", "V"),
        _card("TFORM1", f"1{descriptor}{tform}"),
    ]
    if theap_gap:
        cards.append(_card("THEAP", len(rows) + theap_gap))
    for key, value in (extra or {}).items():
        cards.append(_card(key, value))
    primary = [_card("SIMPLE", True), _card("BITPIX", 8), _card("NAXIS", 0)]

    def block(data: bytes, fill: bytes) -> bytes:
        return data + fill * (-len(data) % BLOCK)

    payload = b""
    for hdr in (primary, cards):
        payload += block(("".join(hdr) + "END".ljust(80)).encode("ascii"), b" ")
    payload += block(rows + b"\0" * theap_gap + heap, b"\0")
    with open(path, "wb") as fh:
        fh.write(payload)


def _read_everywhere(path):
    """Every row list a reader returns for column V."""
    out = {
        "torch": [t.tolist() for t in T.read_torch(path, hdu=1)["V"]],
        "arrow": T.read(path, hdu=1).column("V").to_pylist(),
    }
    n = len(out["torch"])
    if n > 2:
        window = T.read_torch(path, hdu=1, start_row=2, num_rows=n - 2)["V"]
        out["window"] = [None] + [t.tolist() for t in window] + [None]
    return out


def _check(path, expected):
    got = _read_everywhere(path)
    assert got["torch"] == expected
    assert got["arrow"] == expected
    if "window" in got:
        assert got["window"][1:-1] == expected[1:-1]


@pytest.mark.parametrize("descriptor", ["P", "Q"])
def test_out_of_order_shared_and_gapped_cells(tmp_path, descriptor):
    values = np.arange(40, dtype=">i4")
    heap = values.tobytes() + b"\xff" * 300_000 + np.array([7, 8], ">i4").tobytes()
    far = 160 + 300_000
    cells = [
        (3, 20),  # middle
        (2, 0),  # back to the start
        (3, 20),  # the same cell again
        (5, 16),  # overlaps the first one
        (0, 9999),  # empty: offset unused
        (2, far),  # past a gap wider than one staged read joins
        (4, 4),
    ]
    path = str(tmp_path / f"cells_{descriptor}.fits")
    _write(path, "J", cells, heap, descriptor=descriptor)

    def cell(n, off):
        if n == 0:
            return []
        if off == far:
            return [7, 8]
        return values[off // 4 : off // 4 + n].tolist()

    _check(path, [cell(n, off) for n, off in cells])


@pytest.mark.parametrize(
    "tform,dtype",
    [("B", ">u1"), ("I", ">i2"), ("K", ">i8"), ("E", ">f4"), ("D", ">f8")],
)
def test_every_element_width_decodes(tmp_path, tform, dtype):
    rng = np.random.default_rng(5)
    rows = [rng.integers(-100, 100, size=n).astype(dtype) for n in (3, 0, 1, 6, 2)]
    heap, cells = b"", []
    for row in rows:
        cells.append((len(row), len(heap)))
        heap += row.tobytes()
    path = str(tmp_path / f"w_{tform}.fits")
    _write(path, tform, cells, heap)
    _check(path, [r.astype(r.dtype.newbyteorder("=")).tolist() for r in rows])


def test_logical_cells_and_theap_gap(tmp_path):
    heap = b"TFT" + b"F" + b"TT\0F"
    cells = [(3, 0), (1, 3), (4, 4)]
    path = str(tmp_path / "logical.fits")
    _write(path, "L", cells, heap, theap_gap=2880)
    _check(path, [[True, False, True], [False], [True, True, False, False]])


def test_cell_larger_than_one_staged_read(tmp_path):
    big = np.arange(5 * 2**20, dtype=">i4")  # 20 MiB: read in place
    small = np.array([1, 2, 3], dtype=">i4")
    heap = small.tobytes() + big.tobytes() + small.tobytes()
    cells = [(3, 0), (len(big), 12), (3, 12 + big.nbytes)]
    path = str(tmp_path / "big.fits")
    _write(path, "J", cells, heap)
    rows = T.read_torch(path, hdu=1)["V"]
    assert rows[0].tolist() == [1, 2, 3] and rows[2].tolist() == [1, 2, 3]
    assert np.array_equal(rows[1].numpy(), big.astype(np.int32))


def test_scaled_cells_follow_the_fixed_width_convention(tmp_path):
    raw = np.array([1, 2, 3, -4], dtype=">i2")
    path = str(tmp_path / "scaled.fits")
    _write(
        path, "I", [(2, 0), (2, 4)], raw.tobytes(), extra={"TSCAL1": 0.5, "TZERO1": 10}
    )
    _check(path, [[10.5, 11.0], [11.5, 8.0]])


def test_gzip_compressed_heap(tmp_path):
    values = np.arange(30, dtype=">i8")
    cells = [(4, 8), (0, 0), (10, 80), (2, 0)]
    path = str(tmp_path / "plain.fits")
    _write(path, "K", cells, values.tobytes())
    gz = str(tmp_path / "plain.fits.gz")
    with open(path, "rb") as src, gzip.open(gz, "wb") as dst:
        dst.write(src.read())
    expected = [values[off // 8 : off // 8 + n].tolist() for n, off in cells]
    assert [t.tolist() for t in T.read_torch(gz, hdu=1)["V"]] == expected
    assert T.read(gz, hdu=1).column("V").to_pylist() == expected


def test_rows_share_one_storage(tmp_path):
    """Row tensors are views of one flat buffer, not one buffer per row."""
    path = str(tmp_path / "views.fits")
    rows = [np.arange(n, dtype=np.float32) for n in (2, 5, 0, 3)]
    T.write(path, {"V": rows}, overwrite=True)
    got = T.read_torch(path, hdu=1)["V"]
    assert [t.tolist() for t in got] == [r.tolist() for r in rows]
    ptrs = {t.untyped_storage().data_ptr() for t in got}
    assert len(ptrs) == 1
    assert torchfits.read(path, hdu=1)["V"][1].tolist() == rows[1].tolist()


def test_vla_rows_to_device_splits_flat_values():
    import torch

    from torchfits._io_engine.device import vla_rows_to_device

    values = torch.arange(10)
    rows = vla_rows_to_device(values, np.array([3, 5, 5, 9]), "cpu")
    assert [r.tolist() for r in rows] == [[0, 1], [], [2, 3, 4, 5]]
    assert vla_rows_to_device(values, np.array([0]), "cpu") == []


@pytest.mark.parametrize("field", ["repeat", "offset"])
def test_p_descriptor_fields_are_unsigned(tmp_path, field):
    """'P' fields are unsigned 32-bit (CFITSIO ffgdessll/ffpdes): a field
    with the top bit set is a count or heap offset past 2 GiB, which here
    lies outside the tiny heap. Read as signed it was reported as negative.
    (The real >2 GiB heap is read in test_scale_large.py.)"""
    top = -(2**31) + 64  # packs as 0x80000040 under ">ii"
    cell = (top, 0) if field == "repeat" else (1, top)
    path = str(tmp_path / f"p_unsigned_{field}.fits")
    _write(path, "J", [cell, (1, 0)], np.array([5], ">i4").tobytes())
    for read in (
        lambda: T.read_torch(path, hdu=1),
        lambda: T.read(path, hdu=1),
        lambda: T.read_torch(path, hdu=1, start_row=1, num_rows=1),
    ):
        with pytest.raises(
            RuntimeError, match="Invalid VLA geometry.*not in a heap"
        ) as info:
            read()
        assert "negative" not in str(info.value)


def test_descriptors_sharing_the_heap_cannot_force_a_huge_allocation(tmp_path):
    """Every row may lie inside the heap and still name the same cells: 20k
    descriptors of one 64 KiB cell would decode to 1.3 GB from a 220 KB file.
    The decoded size of the rows read is capped by the heap present (or 256
    MiB, for legitimately shared cells in a small heap)."""
    cell = np.arange(16384, dtype=">i4")
    path = str(tmp_path / "shared_heap.fits")
    _write(path, "J", [(cell.size, 0)] * 20_000, cell.tobytes())
    for read in (
        lambda: T.read_torch(path, hdu=1),
        lambda: T.read(path, hdu=1),
        lambda: T.read_torch(path, hdu=1, start_row=100, num_rows=19_000),
    ):
        with pytest.raises(
            RuntimeError, match="Invalid VLA geometry.*more than there are"
        ):
            read()
    # A window that fits under the cap still reads.
    rows = T.read_torch(path, hdu=1, start_row=1, num_rows=3)["V"]
    assert [r.tolist() for r in rows] == [cell.tolist()] * 3
