"""Deleting rows of a table with arrays of variable length, whose heap closes its gaps."""

import os
import subprocess
import sys

import numpy as np
import pytest
from astropy.io import fits

import torchfits

CARDS = [("XTENSION", "BINTABLE"), ("BITPIX", 8), ("NAXIS", 2)]


def write_table(path, heap, lists, letters="PQ"):
    """A table with the arrays of *lists* (a list of ``(offset, count)`` for each
    column), which are integers somewhere in *heap*: its bytes, or only their number."""
    size = heap if isinstance(heap, int) else len(heap)
    columns = [(f"A{n}", f"1{letters[n % 2]}J") for n in range(len(lists))]
    kinds = [">i4" if letters[n % 2] == "P" else ">i8" for n in range(len(lists))]
    fields = [
        ("N", ">i4"),
        *((name, kind, 2) for (name, _), kind in zip(columns, kinds)),
    ]
    rows = np.zeros(len(lists[0]), dtype=fields)
    rows["N"] = np.arange(len(rows))
    for (name, _), places in zip(columns, lists):
        rows[name] = [(count, offset) for offset, count in places]
    cards = [*CARDS, ("NAXIS1", rows.itemsize), ("NAXIS2", len(rows)), ("PCOUNT", size)]
    cards += [("GCOUNT", 1), ("TFIELDS", 1 + len(lists))]
    for n, (name, form) in enumerate([("N", "1J"), *columns], 1):
        cards += [(f"TTYPE{n}", name), (f"TFORM{n}", form)]
    header = fits.Header(cards).tostring().encode()
    fits.PrimaryHDU().writeto(path)
    with open(path, "ab") as file:
        file.write(header + rows.tobytes())
        if not isinstance(heap, int):
            file.write(heap)
        file.truncate(-(-(file.tell() + (size if heap is size else 0)) // 2880) * 2880)


def arrays(path):
    found = torchfits.table.read(path, 1).to_pydict()
    with fits.open(path) as file:
        table = file[1].data
        for name, values in found.items():
            assert [np.ravel(v).tolist() for v in table[name]] == [
                np.ravel(v).tolist() for v in values
            ]
    return found


def heap_size(path):
    return torchfits.read_header(path, 1)["PCOUNT"]


@pytest.mark.parametrize("seed", range(12))
def test_the_other_rows_keep_their_arrays(tmp_path, seed):
    """Arrays in any order, with gaps of any size between them, some of them empty and
    some of them shared."""
    dice = np.random.default_rng(seed)
    rows, columns = int(dice.integers(2, 60)), int(dice.integers(1, 4))
    counts = dice.integers(0, 40, rows * columns) * (dice.random(rows * columns) < 0.8)
    gaps = dice.integers(0, 9, len(counts)) * (dice.random(len(counts)) < 0.3)
    starts = np.zeros(len(counts), dtype=int)
    order = dice.permutation(len(counts))
    starts[order] = np.cumsum(gaps + 4 * counts[order]) - 4 * counts[order]
    if seed % 3 == 0:  # two rows with the same array
        one, other = dice.integers(0, len(counts), 2)
        starts[one], counts[one] = starts[other], counts[other]
    size = int((starts + 4 * counts).max()) + 7
    heap = dice.integers(0, 1 << 20, size // 4 + 1, "u4").tobytes()[:size]
    lists = [list(zip(starts, counts))[n::columns] for n in range(columns)]
    path = str(tmp_path / "table.fits")
    write_table(path, heap, lists)
    left = arrays(path)
    while len(left["N"]) > 1:
        first = int(dice.integers(0, len(left["N"]) - 1))
        count = int(dice.integers(1, len(left["N"]) - first))
        torchfits.table.delete_rows(path, slice(first, first + count), hdu=1)
        for values in left.values():
            del values[first : first + count]
        assert arrays(path) == left
        there = sum(4 * len(v) for name in left if name != "N" for v in left[name])
        assert heap_size(path) == there
        assert os.path.getsize(path) % 2880 == 0


def test_a_row_that_points_out_of_the_heap(tmp_path):
    """Nobody can tell what belongs to it, so the heap stays."""
    path = str(tmp_path / "table.fits")
    write_table(path, bytes(range(64)), [[(0, 4), (32, 4), (40, 99)]])
    torchfits.table.delete_rows(path, slice(0, 1), hdu=1)
    assert heap_size(path) == 64
    torchfits.table.delete_rows(path, slice(1, 2), hdu=1)
    assert heap_size(path) == 16
    assert arrays(path)["A0"][0] == np.arange(32, 48, dtype="u1").view(">i4").tolist()


DELETE = """
import resource, sys, torchfits
delete, path, small = torchfits.table.delete_rows, *sys.argv[1:]
delete(small, slice(0, 1), hdu=1)  # so that everything is loaded
with open("/proc/self/status") as file:
    in_use = next(int(line.split()[1]) << 10 for line in file if "VmData" in line)
resource.setrlimit(resource.RLIMIT_DATA, (in_use + (200 << 20), -1))
delete(path, slice(1, 2), hdu=1)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="needs a limit of the memory")
def test_a_heap_of_five_gigabytes(tmp_path):
    """Deleting a row took as much memory as the whole heap. Arrays that have no gap
    before them do not move at all."""
    path, size = str(tmp_path / "table.fits"), 5 << 30
    # Nothing but holes, and the file system has to know that for this test.
    places = [(0, 3), (2 << 30, 5), (size - 6_000_000, 1_250_000), (size - 80, 20)]
    write_table(path, size, [places], letters="QQ")
    numbers = np.arange(1_250_000, dtype=">i4")
    start = 2 * 2880 + len(places) * 20  # behind two headers and the rows
    with open(path, "r+b") as file:
        for offset, count in places:
            file.seek(start + offset)
            file.write(numbers[:count].tobytes())
    if os.stat(path).st_blocks * 512 > 1 << 30:
        pytest.skip("this file system has no files with holes")
    small = str(tmp_path / "small.fits")
    write_table(small, bytes(20), [[(0, 1), (8, 3)]])
    subprocess.run([sys.executable, "-c", DELETE, path, small], check=True, timeout=100)
    found = torchfits.table.read(path, 1).to_pydict()
    assert found["N"] == [0, 2, 3]
    assert [len(v) for v in found["A0"]] == [3, 1_250_000, 20]
    assert all(v == numbers[: len(v)].tolist() for v in found["A0"])
    assert heap_size(path) == 4 * (3 + 1_250_000 + 20)
