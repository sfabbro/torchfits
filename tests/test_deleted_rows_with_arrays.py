"""Deleting rows of a table with arrays of variable length, whose heap closes its gaps."""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import torchfits

fits = pytest.importorskip("astropy.io.fits")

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
    if seed % 3 == 0:  # some rows with the same array
        for one, other in dice.integers(0, len(counts), (3, 2)):
            starts[one], counts[one] = starts[other], counts[other]
    size = int((starts + 4 * counts).max()) + 7
    heap = dice.integers(0, 1 << 20, size // 4 + 1, "u4").tobytes()[:size]
    lists = [list(zip(starts, counts))[n::columns] for n in range(columns)]
    places = [list(places) for places in zip(*lists)]
    path = str(tmp_path / "table.fits")
    write_table(path, heap, lists)
    left = arrays(path)
    while len(left["N"]) > 1:
        first = int(dice.integers(0, len(left["N"]) - 1))
        count = int(dice.integers(1, len(left["N"]) - first))
        torchfits.table.delete_rows(path, slice(first, first + count), hdu=1)
        for values in left.values():
            del values[first : first + count]
        del places[first : first + count]
        assert arrays(path) == left
        assert heap_size(path) == sum(4 * n for _, n in set(sum(places, [])))
        assert os.path.getsize(path) % 2880 == 0


def test_arrays_that_share_some_of_their_bytes(tmp_path):
    """They go on with it. Each of them got its own, if there was room for that."""
    path = str(tmp_path / "table.fits")
    heap = np.arange(100, dtype=">i4").tobytes()
    write_table(path, heap, [[(0, 20), (200, 10), (208, 10), (100, 8), (204, 2)]])
    left = arrays(path)["A0"]
    torchfits.table.delete_rows(path, slice(0, 1), hdu=1)
    assert arrays(path)["A0"] == left[1:]
    assert heap_size(path) == 32 + 48
    torchfits.table.delete_rows(path, slice(0, 1), hdu=1)
    assert arrays(path)["A0"] == left[2:]
    assert heap_size(path) == 32 + 44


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
delete, path, small, first, room = torchfits.table.delete_rows, *sys.argv[1:]
delete(small, slice(0, 1), hdu=1)  # so that everything is loaded
with open("/proc/self/status") as file:
    in_use = next(int(line.split()[1]) << 10 for line in file if "VmData" in line)
resource.setrlimit(resource.RLIMIT_DATA, (in_use + (int(room) << 20), -1))
delete(path, slice(int(first), int(first) + 1), hdu=1)
"""


def delete_with_little_memory(folder, path, row, room):
    """Delete this row in a program that gets so many megabytes for it."""
    small = str(folder / f"small-{room}.fits")
    write_table(small, bytes(20), [[(0, 1), (8, 3)]])
    command = [sys.executable, "-c", DELETE, path, small, str(row), str(room)]
    # With that, glibc does not set room apart for each thread.
    environment = {**os.environ, "MALLOC_ARENA_MAX": "1"}
    subprocess.run(command, check=True, timeout=100, env=environment)


@pytest.mark.skipif(sys.platform != "linux", reason="needs a limit of the memory")
@pytest.mark.parametrize("room", [8, 16, 24, 32, 64])
def test_little_memory_for_many_arrays(tmp_path, room):
    """The rows had moved already when there was no memory for the places of the arrays,
    so all rows had an array of another one."""
    path, rows = str(tmp_path / "table.fits"), 1_000_000
    heap = np.arange(rows, dtype=">i4").tobytes()
    write_table(path, heap, [[(0, 1)] * rows])
    with fits.open(path, mode="update", memmap=False) as file:
        start = file[1]._data_offset
    with open(path, "r+b") as file:
        table = np.memmap(file, ">i4", offset=start, shape=(rows, 3))
        table[:, 2] = 4 * np.arange(rows)
        table.flush()
    delete_with_little_memory(tmp_path, path, 5, room)
    found = torchfits.table.read(path, 1).to_pydict()
    assert found["N"] == [*range(5), *range(6, rows)]
    assert [v for (v,) in found["A0"]] == found["N"]
    # The gap can stay. The next one who has enough memory closes it.
    assert heap_size(path) == 4 * (rows - 1) or (
        heap_size(path) == 4 * rows and room < 64
    )
    torchfits.table.delete_rows(path, slice(0, 1), hdu=1)
    assert heap_size(path) == 4 * (rows - 2)
    found = torchfits.table.read(path, 1).to_pydict()
    assert [v for (v,) in found["A0"]] == [*range(1, 5), *range(6, rows)]


@pytest.mark.skipif(sys.platform != "linux", reason="needs a limit of the memory")
@pytest.mark.parametrize("gigabytes", [1, 5])
def test_a_heap_of_gigabytes(tmp_path, gigabytes):
    """Deleting a row took as much memory as the whole heap. Arrays that have no gap
    before them do not move at all."""
    path, size = str(tmp_path / "table.fits"), gigabytes << 30
    # The heap moves with the end of the rows, and then its holes take room.
    if shutil.disk_usage(tmp_path).free < size + (1 << 30):
        pytest.skip("the disk has no room for this file")
    # Nothing but holes, and the file system has to know that for this test.
    places = [
        (0, 3),
        (size // 2 - 6, 5),
        (size - 6_000_000, 1_250_000),
        (size - 80, 20),
    ]
    write_table(path, size, [places], letters="QQ")
    numbers = np.arange(1_250_000, dtype=">i4")
    start = 2 * 2880 + len(places) * 20  # behind two headers and the rows
    with open(path, "r+b") as file:
        for offset, count in places:
            file.seek(start + offset)
            file.write(numbers[:count].tobytes())
    if os.stat(path).st_blocks * 512 > 1 << 30:
        pytest.skip("this file system has no files with holes")
    delete_with_little_memory(tmp_path, path, 1, 200)
    found = torchfits.table.read(path, 1).to_pydict()
    assert found["N"] == [0, 2, 3]
    assert [len(v) for v in found["A0"]] == [3, 1_250_000, 20]
    assert all(v == numbers[: len(v)].tolist() for v in found["A0"])
    assert heap_size(path) == 4 * (3 + 1_250_000 + 20)
