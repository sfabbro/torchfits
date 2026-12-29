"""Rows, pixels and arrays that are more than 4 GiB away from the beginning of their file. The files are nearly empty, so
that they take no room on the disk. CFITSIO reads what we have written."""

import fitsio
import numpy as np
import pytest

import torchfits
from test_odd_files import EMPTY, block, cards
from test_odd_files import table as header_of_table
from torchfits import table

torch = pytest.importorskip("torch")

FIELDS = np.dtype([("A", ">i4"), ("E", ">f4"), ("D", ">f8")])
BEHIND = np.arange(6, dtype="f4").reshape(2, 3)
IMAGE = cards(
    "XTENSION= 'IMAGE   '",
    "BITPIX  =                  -32",
    "NAXIS   =                    2",
    "NAXIS1  =                    3",
    "NAXIS2  =                    2",
    "PCOUNT  =                    0",
    "GCOUNT  =                    1",
)


def same(found, expected):
    """The same numbers, whatever the order of their bytes is."""
    found, expected = np.asarray(found), np.asarray(expected)
    return found.shape == expected.shape and np.array_equal(found, expected)


def write_places(path, start, places, size, end=b""):
    """A file with bytes at a few places behind `start`, `size` bytes in all, and with `end` in the next record."""
    with open(path, "wb") as file:
        file.write(start)
        for place, content in places:
            file.seek(len(start) + place)
            file.write(content)
        file.truncate(-(-(len(start) + size) // 2880) * 2880)
        file.seek(0, 2)
        file.write(end)
    return str(path)


def columns(*formats):
    names = zip("AED", formats, strict=False)
    lines = [(f"TTYPE{n}  = '{name:8}'", f"TFORM{n}  = '{form:8}'") for n, (name, form) in enumerate(names, 1)]
    return [f"TFIELDS = {len(formats):20}", *sum(lines, ())]


def test_rows(tmp_path):
    count = 300_000_007
    numbers = np.array([0, 1, 2**28 - 1, 2**28, 2**28 + 1, count - 2, count - 1])
    filled = np.zeros(len(numbers), FIELDS)
    filled["A"], filled["E"], filled["D"] = numbers, numbers / 7, numbers / 3
    path = write_places(
        tmp_path / "a.fits",
        EMPTY + header_of_table("BINTABLE", 16, count, *columns("1J", "1E", "1D")),
        [(16 * number, row.tobytes()) for number, row in zip(numbers.tolist(), filled, strict=True)],
        16 * count,
        IMAGE + block(BEHIND.astype(">f4").tobytes()),
    )

    def check(first, last):
        with fitsio.FITS(path) as file:
            expected = file[1][first:last]
            assert same(file[2].read(), BEHIND)
        part = slice(first, last)
        for found in (
            table.read(path, 1, row_slice=part),
            table.read_torch(path, 1, row_slice=part),
            torchfits.read(path, 1, start_row=first + 1, num_rows=last - first),
            next(iter(table.scan(path, 1, row_slice=part))),
        ):
            assert all(same(found[name], expected[name]) for name in "AED")
        return expected

    for first in (0, 2**28 - 3, count - 5):
        check(first, first + 5)
    assert same(table.read(path, 1, columns=["A"], rows=numbers.tolist())["A"], numbers)
    end = slice(count - 1_000_000, count)
    assert same(table.read(path, 1, columns=["A"], where="D > 0", row_slice=end)["A"], numbers[-2:])
    assert same(torchfits.read(path, 2), BEHIND)

    new = {"A": np.array([5, 6, 7], "i4"), "E": np.ones(3, "f4"), "D": np.arange(3) + 0.25}
    table.update_rows(path, new, slice(count - 5, count - 2))
    assert same(check(count - 6, count)["A"], [0, 5, 6, 7, count - 2, count - 1])
    table.append_rows(path, {name: np.tile(values, 100) for name, values in new.items()})
    assert same(check(count - 1, count + 300)["A"], [count - 1, *[5, 6, 7] * 100])
    table.insert_rows(path, new, row=count)
    assert same(check(count - 1, count + 303)["A"], [count - 1, *[5, 6, 7] * 101])
    table.delete_rows(path, slice(count + 1, count + 302))
    assert same(check(count - 1, count + 2)["A"], [count - 1, 5, 7])


def test_more_rows_than_32_bits_can_count(tmp_path):
    count = 2**32 + 100
    numbers = [0, 2**31 - 1, 2**31, 2**32 - 1, 2**32, count - 1]
    start = EMPTY + header_of_table("BINTABLE", 1, count, *columns("1B"))
    path = write_places(tmp_path / "a.fits", start, [(number, b"\7") for number in numbers], count)
    for first in (2**31 - 2, 2**32 - 3, count - 4):
        with fitsio.FITS(path) as file:
            expected = file[1]["A"][first : first + 4]
        part = slice(first, first + 4)
        assert expected.any()
        assert same(table.read(path, 1, row_slice=part)["A"], expected)
        assert same(table.read_torch(path, 1, row_slice=part)["A"], expected)
        assert same(torchfits.read(path, 1, start_row=first + 1, num_rows=4)["A"], expected)
    assert same(table.read(path, 1, rows=numbers)["A"], [7] * 6)
    assert same(table.read(path, 1, where="A == 7", row_slice=slice(2**32 - 9, None))["A"], [7] * 3)
    table.append_rows(path, {"A": np.array([1, 2, 3], "u1")})
    table.update_rows(path, {"A": np.array([8, 9], "u1")}, slice(2**32 - 1, 2**32 + 1))
    table.delete_rows(path, slice(count, count + 2))
    with fitsio.FITS(path) as file:
        assert file[1].get_nrows() == count + 1
        assert same(file[1]["A"][count - 2 : count + 1], [0, 7, 3])
        assert same(file[1]["A"][2**32 - 2 : 2**32 + 2], [0, 8, 9, 0])


@pytest.mark.parametrize("letter, size", [("P", 2**31 + 9_000), ("P", 2**32 - 8), ("Q", 2**33)])
def test_arrays_far_away_in_the_heap(tmp_path, letter, size):
    """Places of 32 bits have no sign."""
    random, cell = np.random.default_rng(1), ">u4" if letter == "P" else ">u8"
    arrays = [random.random(n).astype("f4") for n in random.integers(1, 20, 200)]
    ends = size - np.cumsum([array.nbytes for array in arrays[100:]])
    begins = np.cumsum([0, *[array.nbytes for array in arrays[:99]]])
    places = np.array([*begins, *ends])
    rows = np.zeros(200, [("A", ">i4"), ("E", cell, 2)])
    rows["A"], rows["E"] = np.arange(200), np.stack([[len(array) for array in arrays], places], 1)
    start = header_of_table("BINTABLE", rows.itemsize, 200, *columns("1J", f"1{letter}E(19)"), heap=size)
    content = [(place, array.astype(">f4").tobytes()) for place, array in zip(places.tolist(), arrays, strict=True)]
    # The rows are not a whole record, and the heap begins right behind them.
    path = write_places(tmp_path / "a.fits", EMPTY + start + rows.tobytes(), content, size)

    def check(found, expected):
        assert len(found) == len(expected)
        assert all(same(np.asarray(array, "f4"), other) for array, other in zip(found, expected, strict=True))

    check(table.read(path, 1)["E"].to_pylist(), arrays)
    check(table.read(path, 1, row_slice=slice(90, 200))["E"].to_pylist(), arrays[90:])
    check(table.read(path, 1, where="A > 150")["E"].to_pylist(), arrays[151:])
    check(list(table.read_torch(path, 1)["E"]), arrays)
    with fitsio.FITS(path, vstorage="object") as file:
        check(list(file[1]["E"][95:105]), arrays[95:105])


def test_pixels(tmp_path):
    width, height, side = 60_000, 30_000, 40
    start = cards(
        "SIMPLE  =                    T",
        "BITPIX  =                  -32",
        "NAXIS   =                    2",
        f"NAXIS1  = {width:20}",
        f"NAXIS2  = {height:20}",
    )
    corners = [(0, 0), (height // 2, 17), (17_895, 41_820), (height - side, width - side)]
    pixels = np.random.default_rng(1).random((len(corners), side, side)).astype("f4")
    content = [
        (4 * ((y + row) * width + x), line.astype(">f4").tobytes())
        for (y, x), cutout in zip(corners, pixels, strict=True)
        for row, line in enumerate(cutout)
    ]
    path = write_places(tmp_path / "a.fits", start, content, 4 * width * height)
    with fitsio.FITS(path) as file:
        assert same([file[0][y : y + side, x : x + side] for y, x in corners], pixels)
    assert same([torchfits.read_subset(path, 0, x, y, x + side, y + side) for y, x in corners], pixels)
    assert same(torchfits.read_cutouts(path, 0, [(x, y) for y, x in corners], side), pixels)
    outside = torchfits.read_cutouts(path, 0, [(width - 20, height - 20)], side, fill=-1.0)[0]
    assert same(outside[:20, :20], pixels[-1][20:, 20:]) and (outside[20:] == -1).all()
    with torchfits.open_image(path, 0) as image:
        assert same(image.cutouts(corners, side, side), pixels)
    torchfits.write_subset(path, torch.as_tensor(pixels[0]), (height - 50, width - 50))
    with fitsio.FITS(path) as file:
        assert same(file[0][height - 50 : height - 10, width - 50 : width - 10], pixels[0])
        assert same(file[0][height - 10 : height, width - 40 : width], pixels[-1][30:])
