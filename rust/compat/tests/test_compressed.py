"""Creating compressed images, and writing their tiles."""

import bz2
import ctypes
import gzip
import itertools
import math
import warnings
from ctypes import c_int, c_longlong, c_void_p

import numpy as np
import pytest
from astropy.io import fits
from both import Both, libraries
from test_plain_images import CODES, longs

RICE, GZIP, GZIP_2, PLIO, HCOMPRESS, BZIP2 = 11, 21, 22, 31, 41, 51
CODECS = [RICE, GZIP, GZIP_2, PLIO, HCOMPRESS, BZIP2]
KINDS = {"u1": 8, "i1": 10, "i2": 16, "u2": 20, "i4": 32, "u4": 40, "f4": -32, "f8": -64}
"""Types of images, by the type of their pixels in memory."""
NULLS = {"f4": -9.11912e-36, "f8": -9.1191291391491e-36}
"""Numbers that stand for NaN when CFITSIO writes."""


def picture(kind, shape, codec, chance):
    """Pixels with a sky, some noise, stars and a border without any noise."""
    y = np.arange(math.prod(shape)).reshape(shape)
    image = 1000 + 0.01 * y + chance.normal(size=shape) * chance.choice([1, 30], shape[:-1] + (1,))
    image[chance.random(shape) < 0.01] += 20000
    image[..., : shape[-1] // 7] = 0
    image[: shape[0] // 9] = 5
    if kind[0] == "f":
        return image.astype(kind)
    limits = np.iinfo(kind)
    if codec != PLIO:
        image -= 1200  # numbers without a sign wrap around
    return image.astype("i8").astype(kind) if limits.bits > 8 else image.astype("i8").astype("u1").view(kind)


def ask(both, codec, tile=None, level=4.0, method=1, seed=1):
    both.fits_set_compression_type(codec)
    both.fits_set_tile_dim(6, longs(*(tile or ()), *[0] * (6 - len(tile or ()))))
    both.fits_set_quantize_level(level)
    both.fits_set_quantize_method(method)
    both.fits_set_dither_seed(seed)


def create(both, pixels, shape=None):
    shape = shape or pixels.shape
    both.ffcrim(KINDS[pixels.dtype.str[1:]], len(shape), longs(*shape[::-1]))
    return both.status


def write(both, pixels, first=1, threads=1, progress=None, level=4.0):
    """Write the same pixels with both libraries, and give back the status."""
    kind, count = pixels.dtype.str[1:], pixels.size
    answers = []
    for library, handle in zip(libraries(), both.handles):
        status = c_int()
        mine = library is libraries()[1]
        if mine:
            call = library.functions.fits_write_pixels
            data = pixels.ctypes.data
            call(handle, CODES[kind], first, count, data, threads, progress, None, ctypes.byref(status))
        elif kind[0] == "f" and level and np.isnan(pixels).any():
            null = np.array([NULLS[kind]], kind)
            data = np.where(np.isnan(pixels), null, pixels).astype(kind)
            call = library.functions.ffppn
            call.argtypes = [c_void_p, c_int, c_longlong, c_longlong, c_void_p, c_void_p, c_void_p]
            call(handle, CODES[kind], first, count, data.ctypes.data, null.ctypes.data, ctypes.byref(status))
        else:
            data = pixels.copy()
            library.functions.ffppr(handle, CODES[kind], first, count, data.ctypes.data, ctypes.byref(status))
        library.messages()
        answers.append(status.value)
    assert answers[0] == answers[1]
    return answers[0]


def unpacked(path):
    """All HDUs of a file as cards and rows. In these, every array is a string of bytes, and nothing is packed."""
    data, at, hdus = path.read_bytes(), 0, []
    while at < len(data):
        start = at
        while data[at : at + 80].rstrip() != b"END":
            at += 80
        cards = [data[i : i + 80] for i in range(start, at, 80)]
        value = {card[:8].rstrip().decode(): card[10:].split(b"/")[0].strip().decode() for card in cards}
        cards = [card for card in cards if not card.startswith((b"PCOUNT", b"TFORM"))]
        at += 2880 - (at - start) % 2880
        if "TFIELDS" not in value:
            axes = [int(value[f"NAXIS{i + 1}"]) for i in range(int(value["NAXIS"]))]
            size = math.prod(axes) * abs(int(value["BITPIX"])) // 8 if axes else 0
            hdus.append((cards, data[at : at + size]))
            at += -(-size // 2880) * 2880
            continue
        width, count, size = (int(value[name]) for name in ("NAXIS1", "NAXIS2", "PCOUNT"))
        heap, end, rows = data[at + width * count :][:size], 0, []
        formats = [value[f"TFORM{i + 1}"].strip("'").split("(") for i in range(int(value["TFIELDS"]))]
        longest = [0] * len(formats)
        for i in range(count):
            row, cells = data[at + i * width :][:width], []
            for column, (form, *_) in enumerate(formats):
                cell, row = row[:8], row[8:]
                if form.strip() != "1D":
                    length, place = np.frombuffer(cell, ">i4").tolist()
                    longest[column] = max(longest[column], length)
                    if length:
                        length *= 2 if "I" in form else 1
                        assert place == end
                        end += length
                        cell = heap[place : place + length]
                        assert len(cell) == length
                        if cell.startswith(b"\x1f\x8b\x08"):
                            cell = gzip.decompress(cell)
                        elif cell.startswith(b"BZh9"):
                            cell = bz2.decompress(cell)
                cells.append(cell)
            rows.append(cells)
        assert end == size
        assert [f"{n})" for n in longest if n] == [
            part[1].strip() for part in formats if part[1:] and part[1][0] != "0"
        ]
        hdus.append((cards, [form for form, *_ in formats], rows))
        at += -(-(width * count + size) // 2880) * 2880
    return hdus


def compare(both, is_packed):
    """Close both files and compare them. What DEFLATE and BZIP2 make can differ, but not what comes out."""
    if not is_packed:
        both.close()
        return
    both.ffclos()
    both.handles = [None, None]
    theirs, ours = (unpacked(path) for path in both.paths)
    assert len(theirs) == len(ours)
    for one, other in zip(theirs, ours):
        assert one == other


def check(path, image, number=1):
    """What astropy reads is what was written, and it finds nothing wrong with the file."""
    with warnings.catch_warnings(), fits.open(path) as hdus:
        warnings.simplefilter("error")
        hdus.verify("exception")
        assert hdus[number].data.dtype.str[1:] == image.dtype.str[1:]
        np.testing.assert_array_equal(hdus[number].data, image)


def cases():
    for codec, kind in itertools.product(CODECS, KINDS):
        if kind[0] != "f":
            yield codec, kind, 4.0, 1
        elif codec in (GZIP, GZIP_2):
            yield codec, kind, 0.0, 1
        if kind[0] == "f" and codec != PLIO:
            yield from ((codec, kind, 4.0, method) for method in (-1, 1, 2))
            yield codec, kind, -0.7, 0


@pytest.mark.parametrize("codec, kind, level, method", list(cases()))
@pytest.mark.parametrize("shape, tile", [
    ((301,), None), ((70, 52), None), ((70, 52), (52, 16)), ((70, 52), (25, 33)), ((70, 52), (-1, -1)),
    ((3, 40, 36), (36, 1, 1)), ((3, 40, 36), (10, 40, 1)), ((9, 11, 12), (5, 1, 4)), ((9, 11, 12), (12, 5, 1)),
])  # fmt: skip
def test_images(tmp_path, codec, kind, level, method, shape, tile):
    """All codecs, types and ways to make integers of floats, in the first HDU and behind other images."""
    chance = np.random.default_rng(len(shape) + CODECS.index(codec))
    if codec == HCOMPRESS and tile is None:
        tile = (0, 16)
    is_packed = codec in (GZIP, GZIP_2, BZIP2) or kind[0] == "f"
    both = Both(tmp_path)
    both.create()
    both.compares_messages = False  # because torchfits has its own for HCOMPRESS_1
    ask(both, codec, tile, level, method, seed=9000)
    for number in range(3):
        image = picture(kind, shape, codec, chance)
        if number == 2 and kind[0] == "f":
            image[chance.random(shape) < 0.03] = np.nan
            image[chance.random(shape) < 0.001] = np.inf
        create(both, image)
        # HCOMPRESS_1 does not take all shapes, and PLIO_1 not all numbers.
        error = both.status or write(both, image, threads=number + 1, level=level)
        if error:
            break
        if not is_packed:
            both.members()
    both.fits_set_compression_type(0)
    both.ffcrim(8, 0, None)
    compare(both, is_packed)
    is_exact = kind[0] != "f" or level == 0
    if not error and is_exact and codec != BZIP2 and (codec, kind) != (PLIO, "u2"):
        check(both.paths[1], image, 3)


@pytest.mark.parametrize("codec", CODECS)
@pytest.mark.parametrize("kind", ["i2", "f4", "f8"])
@pytest.mark.parametrize("shape, tile, rows", [
    ((90, 41), (41, 16), [16, 48, 26]), ((88, 41), (20, 8), [40, 8, 40]), ((7, 20, 30), (30, 16, 1), [3, 1, 3]),
])  # fmt: skip
def test_bands(tmp_path, codec, kind, shape, tile, rows):
    """Bands of tiles one after the other, of which only the last one has floats that cannot become integers."""
    if codec == PLIO and kind != "i2":
        pytest.skip("PLIO_1 does not store floats")
    image = picture(kind, shape, codec, np.random.default_rng(shape))
    image[:9] = image[-9:] if shape[0] > 9 else image[:9]
    both = Both(tmp_path)
    both.create()
    ask(both, codec, tile, seed=-1)  # one that comes from the bytes of the first tile
    create(both, image)
    both.ffhdef(60)
    first = 0
    for count in rows:
        assert not write(both, image[first : first + count], 1 + first * math.prod(shape[1:]), threads=2)
        both.ffflus()
        first += count
    compare(both, codec in (GZIP, GZIP_2, BZIP2) or kind != "i2")


@pytest.mark.parametrize("kind", ["i2", "u2"])
@pytest.mark.parametrize("shape, tile", [((20, 32768), (0, 16)), ((32768, 5), (5, 32768))])
def test_the_longest_tiles_of_hcompress(tmp_path, kind, shape, tile):
    """CFITSIO adds these pixels in 32 bits, which are just enough for them."""
    limits = np.iinfo(kind)
    chance = np.random.default_rng(1)
    both = Both(tmp_path)
    both.create()
    ask(both, HCOMPRESS, tile)
    for image in (
        np.full(shape, limits.max, kind), np.full(shape, limits.min, kind),
        chance.integers(limits.min, limits.max, shape, kind, endpoint=True),
    ):  # fmt: skip
        create(both, image)
        assert not write(both, image, threads=2)
    compare(both, is_packed=False)
    check(both.paths[1], image, 3)


def test_no_longer_tiles_of_hcompress(tmp_path):
    """CFITSIO writes other numbers without an error. This library says so before anything is in the file."""
    ours = libraries()[1]
    status, handle, path = c_int(), c_void_p(), tmp_path / "a.fits"
    ours.functions.ffinit(ctypes.byref(handle), str(path).encode(), ctypes.byref(status))
    ours.functions.fits_set_compression_type(handle, HCOMPRESS, ctypes.byref(status))
    for kind, shape, error in (
        (16, (16, 32769), 413), (20, (16, 32769), 413), (16, (40000, 16), 413), (8, (16, 2**22 + 1), 413),
        (8, (16, 2**22), 0), (32, (16, 40000), 0), (-32, (16, 40000), 0),
    ):  # fmt: skip
        ours.functions.fits_set_tile_dim(handle, 6, longs(shape[1], shape[0], *[0] * 4), ctypes.byref(status))
        ours.functions.ffcrim(handle, kind, 2, longs(*shape[::-1]), ctypes.byref(status))
        assert status.value == error, (kind, shape)
        text = " ".join(map(str, ours.messages()))
        assert ("a side of more than" in text) == (error == 413)
        status.value = 0
        if error:
            continue
        pixels = np.ones(shape, {8: "u1", 32: "i4", -32: "f4"}[kind])
        call = ours.functions.fits_write_pixels
        call(
            handle, CODES[pixels.dtype.str[1:]], 1, pixels.size, pixels.ctypes.data, 1, None, None, ctypes.byref(status)
        )
        assert not status.value, ours.messages()
    ours.functions.ffclos(handle, ctypes.byref(status))
    assert not status.value
    with fits.open(path, disable_image_compression=True) as file:
        assert [hdu.header.get("ZBITPIX") for hdu in file] == [None, 8, 32, -32]


@pytest.mark.parametrize("kind, codec", [("i4", BZIP2), ("f4", RICE), ("f4", GZIP_2)])
@pytest.mark.parametrize("threads", [1, 3])
def test_large_images(tmp_path, kind, codec, threads):
    """Enough tiles for a heap that is written in parts, and that moves when one of the last tiles needs a column."""
    image = np.random.default_rng(1).normal(size=(3000, 1100)).astype("f4") * 1000
    image = image.astype(kind)
    image[2800] = 3
    both = Both(tmp_path)
    both.create()
    ask(both, codec)
    create(both, image)
    assert not write(both, image, threads=threads)
    compare(both, codec == BZIP2 or kind == "f4")


def test_progress(tmp_path):
    """Whoever watches hears about every tile, in bands too."""
    heard = []
    watch = ctypes.CFUNCTYPE(None, c_void_p, c_longlong, c_longlong)(lambda _, *numbers: heard.append(numbers))
    image = picture("i2", (300, 400), RICE, np.random.default_rng(1))
    with Both(tmp_path) as both:
        both.create()
        ask(both, RICE, (400, 7))
        create(both, image)
        write(both, image[:140], threads=2, progress=watch)
        write(both, image[140:], 140 * 400 + 1, progress=watch)
    assert heard == [(20, 0), *[(0, 1)] * 20, (23, 0), *[(0, 1)] * 23]


@pytest.mark.parametrize("wrong", [
    (1, (10, 40), "f4"), (1, (9, 40), "i2"), (11, (10, 40), "i2"), (801, (10, 40), "i2"), (1, (50, 40), "i2"),
    (0, (10, 40), "i2"), (-(2**63), (10, 40), "i2"), (2**63 - 1, (10, 40), "i2"), (1, (10, 40), "i8"),
])  # fmt: skip
def test_pixels_that_do_not_fit(tmp_path, wrong):
    """Other types, parts of tiles, tiles that are not the next ones, and more pixels than the image has."""
    first, shape, kind = wrong
    ours, path = libraries()[1].functions, tmp_path / "file.fits"
    handle, status = c_void_p(), c_int()

    def call(name, *arguments):
        status.value = 0
        return getattr(ours, name)(handle, *arguments, ctypes.byref(status))

    ours.ffdkinit(ctypes.byref(handle), str(path).encode(), ctypes.byref(status))
    call("fits_set_compression_type", RICE)
    call("fits_set_tile_dim", 2, longs(40, 10))
    call("ffcrim", 16, 2, longs(40, 40))
    assert call("fits_write_pixels", CODES["i2"], 1, 0, None, 1, None, None) == 0
    pixels = np.zeros(shape, kind)
    for _ in range(2):  # and nothing works after an error
        assert call("fits_write_pixels", CODES[kind], first, pixels.size, pixels.ctypes.data, 1, None, None) in (
            410,
            413,
        )
        first, pixels, kind = 1, np.zeros((10, 40), "i2"), "i2"
        if status.value == 410:
            break
    assert call("ffclos") == 0
    libraries()[1].messages()


def test_no_compression(tmp_path):
    """With NOCOMPRESS, CFITSIO writes tiles that only its own tests need, and we write a plain image."""
    path, image = tmp_path / "file.fits", picture("i2", (30, 40), RICE, np.random.default_rng(1))
    ours, handle, status = libraries()[1].functions, c_void_p(), ctypes.byref(c_int())
    ours.ffdkinit(ctypes.byref(handle), bytes(path), status)
    ours.fits_set_compression_type(handle, -1, status)
    ours.ffcrim(handle, 16, 2, longs(40, 30), status)
    ours.fits_write_pixels(handle, CODES["i2"], 1, image.size, image.ctypes.data, 1, None, None, status)
    assert ours.ffclos(handle, status) == 0
    check(path, image, 0)
