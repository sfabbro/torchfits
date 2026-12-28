"""The encoders against CFITSIO: every byte of every codec, or what comes out of GZIP and BZIP2, and every number in the
row of a tile.

This needs the source of CFITSIO, see rust/compat/tests/reference.py.
"""

import bz2
import ctypes as C
import gzip
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

RUST = Path(__file__).resolve().parents[2] / "rust"
sys.path.insert(0, str(RUST / "compat" / "tests"))
import reference

pytestmark = pytest.mark.skipif("CFITSIO_TREE" not in os.environ, reason="CFITSIO_TREE is not set")

CODECS = {"RICE_1": 11, "GZIP_1": 21, "GZIP_2": 22, "PLIO_1": 31, "HCOMPRESS_1": 41, "BZIP2_1": 51}
#        type: (BITPIX of the image, type of the pixels), as in fitsio.h
TYPES = {
    "u1": (8, 11),
    "i1": (10, 12),
    "i2": (16, 21),
    "u2": (20, 20),
    "i4": (32, 31),
    "u4": (40, 30),
    "f4": (-32, 42),
    "f8": (-64, 82),
}
NULLS = {"f4": -9.11912e-36, "f8": -9.1191291391491e-36}  # FLOATNULLVALUE and DOUBLENULLVALUE
ROW = np.dtype([("len", "u8"), ("scale", "f8"), ("zero", "f8"), ("is_gzip", "i4"), ("blank", "i4")])


@pytest.fixture(scope="session")
def ours():
    build = "cargo build --quiet --release --package torchfits-tiles --example encoders"
    subprocess.run(build.split(), cwd=RUST, check=True)
    target = Path(os.environ.get("CARGO_TARGET_DIR", RUST / "target"))
    library = C.CDLL(str(target / "release" / "examples" / "libencoders.so"))
    library.encode.restype, library.encode_image.restype = C.c_size_t, C.c_int64
    library.estimate.restype = C.c_double
    return library


@pytest.fixture(scope="session")
def cfitsio():
    library = C.CDLL(str(reference.build()))
    library.fits_init_cfitsio()
    return library


def pointer(array):
    return array.ctypes.data_as(C.c_void_p)


# ---- the codecs alone ------------------------------------------------------------------------------------------------


def hostile(rng, dtype, n):
    """Noise of any width, constants, steps, runs, single pixels and extremes."""
    info = np.iinfo(dtype)
    match rng.integers(8):
        case 0:
            pixels = np.full(n, rng.integers(info.min, info.max, endpoint=True))
        case 1:
            pixels = np.where(np.arange(n) % 2, info.min, info.max)
        case 2:
            pixels = rng.integers(info.min, info.max, n, endpoint=True)
        case 3:
            pixels = rng.normal(0, 2 ** rng.uniform(0, info.bits), n)
        case 4:
            pixels = np.where(rng.random(n) < 0.05, rng.integers(info.min, info.max, n, endpoint=True), 5)
        case 5:
            values = rng.integers(0, 2 ** int(rng.integers(1, info.bits)), n + 1)
            pixels = np.repeat(values, rng.integers(1, rng.choice([3, 40, 9000]), n + 1))[:n]
        case 6:
            pixels = np.cumsum(rng.integers(-5, 6, n))
        case _:
            pixels = rng.normal(rng.normal(0, 1000), 10 ** rng.uniform(0, 3), n)
    return pixels.clip(info.min, info.max).astype(dtype)


def encoded(ours, kind, pixels, rows=1, scale=0):
    out = np.zeros(pixels.size * 12 + 5000, "u1")
    n = ours.encode(kind, pointer(pixels), C.c_size_t(pixels.size), C.c_size_t(rows), scale, pointer(out))
    return out[:n].tobytes()


@pytest.mark.parametrize("bits, name", [(8, "fits_rcomp_byte"), (16, "fits_rcomp_short"), (32, "fits_rcomp")])
def test_rice(ours, cfitsio, bits, name):
    rng = np.random.default_rng(bits)
    for n in [*range(1, 71), *rng.integers(1, 5000, 2000)]:
        pixels = hostile(rng, f"i{bits // 8}", int(n))
        out = np.zeros(n * 5 + 100, "u1")
        size = getattr(cfitsio, name)(pointer(pixels), int(n), pointer(out), out.size, 32)
        assert size > 0
        assert encoded(ours, bits, pixels) == out[:size].tobytes(), (n, pixels)


def lost_pixels(pixels):
    """How many pixels CFITSIO loses: those after 4095 zeros, or a multiple of them, that differ from the next one. It
    also loses those that are too large for PLIO_1."""
    values = np.maximum(pixels, 0)
    starts = np.flatnonzero(np.diff(values, prepend=-1))
    lengths = np.diff(starts, append=values.size)
    zeros = values[starts] == 0
    return int((zeros[:-1] & (lengths[:-1] % 4095 == 0) & (lengths[1:] == 1)).sum())


def test_plio(ours, cfitsio):
    rng, lost = np.random.default_rng(1), 0
    for n in [*range(1, 71), *rng.integers(1, 20000, 1500)]:
        pixels = hostile(rng, "i4", int(n))
        if rng.random() < 0.7:
            pixels &= 0xFFFFFF
        if rng.random() < 0.1:
            pixels[:] = 0
            pixels[4095 * rng.integers(0, 3, 2) % n] = 7
        list_, back = np.zeros(n * 3 + 100, "i2"), np.zeros(n, "i4")
        size = cfitsio.pl_p2li(pointer(pixels), 1, pointer(list_), int(n))
        stream = encoded(ours, 0, pixels)
        if count := lost_pixels(pixels):
            lost += 1
            assert len(stream) == 2 * (size + count)
        else:
            assert stream == list_[:size].byteswap().tobytes(), (n, pixels)
        if pixels.max() < 1 << 24:
            words = np.frombuffer(stream, ">i2").astype("i2")
            assert cfitsio.pl_l2pi(pointer(words), C.c_size_t(words.size), 1, pointer(back), int(n)) == n
            assert (back == np.maximum(pixels, 0)).all()
    assert lost > 10


@pytest.mark.parametrize("wide", [False, True])
def test_hcompress(ours, cfitsio, wide):
    rng = np.random.default_rng(wide)
    for i in range(3000):
        rows, columns = (int(n) for n in rng.integers(1, rng.choice([6, 40, 300]), 2))
        # CFITSIO reads outside of a table when a coefficient has more than 28 bits, which 16-bit pixels never have.
        pixels = hostile(rng, "i4" if wide else "i2", rows * columns).astype("i4")
        scale = int(rng.choice([0, 0, 1, 2, 3, 10, 1000, 100000]))
        out, size, status = np.zeros(pixels.size * 12 + 5000, "u1"), C.c_long(pixels.size * 12 + 5000), C.c_int(0)
        name, copy = ("fits_hcompress64", pixels.astype("i8")) if wide else ("fits_hcompress", pixels.copy())
        getattr(cfitsio, name)(pointer(copy), columns, rows, scale, pointer(out), C.byref(size), C.byref(status))
        assert status.value == 0
        stream = encoded(ours, -64 if wide else -32, pixels, rows, scale)
        assert stream == out[: size.value].tobytes(), (i, rows, columns, scale)


@pytest.mark.parametrize("dtype", ["f4", "i4"])
def test_noise(ours, cfitsio, dtype):
    """CFITSIO takes differences for new ones that it left behind in the rows before, in an order of its own."""
    rng, is_float, least = np.random.default_rng(5), dtype == "f4", 0
    for i in range(4000):
        shape = rows, columns = int(rng.integers(1, 12)), int(rng.integers(1, rng.choice([30, 300, 3000])))
        if is_float:
            pixels = random_floats(rng, dtype, shape)
            if rng.random() < 0.5:  # With infinities, some differences are NaN.
                pixels[np.isinf(pixels)] = 0
        else:
            pixels = hostile(rng, dtype, rows * columns).reshape(shape) >> np.array(rng.integers(0, 32), dtype)
        for row in range(rows):
            if rng.random() < 0.3:  # equal neighbours
                start = rng.integers(columns)
                pixels[row, start : start + rng.integers(1, 40)] = pixels[row, start]
        null = C.c_float(-9) if is_float else 0
        pixels[pixels == -9] = 0
        copy = np.where(np.isnan(pixels), -9, pixels).astype(dtype)
        noises, status = [C.c_double() for _ in range(3)], C.c_int(0)
        getattr(cfitsio, "fits_img_stats_float" if is_float else "fits_img_stats_int")(
            pointer(copy), C.c_long(columns), C.c_long(rows), int(is_float), null, *[None] * 6, *map(C.byref, noises),
            C.byref(status),
        )  # fmt: skip
        assert status.value == 0
        second, third, fifth = (noise.value for noise in noises)
        expected = second if second != 0 and second < third else third
        expected = fifth if fifth != 0 and fifth < expected else expected
        found = ours.estimate(pointer(pixels), C.c_size_t(pixels.size), C.c_size_t(columns), is_float)
        # When the median of a row is NaN, it depends on the C library which row is in the middle.
        is_defined = not np.isnan([second, third, fifth]).any()
        assert found == expected or not is_defined, (i, shape, found, second, third, fifth)
        least += second == expected
    assert least > 500


# ---- whole images ----------------------------------------------------------------------------------------------------


def our_tiles(ours, pixels, codec, tile, level=4.0, dither=1, seed=1, scale=0.0, threads=1):
    """The shape of the tiles, and the row of each. None means an error."""
    axes, wanted = pixels.ndim, np.array(tile if tile is not None else [0] * pixels.ndim, "u8")
    pixels = np.ascontiguousarray(pixels)
    out, rows = np.zeros(pixels.nbytes * 12 + 5000 * pixels.size + 5000, "u1"), np.zeros(pixels.size, ROW)
    kind = pixels.dtype.str[1:]
    shape = np.array(pixels.shape, "u8")
    count = ours.encode_image(
        CODECS[codec], C.c_float(scale), C.c_float(level), dither, C.c_size_t(seed), TYPES[kind][0], pointer(pixels),
        C.c_size_t(axes), pointer(shape), pointer(wanted), C.c_size_t(threads), pointer(out), pointer(rows),
    )  # fmt: skip
    if count < 0:
        return None
    ends = np.cumsum(rows["len"][:count])
    data = [out[end - n : end].tobytes() for end, n in zip(ends.tolist(), rows["len"].tolist())]
    return wanted.tolist(), [(*row, bytes_) for row, bytes_ in zip(rows[:count].tolist(), data)]


class File:
    """A file that CFITSIO writes. Every call adds the handle and the status."""

    def __init__(self, library, path):
        self.library, self.handle, self.status = library, C.c_void_p(), C.c_int(0)
        library.ffinit(C.byref(self.handle), f"!{path}".encode(), C.byref(self.status))
        assert self.status.value == 0

    def __getattr__(self, name):
        return lambda *arguments: getattr(self.library, name)(self.handle, *arguments, C.byref(self.status))

    def close(self):
        self.status.value = 0
        self.ffclos()
        self.library.ffcmsg()

    def number(self, keyword):
        value = C.c_longlong()
        self.ffgkyjj(keyword.encode(), C.byref(value), None)
        assert self.status.value == 0, keyword
        return value.value

    def column(self, name):
        found, status = C.c_int(0), C.c_int(0)
        self.library.ffgcno(self.handle, 0, name.encode(), C.byref(found), C.byref(status))
        return found.value


def cfitsio_tiles(cfitsio, path, pixels, codec, tile, level=4.0, dither=1, seed=1, scale=0.0):
    kind, axes = pixels.dtype.str[1:], pixels.ndim
    bitpix, datatype = TYPES[kind]
    file = File(cfitsio, path)
    file.fits_set_compression_type(CODECS[codec])
    file.fits_set_tile_dim(axes, pointer(np.array(tile[::-1], "i8")))
    file.fits_set_quantize_level(C.c_float(level))
    file.fits_set_quantize_method(dither or -1)
    file.fits_set_dither_seed(seed)
    file.fits_set_hcomp_scale(C.c_float(scale))
    shape = np.array(pixels.shape[::-1], "i8")
    file.ffcrim(bitpix, axes, pointer(shape))
    write = file.fits_write_compressed_img
    everything = datatype, pointer(np.ones(axes, "i8")), pointer(shape)
    if (is_missing := np.isnan(pixels)).any() and level:
        # torchfits does this. CFITSIO knows the number for missing pixels only after the first time.
        null = np.array(NULLS[kind], kind)
        pixels = np.where(is_missing, null, pixels)
        for _ in range(2):
            write(*everything, 1, pointer(pixels), pointer(null))
    else:
        write(*everything, 0, pointer(pixels), None)
    if file.status.value:
        file.close()
        return None
    shape_of_tiles = [file.number(f"ZTILE{axes - axis}") for axis in range(axes)]
    compressed, packed = file.column("COMPRESSED_DATA"), file.column("GZIP_COMPRESSED_DATA")
    scales, zeros = file.column("ZSCALE"), file.column("ZZERO")
    rows = []
    for row in range(1, file.number("NAXIS2") + 1):
        n, offset, scaling = C.c_longlong(0), C.c_longlong(), [C.c_double(1), C.c_double(0)]
        for column in filter(None, (compressed, packed)):
            file.ffgdesll(column, C.c_longlong(row), C.byref(n), C.byref(offset))
            if n.value:
                break
        data = np.zeros(n.value, "i2" if codec == "PLIO_1" and column == compressed else "u1")
        read, null = (file.ffgcvi, C.c_short(0)) if data.dtype == "i2" else (file.ffgcvb, C.c_ubyte(0))
        read(column, C.c_longlong(row), C.c_longlong(1), n, null, pointer(data), None)
        for number, place in zip(scaling, (scales, zeros)):
            if place:
                one = C.c_longlong(1)
                file.ffgcvd(place, C.c_longlong(row), one, one, C.c_double(0), C.byref(number), None)
        assert file.status.value == 0
        data = data.byteswap().tobytes() if data.dtype == "i2" else data.tobytes()
        rows.append((len(data), scaling[0].value, scaling[1].value, int(column == packed), data))
    file.close()
    return shape_of_tiles, rows


def random_floats(rng, dtype, shape):
    noise, info = 10 ** rng.uniform(-3, 4), np.finfo(dtype)
    pixels = rng.normal(rng.normal(0, 1000), noise, shape)
    match rng.integers(10):
        case 0:
            pixels = pixels.round()
        case 1:
            pixels = (pixels / noise).round() * noise
        case 2:
            pixels[...] = pixels.flat[0]
        case 3:
            pixels[: shape[0] // 2] = 0
        case 4:
            pixels *= info.max / 10 ** rng.uniform(3, 12)
        case 5:
            pixels = np.where(rng.random(shape) < 0.01, 1e9 * pixels, pixels)
        case 6:
            pixels = np.where(rng.random(shape) < rng.choice([0.01, 0.6]), 0, pixels)
        case 7:
            pixels *= float(info.smallest_subnormal) * 10 ** rng.uniform(0, 4)
    with np.errstate(over="ignore"):
        pixels = pixels.astype(dtype)
    match rng.integers(6):
        case 0:
            pixels[rng.random(shape) < rng.choice([0.001, 0.1, 0.9])] = np.nan
        case 1:
            pixels[: rng.integers(shape[0]) + 1] = np.nan
        case 2:
            pixels.flat[rng.integers(pixels.size)] = rng.choice([np.inf, -np.inf, -0.0])
    return pixels


def random_image(rng, codec, dtype):
    axes = int(rng.choice([1, 2, 2, 2, 3, 4]))
    shape = tuple(int(n) for n in rng.integers(1, {1: 5000, 2: 130, 3: 25, 4: 9}[axes], axes))
    if axes == 2 and rng.random() < 0.2:
        shape = int(rng.integers(1, 7)), int(rng.integers(1, 3000))
    if codec == "HCOMPRESS_1":
        shape = tuple(n + 3 for n in shape)
    tile = [int(rng.choice([1, n, n, n + 5, rng.integers(1, n + 1)])) for n in shape]
    if codec == "HCOMPRESS_1" and axes > 1 and rng.random() < 0.95:
        sides = rng.permutation(axes)
        tile = [max(4, n) if axis in sides[:2] else 1 for axis, n in enumerate(tile)]
    if dtype[0] == "f":
        return random_floats(rng, dtype, shape), tile
    pixels = hostile(rng, f"i{dtype[1]}", int(np.prod(shape))).view(dtype).reshape(shape)
    if codec == "PLIO_1" and rng.random() < 0.95:
        most = {"i1": -1, "u2": -1, "i2": 0x7FFF}.get(dtype, 0xFFFFFF)
        pixels = pixels & np.array(most).astype(dtype)
        if dtype == "u4":
            pixels |= np.array(1 << 31, "u4")
    return pixels, tile


def keeps(pixels, tile, number, row):
    """Whether a tile has its floats as they are, although CFITSIO makes steps between them. It loses them, because the
    largest one is so close to the end of the numbers of this type that a reader comes to infinite ones on its way."""
    _, scale, zero, is_gzip, _, data = row
    places = np.unravel_index(number, [-(-n // side) for n, side in zip(pixels.shape, tile)])
    part = pixels[tuple(slice(i * side, (i + 1) * side) for i, side in zip(places, tile))]
    if (scale, zero, is_gzip) != (0, 0, 1) or not np.nanmax(np.abs(part)) > np.finfo(pixels.dtype).max / 2**40:
        return False
    found = np.frombuffer(gzip.decompress(data), pixels.dtype.newbyteorder(">"))
    return np.array_equal(found, part.ravel(), equal_nan=True)


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("codec", CODECS)
def test_images(ours, cfitsio, codec, dtype, tmp_path):
    rng = np.random.default_rng([len(codec), CODECS[codec], *dtype.encode()])
    compared = plain = kept = 0
    for i in range(250):
        pixels, tile = random_image(rng, codec, dtype)
        options = {
            "level": float(rng.choice([4, 4, 16, 0.5, 0, -0.01, -10, -1e-3, -1e30])),
            "dither": int(rng.integers(0, 2 if codec == "HCOMPRESS_1" else 3)),
            "seed": int(rng.choice([1, 77, 9999, 10000])),
            "scale": float(rng.choice([0, 0, 1, 2.5, -7])),
        }
        if codec == "PLIO_1" and dtype[0] != "f" and lost_pixels(pixels.astype("i8").ravel()):
            continue
        case = (i, pixels.shape, tile, options)
        expected = cfitsio_tiles(cfitsio, tmp_path / "file.fits", pixels, codec, tile, **options)
        found = our_tiles(ours, pixels, codec, tile, threads=int(rng.integers(1, 4)), **options)
        if expected is None:
            # CFITSIO makes steps for a tile, and finds that PLIO_1 has no place for so many.
            assert found is None or any(keeps(pixels, found[0], *one) for one in enumerate(found[1])), case
            continue
        assert found is not None, case
        compared += 1
        assert found[0] == expected[0] and len(found[1]) == len(expected[1]), case
        has_missing = False
        for number, ((_, scale, zero, is_gzip, blank, data), row) in enumerate(zip(found[1], expected[1])):
            assert blank in (0, -2147483647)
            has_missing |= blank != 0
            if row[1:4] != (scale, zero, is_gzip) and keeps(pixels, found[0], number, found[1][number]):
                kept += 1
                continue
            assert np.array([scale, zero]).tobytes() == np.array(row[1:3]).tobytes(), (*case, number, scale, zero, row)
            assert is_gzip == row[3], (*case, number)
            if codec.startswith("GZIP") or is_gzip:
                assert gzip.decompress(data) == gzip.decompress(row[4]), (*case, number)
            elif codec == "BZIP2_1":
                assert bz2.decompress(data) == bz2.decompress(row[4]), (*case, number)
            elif codec == "HCOMPRESS_1" and row[4][10:14] == b"\x7f\xff\xff\xff":
                # CFITSIO on ARM, with a scale that no int can hold. This library does what x86 does, and loses nothing.
                assert data[10:14] == b"\x80\x00\x00\x00", (*case, number)
            else:
                assert data == row[4], (*case, number)
            plain += is_gzip
        assert has_missing == (dtype[0] == "f" and options["level"] != 0 and bool(np.isnan(pixels).any())), case
    assert compared > 60
    assert plain > 0 or dtype[0] != "f"
    assert kept > 0 or dtype != "f8"


def test_bzip2_blocks(ours):
    """A tile may take several blocks, and the sizes are those of the library that others use."""
    rng = np.random.default_rng(1)
    for n in [79983, 79984, 79985, 100000, 159984, 720000, 1100000]:
        noise = rng.integers(0, 256, n, "u1")
        for pixels in noise, np.repeat(noise, 4)[:n]:
            [row] = our_tiles(ours, pixels, "BZIP2_1", [n])[1]
            assert bz2.decompress(row[-1]) == pixels.tobytes(), n
            assert len(row[-1]) < 1.02 * len(bz2.compress(pixels.tobytes(), 9)) + 10, n
