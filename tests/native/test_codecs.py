"""Every codec and images without compression against CFITSIO: random files, what CFITSIO cannot read, and damage."""

import bz2
import contextlib
import functools
import gzip
import itertools
import os
import re
import resource
import struct
import subprocess
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fitsio
import numpy as np
import pytest
from astropy.io import fits

import torchfits
from gate.batches import same_bits
from gate.probes import _cfitsio_image as cfitsio
from torchfits import _native
from torchfits._image.core import library

open_image = functools.partial(torchfits.open_image, framework="numpy")

CODECS = ("RICE_1", "GZIP_1", "GZIP_2", "PLIO_1", "HCOMPRESS_1")
INTEGERS = ("u1", "i2", "u2", "i4", "u4")
SPECIAL = np.array([0.0, -0.0, 1e-45, -3e-39, 3e38, np.inf, -np.inf, np.nan])
UNSIGNED = 1 << 63  # BZERO of unsigned 64-bit integers


@contextlib.contextmanager
def room_for_unpacked(size):
    """Meanwhile, unpacked tiles and bands take no more bytes than this."""
    library().bl_keep_unpacked(size)
    try:
        yield
    finally:
        library().bl_keep_unpacked(256 << 20)


def check(path, expected, rng, hdu=None):
    """The whole image, and cutouts of any shape, from memory and from the file, and with a saved index."""
    index = f"{path}.index"
    open_image(path, hdu).save_index(index)
    # Without room for what was unpacked, everything comes from the tiles again and again.
    with room_for_unpacked(int(rng.choice([0, 256 << 20]))):
        check_with(index, path, expected, rng, hdu)


def check_with(index, path, expected, rng, hdu):
    *_, height, width = expected.shape
    small_reads = {"readers": 2, "gap": int(rng.choice([0, 100]))}
    for image in (open_image(path, hdu, index, **options) for index in (None, index) for options in ({}, small_reads)):
        assert image.shape == expected.shape
        assert same_bits(image.cutouts([[0, 0]], height, width, dtype="float32")[0], expected).all()
        for _ in range(4):
            h, w = int(rng.integers(1, height + 1)), int(rng.integers(1, width + 1))
            corners = np.stack([rng.integers(0, height - h + 1, 5), rng.integers(0, width - w + 1, 5)], axis=1)
            for (y, x), cutout in zip(
                corners, image.cutouts(corners, h, w, threads=int(rng.integers(1, 3)), dtype="float32")
            ):
                assert same_bits(cutout, expected[..., y : y + h, x : x + w]).all(), (y, x, h, w)


# ---- random files ----------------------------------------------------------------------------------------------------


def random_shapes(rng, codec):
    """An image and its tiles: of one row, of one column, square, the whole image or more, smaller ones at the edges."""
    least = 4 if codec == "HCOMPRESS_1" else 1  # CFITSIO refuses smaller tiles
    shape = tuple(int(n) for n in rng.integers(least, rng.choice([least + 5, 90, 200], 2)))
    tile = tuple(int(rng.choice([least, n, n + 7, 32, rng.integers(least, n + 1)])) for n in shape)
    return shape, tile


def random_pixels(rng, codec, dtype, shape):
    """Masks, noise and constants. PLIO_1 holds no negative numbers, and HCOMPRESS_1 adds up many of them."""
    dtype, noise = np.dtype(dtype), 10 ** rng.uniform(0, 4)
    if dtype.kind == "f":
        pixels = rng.normal(rng.normal(0, 100), noise, shape)
    else:
        low, high = max(np.iinfo(dtype).min, -(1 << 30)), min(np.iinfo(dtype).max, 1 << 30)
        if codec in ("PLIO_1", "HCOMPRESS_1"):
            low, high = 0 if codec == "PLIO_1" else max(low, -4000), min(high, 4000)
        pixels = rng.normal(low + (high - low) * rng.random(), noise, shape).clip(low, high)
    match rng.integers(4):
        case 0:
            pixels = np.where(rng.random(shape) < rng.choice([0.001, 0.1]), pixels, 0)
        case 1:
            pixels[: shape[0] // 2] = pixels[0, 0]
    return pixels.astype(dtype)


def write_with_fitsio(rng, codec, path):
    dtype = rng.choice([*INTEGERS[: 3 if codec == "PLIO_1" else None], "f4", "f8"])
    shape, tile = random_shapes(rng, codec)
    pixels, options = random_pixels(rng, codec, dtype, shape), {}
    if pixels.dtype.kind == "f":
        method = rng.choice(
            ["NO_DITHER", "SUBTRACTIVE_DITHER_1", "SUBTRACTIVE_DITHER_2"][: 2 if codec[0] == "H" else 3]
        )
        lossless = codec.startswith("GZIP") and rng.random() < 0.3
        options = {"qmethod": method, "qlevel": 0 if lossless else float(rng.choice([4, 16, 0.5]))}
        options["dither_seed"] = int(rng.integers(1, 10001))
        if codec != "PLIO_1" and rng.random() < 0.5:
            pixels[rng.random(shape) < 0.1] = np.nan
    if codec == "HCOMPRESS_1":
        options |= {"hcomp_scale": float(rng.choice([0, 1, 2.5, -7])), "hcomp_smooth": bool(rng.random() < 0.5)}
    fitsio.write(path, pixels, compress=codec, tile_dims=tile, clobber=True, **options)


def write_with_astropy(rng, codec, path):
    dtype = rng.choice(["u1", "i2", "i4", "f4", "f8"])
    shape, tile = random_shapes(rng, codec)
    pixels, header, options = random_pixels(rng, codec, dtype, shape), fits.Header(), {}
    if pixels.dtype.kind == "f":
        options = {"quantize_method": int(rng.choice([-1, 1])), "quantize_level": float(rng.choice([4, 0.5]))}
        options["dither_seed"] = int(rng.integers(1, 10001))
    else:
        header["BLANK"] = int(rng.choice(pixels.ravel()))
        if rng.random() < 0.5:
            header["BSCALE"], header["BZERO"] = float(rng.choice([1, 0.37])), float(rng.choice([0, -7.7]))
    if codec == "HCOMPRESS_1":
        options |= {"hcomp_scale": float(rng.choice([0, 2])), "hcomp_smooth": int(rng.integers(0, 2))}
    tile = tuple(min(n, side) for n, side in zip(tile, shape))
    hdu = fits.CompImageHDU(pixels, compression_type=codec, tile_shape=tile, **options)
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)
    with fits.open(path, "update", disable_image_compression=True) as file:  # astropy would apply the scale
        file[1].header.update(header)


def write_plain(rng, _, path):
    dtype, hdu = rng.choice(["u1", "i2", "i4", "i8", "f4", "f8"]), int(rng.integers(0, 2))
    shape = tuple(int(n) for n in rng.integers(1, rng.choice([5, 90, 300], 2)))
    pixels = random_pixels(rng, None, dtype, shape)
    if pixels.dtype.kind == "f":
        pixels[rng.random(shape) < 0.2] = rng.choice(SPECIAL)
    images = [fits.PrimaryHDU(pixels)] if hdu == 0 else [fits.PrimaryHDU(), fits.ImageHDU(pixels)]
    with warnings.catch_warnings(action="ignore"):
        header = images[hdu].header
        if rng.random() < 0.5:
            header["BSCALE"], header["BZERO"] = float(rng.choice([1, 0.37])), float(rng.choice([0, -7.7]))
        if pixels.dtype.kind != "f" and rng.random() < 0.5:
            header["BLANK"] = int(rng.choice([rng.choice(pixels.ravel()), 300, -1]))
        fits.HDUList(images).writeto(path, overwrite=True)


WRITERS = {write_with_fitsio: CODECS, write_with_astropy: CODECS, write_plain: ("NONE",)}


@pytest.mark.parametrize("write, codec", [(write, codec) for write, codecs in WRITERS.items() for codec in codecs])
def test_random_files_equal_cfitsio(write, codec, tmp_path):
    compared = 0
    for seed in range(60):
        rng, path = np.random.default_rng(seed), tmp_path / f"{seed}.fits"
        try:
            write(rng, codec, path)
            with fitsio.FITS(path) as file:
                hdu = next(i for i, hdu in enumerate(file) if hdu.has_data())
            expected = cfitsio(path, hdu)
        except (OSError, ValueError):  # shapes and numbers that this codec cannot store
            continue
        compared += 1
        check(path, expected, rng)
    assert compared > 20


@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("codec", ["RICE_1", "GZIP_2"])
def test_zeros_stay_zeros_with_the_second_way_to_dither(codec, dtype, tmp_path):
    """The file has the number -2147483646 for them. As any other number, that is far away from every pixel."""
    rng, path = np.random.default_rng(5), tmp_path / "image.fits"
    pixels = np.where(rng.random((90, 70)) < 0.3, 0, rng.normal(1000, 7, (90, 70))).astype(dtype)
    options = {"qmethod": "SUBTRACTIVE_DITHER_2", "qlevel": 4, "dither_seed": 9}
    fitsio.write(path, pixels, compress=codec, tile_dims=(7, 70), clobber=True, **options)
    with fitsio.FITS(path) as file:
        expected = file[1].read()
    for wanted in "float32", "float64":
        found = open_image(path).read(dtype=wanted)
        assert ((found == 0) == (pixels == 0)).all()
        np.testing.assert_allclose(found, expected, rtol=1e-6)
    np.testing.assert_array_equal(open_image(path).read(), expected, strict=True)


# ---- by hand ---------------------------------------------------------------------------------------------------------


def write_table(path, tile_rows, columns, cards):
    """A compressed image whose tiles are `tile_rows` whole rows, with these arrays or numbers for each tile."""
    made = []
    for name, (form, values) in columns.items():
        if form[0] in "PQ":
            values = np.array([*values, None], object)[:-1]
        made.append(fits.Column(name, form, array=values))
    table = fits.BinTableHDU.from_columns(made)
    table.header.update({"ZIMAGE": True, "ZNAXIS": 2, "ZTILE1": cards["ZNAXIS1"], "ZTILE2": tile_rows} | cards)
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(path, overwrite=True)


@pytest.mark.parametrize("dtype", ["i2", "i4", "f4"])
def test_nocompress_as_cfitsio_writes_it(dtype, tmp_path):
    """CFITSIO leaves COMPRESSED_DATA empty, and then ignores BSCALE and BZERO."""
    rng, path = np.random.default_rng(1), tmp_path / "image.fits"
    pixels = rng.integers(-99, 99, (30, 17)).astype(dtype)
    form = {"i2": "PI()", "i4": "PJ()", "f4": "QE()"}[dtype]
    columns = {"COMPRESSED_DATA": ("PB()", [[]] * 10), "UNCOMPRESSED_DATA": (form, pixels.reshape(10, -1))}
    bitpix = {"i2": 16, "i4": 32, "f4": -32}[dtype]
    cards = {"ZCMPTYPE": "NOCOMPRESS", "ZBITPIX": bitpix, "ZNAXIS1": 17, "ZNAXIS2": 30, "ZQUANTIZ": "NONE"}
    write_table(path, 3, columns, cards)
    assert same_bits(cfitsio(path, 1), pixels.astype("f4")).all()
    check(path, pixels.astype("f4"), rng)
    write_table(path, 3, columns, cards | {"BSCALE": 0.5, "BZERO": 3.0})
    check(path, (pixels * 0.5 + 3).astype("f4"), rng)


@pytest.mark.parametrize("codec", ["GZIP_1", "GZIP_2", "NOCOMPRESS"])
@pytest.mark.parametrize("dtype", ["u1", "i2", "i4", "i8", "u8", "f4", "f8"])
def test_numbers_that_only_astropy_writes(codec, dtype, tmp_path):
    """CFITSIO reads no compressed 64-bit integers, and no tiles without compression in the column COMPRESSED_DATA."""
    rng, path = np.random.default_rng(2), tmp_path / "image.fits"
    if dtype[0] == "f":
        pixels, options = rng.choice(SPECIAL, (40, 50)).astype(dtype), {"quantize_level": 0}
    else:
        low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
        pixels, options = rng.integers(low, high, (40, 50), dtype, endpoint=True), {}
        pixels[:20] >>= 1  # near the middle, where rounding twice makes a difference
    fits.CompImageHDU(pixels, compression_type=codec, tile_shape=(7, 9), **options).writeto(path)
    check(path, pixels.astype("f4"), rng)


@pytest.mark.parametrize("bitpix", [8, 16, 32, -32, -64])
def test_bzip2_as_cfitsio_writes_it(bitpix, tmp_path):
    """Other programs read no BZIP2_1. Floats are stored as 32-bit integers."""
    rng, path = np.random.default_rng(6), tmp_path / "image.fits"
    dtype = {8: ">u1", 16: ">i2"}.get(bitpix, ">i4")
    stored = np.vstack([rng.integers(0, 200, (20, 31)), np.full((10, 31), 7)]).astype(dtype)
    tiles = [bz2.compress(rows.tobytes()) for rows in stored.reshape(10, 3, 31)]
    cards = {"ZCMPTYPE": "BZIP2_1", "ZBITPIX": bitpix, "ZNAXIS1": 31, "ZNAXIS2": 30, "ZBLANK": 7}
    expected, scaling = np.where(stored == 7, np.nan, stored), {}
    if bitpix < 0:
        scales = np.arange(10) + 0.25
        scaling = {"ZSCALE": ("D", scales), "ZZERO": ("D", -scales)}
        expected = expected * scales.repeat(3)[:, None] - scales.repeat(3)[:, None]

    def write(tiles):
        columns = {"COMPRESSED_DATA": ("PB()", [np.frombuffer(tile, "u1") for tile in tiles])}
        write_table(path, 3, columns | scaling, cards)

    write(tiles)
    check(path, expected.astype("f4"), rng)
    whole = stored[:3].tobytes()
    for damaged in (whole[:-1], whole + b"0"):  # CFITSIO takes neither
        write([bz2.compress(damaged), *tiles[1:]])
        with pytest.raises(OSError, match="tile 0"):
            open_image(path).cutouts([[0, 0]], 1, 1)


@pytest.mark.parametrize("dtype", ["i8", "u8"])
def test_64_bit_integers_without_compression_are_rounded_once(dtype, tmp_path):
    rng, path = np.random.default_rng(3), tmp_path / "image.fits"
    exact = (1 << 60) + (1 << 36) + rng.choice([-1, 0, 1], (5, 9))  # float64 makes ties of all of them
    fits.PrimaryHDU(exact.astype(dtype)).writeto(path)
    expected = np.where(exact > (1 << 60) + (1 << 36), (1 << 60) + (1 << 37), 1 << 60).astype("f4")
    check(path, expected, rng)
    fits.PrimaryHDU(np.array([[0, 5, (1 << 64) - 1]], "u8")).writeto(path, overwrite=True)
    check(path, np.array([[0, 5, 2.0**64]], "f4"), rng)


@pytest.mark.parametrize("column", ["GZIP_COMPRESSED_DATA", "UNCOMPRESSED_DATA"])
@pytest.mark.parametrize("scaling", [None, (0.5, 3.0)])
def test_floats_among_quantized_tiles_keep_their_values(column, scaling, tmp_path):
    """With ZBLANK, CFITSIO would make 0 of the smallest ones and of minus zero, and NaN of the infinite ones."""
    rng, path = np.random.default_rng(4), tmp_path / "image.fits"
    floats = np.stack([rng.permutation(SPECIAL) for _ in range(6)]).astype(">f4")
    stored = [gzip.compress(row.tobytes()) if column.startswith("G") else row for row in floats]
    form = "PB()" if column.startswith("G") else "PE()"
    stored = [np.frombuffer(row, "u1") if form == "PB()" else row for row in stored]
    columns = {"COMPRESSED_DATA": ("PB()", [[]] * 6), column: (form, stored)}
    columns |= {"ZSCALE": ("D", np.zeros(6)), "ZZERO": ("D", np.zeros(6))}
    cards = {"ZCMPTYPE": "RICE_1", "ZBITPIX": -32, "ZNAXIS1": 8, "ZNAXIS2": 6, "ZBLANK": -2147483647, "ZVAL1": 32}
    if scaling:
        cards |= dict(zip(("BSCALE", "BZERO"), scaling))
    write_table(path, 1, columns, cards)
    expected = floats.astype("f4")
    if scaling:
        expected = (floats.astype("f8") * scaling[0] + scaling[1]).astype("f4")
    check(path, expected, rng)


def test_the_scale_of_a_tile_can_be_any_number(tmp_path):
    """CFITSIO writes ZSCALE and ZZERO as D and ZBLANK as J. Here come all types of them, behind columns that nobody
    needs."""
    rng, path = np.random.default_rng(9), tmp_path / "image.fits"
    stored = rng.integers(0, 50, (12, 31)).astype(">i4")
    others = {"X": 13, "L": 3, "B": 1, "A": 7, "I": 0, "J": 2, "K": 1, "E": 3, "D": 1, "C": 2, "M": 1, "PE()": 1}
    for scale_type, zero_type, blank_type in itertools.product("BIJKED", "BIJKED", "BIJK"):
        scales, zeros = rng.integers(1, 9, 6), rng.integers(0, 99, 6)
        # Whole numbers for the types of whole ones, and others for the others.
        scales = scales + 0.25 if scale_type in "ED" else scales
        zeros = -zeros - 0.5 if zero_type in "ED" else zeros
        blanks = rng.integers(0, 50, 6)
        columns = {
            # gzip of Python 3.12 writes the wrong length for an array with two axes.
            "COMPRESSED_DATA": ("PB()", [np.frombuffer(gzip.compress(x.tobytes()), "u1") for x in np.split(stored, 6)])
        }
        for i, (letter, count) in enumerate(rng.permutation(list(others.items()))[:4]):
            columns[f"OTHER{i}"] = (f"{count}{letter}", None)
        columns |= {"ZSCALE": (scale_type, scales), "ZZERO": (zero_type, zeros), "ZBLANK": (blank_type, blanks)}
        columns = dict(columns.items() if rng.random() < 0.5 else reversed(columns.items()))
        write_table(path, 2, columns, {"ZCMPTYPE": "GZIP_1", "ZBITPIX": -32, "ZNAXIS1": 31, "ZNAXIS2": 12})
        numbers, a_tile = stored.astype("f8"), (6, 2 * 31)
        expected = numbers.reshape(a_tile) * scales[:, None] + zeros[:, None]
        expected[numbers.reshape(a_tile) == blanks[:, None]] = np.nan
        found = open_image(path).cutouts([[0, 0]], 12, 31, dtype="float32")[0]
        kinds = f"ZSCALE {scale_type}, ZZERO {zero_type}, ZBLANK {blank_type}"
        assert same_bits(found, expected.reshape(12, 31).astype("f4")).all(), kinds
        assert same_bits(found, cfitsio(path, 1)).all(), kinds


@pytest.mark.parametrize("codec", ["GZIP_1", "GZIP_2"])
def test_integers_and_floats_with_the_same_bytes_are_not_the_same(codec, tmp_path):
    """Neighbours that are the same in the file share what stays of them, but not when only one of them holds floats."""
    rng, path = np.random.default_rng(5), tmp_path / "image.fits"
    whole, stream = b"\1" * 32, np.frombuffer(gzip.compress(b"\1" * 32), "u1")
    columns = {"COMPRESSED_DATA": ("PB()", [stream, stream, [], []] * 2)}
    columns |= {"GZIP_COMPRESSED_DATA": ("PB()", [[], [], stream, stream] * 2)}
    columns |= {"ZSCALE": ("D", np.full(8, 0.5)), "ZZERO": ("D", np.full(8, 3.0))}
    write_table(path, 1, columns, {"ZCMPTYPE": codec, "ZBITPIX": -32, "ZNAXIS1": 8, "ZNAXIS2": 8})
    integers, floats = np.frombuffer(whole, ">i4") * 0.5 + 3, np.frombuffer(whole, ">f4")
    expected = np.array([integers, integers, floats, floats] * 2, "f4")
    check(path, expected, rng)
    for x, width in (0, 8), (1, 5):
        image = open_image(path)
        for turn in range(4):  # Parts of tiles stay from the second time on, and whole ones from the third.
            assert same_bits(image.cutouts([(0, x)], 8, width)[0], expected[:, x : x + width]).all(), turn


def test_the_outer_scale_applies_once(tmp_path):
    """CFITSIO applies BSCALE and BZERO again when they and the scale of the tile together are 1 and 0."""
    rng, path = np.random.default_rng(8), tmp_path / "image.fits"
    pixels = rng.normal(0, 9, (8, 60)).astype("f4")
    fitsio.write(path, pixels, compress="RICE_1", tile_dims=(1, 60), qmethod="NO_DITHER")
    with fits.open(path, "update", disable_image_compression=True) as file:
        file[1].data["ZSCALE"], file[1].data["ZZERO"] = 0.5, 0
    stored = 2 * cfitsio(path, 1)
    with fits.open(path, "update", disable_image_compression=True) as file:
        file[1].header["BSCALE"] = 2.0
    check(path, stored, rng)


@pytest.mark.parametrize("codec", CODECS)
def test_integers_are_never_dithered(codec, tmp_path):
    """Pipelines copy headers from one image to another."""
    rng, path = np.random.default_rng(9), tmp_path / "image.fits"
    pixels = rng.integers(0, 99, (30, 40)).astype("i2")
    fitsio.write(path, pixels, compress=codec, tile_dims=(10, 40))
    with fits.open(path, "update", disable_image_compression=True) as file:
        file[1].header.update({"ZQUANTIZ": "SUBTRACTIVE_DITHER_1", "ZDITHER0": 5})
    assert same_bits(cfitsio(path, 1), pixels.astype("f4")).all()
    check(path, pixels.astype("f4"), rng)


def test_parameters_have_names_of_any_case(tmp_path):
    """CFITSIO reads them like that as well, and without their names it takes the defaults."""
    path, pixels = tmp_path / "image.fits", np.random.default_rng(1).normal(1000, 50, (64, 64)).astype("i2")
    pixels[20:40, 20:40] += 2000
    for codec, options, names in (
        ("HCOMPRESS_1", {"hcomp_scale": 60, "hcomp_smooth": True}, [b"SCALE", b"SMOOTH"]),
        ("RICE_1", {}, [b"BLOCKSIZE", b"BYTEPIX"]),
    ):
        path.unlink(missing_ok=True)
        fitsio.write(path, pixels, compress=codec, tile_dims=(64, 64), qlevel=0, **options)
        content, expected = path.read_bytes(), cfitsio(path, 1)
        assert all(content.count(b"'%-8s'" % name) == 1 for name in names)
        for spell in bytes.lower, bytes.title, lambda name: name[:3] + name[3:].lower():
            other = content
            for name in names:
                other = other.replace(b"'%-8s'" % name, b"'%-8s'" % spell(name))
            path.write_bytes(other)
            for found in cfitsio(path, 1), open_image(path).read(dtype="float32"):
                assert same_bits(found, expected).all(), spell(names[1])
        path.write_bytes(content.replace(names[1], b"X" * len(names[1])))
        assert codec == "RICE_1" or not same_bits(open_image(path).read(dtype="float32"), expected).all()


@pytest.mark.parametrize("smooth", [False, True])
def test_astropy_writes_a_truth_value_for_smooth(smooth, tmp_path):
    """And CFITSIO reads T as 1, and F as 0."""
    path, pixels = tmp_path / "image.fits", np.random.default_rng(1).normal(1000, 50, (64, 64)).astype("i2")
    fits.CompImageHDU(
        pixels, compression_type="HCOMPRESS_1", tile_shape=(32, 32), hcomp_scale=60, hcomp_smooth=smooth
    ).writeto(path)
    assert b"ZVAL2   =                    " + b"FT"[smooth : smooth + 1] in path.read_bytes()
    check(path, cfitsio(path, 1), np.random.default_rng(2))


@pytest.mark.parametrize("scale", [20, 100, 400, 3000])
def test_smoothing_between_steep_and_flat_pixels(scale, tmp_path):
    """Each of the limits within which a coefficient may move counts somewhere: the coarser the scale is, the more of
    them are put to use. The images have slopes, edges, stars and noise."""
    path, rng = tmp_path / "image.fits", np.random.default_rng(scale)
    y, x = np.mgrid[:120, :136]
    for turn in range(3):
        waves = sum(np.sin(y * a + x * b + c) * d for a, b, c, d in rng.uniform(0, 0.4, (5, 4)) * [1, 1, 9, 9 * scale])
        stars = sum(np.exp(-((y - a) ** 2 + (x - b) ** 2) / c) * 30 * scale for a, b, c in rng.uniform(3, 120, (9, 3)))
        steps = rng.integers(-3, 4, (15, 17)).repeat(8, 0).repeat(8, 1) * scale
        pixels = (waves + stars + steps * turn + rng.normal(0, scale, y.shape)).astype("i4")
        path.unlink(missing_ok=True)
        options = {"hcomp_scale": scale, "hcomp_smooth": True, "qlevel": 0}
        fitsio.write(path, pixels, compress="HCOMPRESS_1", tile_dims=(60, 136), **options)
        expected = cfitsio(path, 1)
        assert (np.abs(expected - pixels) > scale / 10).any()
        assert same_bits(open_image(path).read(dtype="float32"), expected).all(), turn


def test_lossy_tiles_can_leave_the_range_of_their_type(tmp_path):
    """int16 then gets the nearest number, as in CFITSIO, and other types are an error that says how to read them."""
    path, rng = tmp_path / "image.fits", np.random.default_rng(1)
    for dtype in "i2", "u1", "u2":
        least, most = np.iinfo(dtype).min, np.iinfo(dtype).max
        path.unlink(missing_ok=True)
        pixels = rng.choice([least, most], (32, 32)).astype(dtype)
        fitsio.write(path, pixels, compress="HCOMPRESS_1", tile_dims=pixels.shape, hcomp_scale=2, qlevel=0)
        image = open_image(path)
        as_float = image.read(dtype="float32")
        assert as_float.min() < least and as_float.max() > most
        if dtype == "i2":
            found, same = image.read(), fitsio.read(path, 1)
            assert found.dtype == dtype and (found == same).all() and (found == as_float.clip(least, most)).all()
        else:
            text = f"image.fits, HDU 1: tile 0: there are numbers that do not fit into {pixels.dtype}"
            with pytest.raises(OSError, match=rf'{text}\. dtype="float32" reads them$'):
                image.read()
            with pytest.raises(OSError):
                fitsio.read(path, 1)
            # The native module has no such argument.
            with pytest.raises(RuntimeError, match=f"do not fit into {pixels.dtype}$"):
                _native.read_image(str(path), 1)


@pytest.mark.parametrize("bitpix", [16, 32])
@pytest.mark.parametrize("mark", ["BLANK", "ZBLANK", "a column"])
def test_missing_pixels_are_nan_whatever_marks_them(mark, bitpix, tmp_path):
    """CFITSIO takes them for numbers if there is nothing but ZBLANK, and so does the native module."""
    path, stored = tmp_path / "image.fits", np.arange(-32, 32, dtype=f">i{bitpix // 8}").reshape(8, 8)
    columns = {"COMPRESSED_DATA": ("PB()", [np.frombuffer(gzip.compress(row.tobytes()), "u1") for row in stored])}
    cards = {"ZCMPTYPE": "GZIP_1", "ZBITPIX": bitpix, "ZNAXIS1": 8, "ZNAXIS2": 8}
    if mark == "a column":
        columns["ZBLANK"] = ("J", np.full(8, -13))
    else:
        cards[mark] = -13
    write_table(path, 1, columns, cards)
    image, native = open_image(path), np.asarray(_native.read_image(str(path), 1))
    kind, expected = {16: "f4", 32: "f8"}[bitpix], np.where(stored == -13, np.nan, stored)
    for found in image.read(), image.read(dtype="float32"), image.cutouts([(0, 0)], 8, 8)[0]:
        assert np.array_equal(found, expected, equal_nan=True)
    assert image.dtype == image.read().dtype == kind and (image.read(raw=True) == stored).all()
    with pytest.raises(ValueError, match="float32 or float64, and not as int"):
        image.read(dtype=f"int{bitpix}")
    if mark != "BLANK":
        assert native.dtype == f"i{bitpix // 8}" and (native == stored).all()


@pytest.mark.parametrize("compress", [None, "GZIP_1"])
def test_a_scale_without_a_value_does_not_count(compress, tmp_path):
    """The standard calls such a value undefined. For CFITSIO it is 0, and the native module gives what CFITSIO does."""
    path, pixels = tmp_path / "image.fits", np.arange(20, dtype="i2").reshape(4, 5)
    names = "BSCALE", "BZERO", "BLANK", "OTHER1", "OTHER2", "OTHER3"
    fitsio.write(path, pixels, compress=compress, header=dict.fromkeys(names, 77))
    content = path.read_bytes()
    first = content.index(b"BSCALE  =")

    def read(**cards):
        """The pixels when these cards take the places of those with such names. The others go."""
        other = bytearray(content)
        for name in names:
            start = content.index(name.ljust(8).encode() + b"=", first)
            other[start : start + 80] = cards.get(name, "COMMENT").ljust(80).encode()
        path.write_bytes(other)
        native = np.asarray(_native.read_image(str(path), int(compress is not None)))
        if compress is None:  # fitsio does not look for BLANK, and has other types
            known = fitsio.read(path)
            assert np.array_equal(native[~np.isnan(native)], known[~np.isnan(native)])
        return open_image(path).read(), native

    for empty in "", "/ to be filled in":
        found, native = read(BSCALE=f"BSCALE  = {empty}", BZERO=f"BZERO   = {empty}")
        assert found.dtype == pixels.dtype and (found == pixels).all()
        assert (native == (0 if compress is None else pixels)).all()
        # The card that counts is the last one of a plain image, and the first one of a compressed one.
        for blank, other in (f"BLANK   = {empty}", "BLANK   = 2"), ("BLANK   = 2", f"BLANK   = {empty}"):
            is_missing = "2" in (other if compress is None else blank)
            for answer in read(BLANK=blank, OTHER1=other):
                assert np.array_equal(answer, np.where(is_missing & (pixels == 2), np.nan, pixels), equal_nan=True)
    for full, empty in (names[:2], names[3:5]), (names[3:5], names[:2]):
        cards = dict(zip(full, ("BSCALE  = 2", "BZERO   = 3"))) | dict(zip(empty, ("BSCALE  =", "BZERO   =")))
        assert (read(**cards)[0] == pixels * 2 + 3).all()


def test_cards_that_nobody_can_read_do_not_count_and_are_named(tmp_path):
    """The pixels are others than their writer meant, and only the header shows it."""
    path, pixels, nothing = tmp_path / "image.fits", np.arange(20, dtype="i2").reshape(4, 5), (1, 0, None)
    for compress, dtype, cards, unread, (scale, zero, blank) in (
        (None, "i2", {"BSCALE": "1.5d-3", "BZERO": "7"}, "BSCALE", (1, 7, None)),
        (None, "i2", {"BSCALE": "'2'", "BZERO": "T", "BLANK": "2.0"}, "BSCALE and BZERO and BLANK", nothing),
        ("GZIP_1", "i2", {"BSCALE": "'2'", "BZERO": "T", "BLANK": "2.0"}, None, (2, 1, 2)),  # as in CFITSIO
        ("GZIP_1", "i2", {"BZERO": "none", "BLANK": "'none'"}, "BZERO and BLANK", nothing),
        # BLANK means nothing for floats.
        (None, "f4", {"BLANK": "'none'"}, None, nothing),
        ("GZIP_1", "f4", {"BLANK": "'none'"}, None, nothing),
        # There is nothing to read in these.
        (None, "i2", {"BSCALE": "''", "BZERO": "", "BLANK": "''"}, None, nothing),
        ("RICE_1", "i2", {"BSCALE": "", "BZERO": "''", "BLANK": "'  '"}, None, nothing),
    ):
        path.unlink(missing_ok=True)
        fitsio.write(path, pixels.astype(dtype), compress=compress, qlevel=0, header=dict.fromkeys(cards, 77))
        content = bytearray(path.read_bytes())
        for name, value in cards.items():
            start = content.index(name.ljust(8).encode() + b"=")
            content[start : start + 80] = f"{name:8}= {value}".ljust(80).encode()
        path.write_bytes(content)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            image = open_image(path)
        text = f"{image}: ignoring {unread}, because no number can be read there"
        assert [str(warning.message) for warning in said] == [text] * (unread is not None), cards
        assert unread is None or said[0].filename == __file__
        expected = np.where(pixels == blank, np.nan, pixels * scale + zero)
        assert np.array_equal(image.read(), expected, equal_nan=True), cards


def test_unsigned_integers_in_plio_tiles(tmp_path):
    """They follow a rule of CFITSIO that is not in the standard, and BLANK follows it too."""
    rng, path = np.random.default_rng(5), tmp_path / "image.fits"
    pixels = np.repeat(rng.integers(0, 65536, 60), 10).reshape(20, 30).astype("u2")  # CFITSIO has no room for noise
    fitsio.write(path, pixels, compress="PLIO_1", tile_dims=(6, 30))
    check(path, pixels.astype("f4"), rng)
    with fitsio.FITS(path, "rw") as file:
        file[1].write_key("ZBLANK", int(pixels[3, 4]) - 32768)
    check(path, np.where(pixels == pixels[3, 4], np.nan, pixels).astype("f4"), rng)
    # A BZERO without a value in front does not count, neither for the type nor for the tiles.
    content = path.read_bytes()
    card = content.index(b"ZSIMPLE =")
    path.write_bytes(content[:card] + b"BZERO   =".ljust(80) + content[card + 80 :])
    check(path, np.where(pixels == pixels[3, 4], np.nan, pixels).astype("f4"), rng)


# ---- finding the image, and reading no more than it takes ------------------------------------------------------------


def test_the_first_image_with_pixels_is_taken(tmp_path):
    rng, path = np.random.default_rng(6), tmp_path / "image.fits"
    pixels = rng.integers(0, 99, (12, 13)).astype("i2")
    table = fits.BinTableHDU.from_columns([fits.Column("A", "J", array=np.arange(5))])
    others = [fits.PrimaryHDU(), table, fits.ImageHDU(np.zeros((0, 3), "f4"))]
    for image in fits.ImageHDU(pixels), fits.CompImageHDU(pixels, compression_type="GZIP_1"):
        fits.HDUList([*others, image, fits.ImageHDU(np.zeros((3, 3)))]).writeto(path, overwrite=True)
        assert open_image(path).hdu == 3
        check(path, pixels.astype("f4"), rng)
        assert [open_image(path, hdu).shape for hdu in (2, 3)] == [(0, 3), (12, 13)]
        with pytest.raises(OSError, match="HDU 0 has no pixels. The HDUs are .* 3.*: an image of 12 x 13"):
            open_image(path, 0)
        with pytest.raises(OSError, match="HDU 1 is not an image"):
            open_image(path, 1)
    fits.HDUList(others).writeto(path, overwrite=True)
    with pytest.raises(OSError, match="without an image"):
        open_image(path)


@pytest.mark.parametrize("codec, outer", [(None, (1, 1)), (None, (2, 3)), ("RICE_1", (1,)), ("HCOMPRESS_1", (3,))])
def test_cutouts_of_cubes_have_all_planes(codec, outer, tmp_path):
    """Images from radio telescopes have two more axes, for the polarization and the frequency."""
    rng, path = np.random.default_rng(7), tmp_path / "image.fits"
    pixels = rng.normal(0, 100, (*outer, 60, 70)).astype("f4")
    fitsio.write(path, pixels, compress=codec, tile_dims=codec and (*[1] * len(outer), 16, 32))
    expected = fitsio.read(path)
    assert expected.shape == pixels.shape
    check(path, expected, rng)


def wipe(content):
    """Leave nothing but zeros in the memory with the bytes of a file, so that no right number can come from there.

    In a file, this would be noticed, and nothing of what was unpacked before would stay.
    """
    content[:] = 0


@pytest.mark.parametrize("codec, quantized", [("GZIP_1", False), ("GZIP_2", False), ("GZIP_2", True)])
def test_what_was_unpacked_twice_stays(codec, quantized, tmp_path):
    rng, path = np.random.default_rng(3), tmp_path / "image.fits"
    pixels = rng.normal(0, 100, (500, 400)).astype("f4")
    fitsio.write(path, pixels, compress=codec, tile_dims=(1, 400), qlevel=4 if quantized else 0)
    expected, corners = fitsio.read(path), [[20, 30], [25, 300], [400, 7]]
    wanted = np.stack([expected[y : y + 30, x : x + 40] for y, x in corners])
    content = np.fromfile(path, "u1")
    keeps, rents = open_image(content, 1), open_image(content, 1, keep=False)
    for image in keeps, rents:
        for _ in range(2):
            assert same_bits(image.cutouts(corners, 30, 40, dtype="float32"), wanted).all()
    wipe(content)
    assert same_bits(keeps.cutouts(corners, 30, 40, dtype="float32"), wanted).all()
    assert same_bits(keeps.cutouts(corners[:1], 30, 200, dtype="float32")[..., :40], wanted[:1]).all()
    for image, more in (keeps, [[100, 0]]), (rents, corners):
        with pytest.raises(OSError, match="damaged"):
            image.cutouts(more, 30, 40)
    # Without room for them, they go.
    with room_for_unpacked(0), pytest.raises(OSError, match="damaged"):
        keeps.cutouts(corners, 30, 40)


@pytest.mark.parametrize("codec", ["RICE_1", "GZIP_1", "GZIP_2", "HCOMPRESS_1", "PLIO_1"])
@pytest.mark.parametrize("dtype, outer", [("i2", ()), ("f4", ()), ("i4", (3,))])
def test_rows_that_were_wanted_often_stay(codec, dtype, outer, tmp_path):
    """Those of the first 300 rows."""
    rng, path = np.random.default_rng(5), tmp_path / "image.fits"
    pixels = rng.integers(0, 1000, (*outer, 800, 1500)).astype(dtype)
    tile = (32, 50) if codec == "HCOMPRESS_1" else (1, 1500)
    fitsio.write(path, pixels, compress=codec, tile_dims=(*[1] * len(outer), *tile))
    content = np.fromfile(path, "u1")
    image, other, rents = (open_image(content, 1, keep=keep) for keep in (True, True, False))
    expected = {dtype: rents.read(dtype=dtype) for dtype in ("float32", "float64")}
    assert (expected["float32"] == fitsio.read(path)).all()

    def check_some(image, times, dtype="float32"):
        for _ in range(times):
            y, x = int(rng.integers(0, 201)), int(rng.integers(0, 1201))
            cutout = image.cutouts([[y, x]], 100, 300, dtype=dtype)[0]
            assert cutout.dtype == dtype and (cutout == expected[dtype][..., y : y + 100, x : x + 300]).all()

    # A band has up to 2^19 pixels, which is 17.5 times as many as a cutout has.
    for one in (image, other, rents):
        check_some(one, 18)
    # Some rows are there, and the others come from the file. Many cutouts begin in one band and go on in the next one.
    for threads in (1, 3):
        corners = np.stack([rng.integers(0, most, 20) for most in (721, 1451)], axis=1)
        cutouts = image.cutouts(corners, 80, 50, threads=threads, dtype="float32")
        for (y, x), cutout in zip(corners, cutouts, strict=True):
            assert (cutout == expected["float32"][..., y : y + 80, x : x + 50]).all()
    for (y, x), height, width in [((250, 900), 200, 70), ((0, 0), 800, 1500), ((299, 0), 501, 1500)]:
        for threads in (1, 3):
            cutout = image.cutouts([[y, x]], height, width, threads=threads, dtype="float32")[0]
            assert (cutout == expected["float32"][..., y : y + height, x : x + width]).all()
    wipe(content)
    check_some(image, 50)
    check_some(other, 50)
    assert (
        image.cutouts([[0, 0], [20, 0]], 280, 1500, threads=2, dtype="float32")[1]
        == expected["float32"][..., 20:300, :]
    ).all()
    # Other rows need these bytes, and so do numbers of another type, and whoever does not want anything to stay.
    is_wrong = pytest.raises((OSError, AssertionError))
    with is_wrong:
        assert (
            other.cutouts([[500, 0]], 100, 500, dtype="float32")[0] == expected["float32"][..., 500:600, :500]
        ).all()
    with is_wrong:
        check_some(other, 1, "float64")
    with is_wrong:
        check_some(rents, 1)
    with room_for_unpacked(0), is_wrong:
        check_some(image, 1)


@pytest.mark.parametrize("codec", ["RICE_1", "GZIP_2"])
def test_many_threads_want_the_same_rows(codec, tmp_path):
    """Then each of them finds other rows in memory, and some that come while it is at work."""
    rng, path = np.random.default_rng(8), tmp_path / "image.fits"
    pixels = rng.integers(0, 1000, (2000, 1000)).astype("i2")
    fitsio.write(path, pixels, compress=codec, tile_dims=(1, 1000))
    corners = np.stack([rng.integers(0, 2001 - 64, 200), rng.integers(0, 1001 - 64, 200)], axis=1)
    expected = np.stack([pixels[y : y + 64, x : x + 64] for y, x in corners])
    for threads in (1, 1, 1, 2):
        image, start = open_image(path, 1), threading.Barrier(6)

        def ask(_, image=image, start=start, threads=threads):
            start.wait()
            return [
                (image.cutouts(corners, 64, 64, threads=threads, dtype="float32") == expected).all() for _ in range(3)
            ]

        with ThreadPoolExecutor(6) as executor:
            assert all(sum(executor.map(ask, range(6)), []))


@pytest.mark.parametrize("dtype", ["u1", "i2", "i4", "f4"])
@pytest.mark.parametrize("shape, tile", [((1300, 900), (1300, 900)), ((3, 1300, 1700), (1, 1300, 900))])
def test_long_tiles(dtype, shape, tile, tmp_path):
    """They are decoded from many places at once, and several threads share them."""
    rng, path = np.random.default_rng(9), tmp_path / "image.fits"
    noise = np.repeat(10 ** rng.uniform(0, 1 if dtype == "u1" else 3, 13), 100)[:, None]
    pixels = rng.normal(0, 1, shape) * noise + 100
    # Empty rows, a column that is too bright, and stars.
    pixels[..., 400:520, :] = 7
    pixels[..., 333] = 30_000
    pixels[..., rng.integers(0, 1300, 300), rng.integers(0, 900, 300)] = 20_000
    pixels = pixels.clip(0, 255).astype(dtype) if dtype == "u1" else pixels.astype(dtype)
    fitsio.write(path, pixels, compress="RICE_1", tile_dims=tile)
    expected = fitsio.read(path).astype("f4")
    check(path, expected, rng)
    for threads in (1, 3):
        for y in (0, 450, 1200):
            image = open_image(path, 1)
            cutout = image.cutouts([[y, 5]], 64, 64, threads=threads, dtype="float32")[0]
            assert same_bits(cutout, expected[..., y : y + 64, 5:69]).all()
            rows = image.cutouts([[y, 0]], 100, shape[-1], threads=threads, dtype="float32")[0]
            assert same_bits(rows, expected[..., y : y + 100, :]).all()
        whole = open_image(path, 1).read(dtype="float32", threads=threads)
        assert same_bits(whole, expected).all()


def test_a_long_tile_that_is_cut_off(tmp_path):
    rng, path = np.random.default_rng(10), tmp_path / "image.fits"
    pixels = rng.normal(0, 100, (1300, 900)).astype("i2")
    fitsio.write(path, pixels, compress="RICE_1", tile_dims=pixels.shape)
    data = bytearray(path.read_bytes())
    with fits.open(path, disable_image_compression=True) as hdus:
        start = hdus[1]._data_offset
    size = struct.unpack(">i", data[start : start + 4])[0]
    data[start : start + 4] = struct.pack(">i", size // 2)
    path.write_bytes(data)
    for threads in (1, 3):
        image = open_image(path, 1)
        with pytest.raises(OSError, match="damaged"):
            image.read(threads=threads)
        # What comes before is there.
        assert (
            image.cutouts([[300, 200]], 200, 300, threads=threads, dtype="float32")[0] == pixels[300:500, 200:500]
        ).all()


@pytest.mark.parametrize("codec", ["GZIP_2", "HCOMPRESS_1"])
def test_a_damaged_tile_does_not_matter_for_the_others(codec, tmp_path):
    """Its band cannot stay in memory then, but that is nobody's problem."""
    rng, path = np.random.default_rng(6), tmp_path / "image.fits"
    pixels = rng.normal(0, 100, (100, 150)).astype("i2")
    fitsio.write(path, pixels, compress=codec, tile_dims=(10, 150))
    data, tile = bytearray(path.read_bytes()), 9
    with fits.open(path, disable_image_compression=True) as hdus:
        header, start = hdus[1].header, hdus[1]._data_offset
    # Of each row of the table, the first two numbers say where the compressed tile is.
    size, at = struct.unpack(">2i", data[start + tile * header["NAXIS1"] :][:8])
    start += header.get("THEAP", header["NAXIS1"] * header["NAXIS2"]) + at
    data[start : start + size] = bytes(255 - byte for byte in data[start : start + size])
    path.write_bytes(data)
    image = open_image(path, 1)
    for _ in range(300):
        y, x = int(rng.integers(0, 61)), int(rng.integers(0, 121))
        assert same_bits(
            image.cutouts([[y, x]], 30, 30, dtype="float32")[0], pixels[y : y + 30, x : x + 30].astype("f4")
        ).all()
    with pytest.raises(OSError):
        image.cutouts([[60, 0]], 40, 150)


def test_whole_images_stay_from_their_third_time_on(tmp_path):
    """To keep all tiles takes about as long as to unpack them again."""
    path, pixels = tmp_path / "image.fits", np.random.default_rng(4).normal(0, 100, (200, 300)).astype("f4")
    for times in 2, 3:
        fitsio.write(path, pixels, compress="GZIP_2", qlevel=0, clobber=True)
        content = np.fromfile(path, "u1")
        image = open_image(content, 1)
        for _ in range(times):
            assert same_bits(image.read(), pixels).all()
        wipe(content)
        if times == 3:
            assert same_bits(image.read(), pixels).all()
        else:
            with pytest.raises(OSError, match="damaged"):
                image.read()


def test_only_the_wanted_bytes_of_plain_images_are_read(tmp_path):
    fits.PrimaryHDU(np.zeros((300, 500), "i2")).writeto(tmp_path / "image.fits")
    image = open_image(tmp_path / "image.fits", readers=1, gap=0)
    cost = image.explain([[10, 20], [200, 0]], 64, 32)
    assert (cost["bytes"], cost["requests"], cost["decoded_per_wanted"]) == (2 * 64 * 32 * 2, 128, 1)
    assert image.explain([[10, 0]], 50, 500)["requests"] == 1


def test_large_plain_images(tmp_path):
    """More pixels than fit into one of the tiles that the core makes of a plain image, by rows and within a row."""
    rng = np.random.default_rng(7)
    for shape in (1500, 1501), (2, 1_200_000), (1_200_000, 1):
        pixels = rng.integers(-32768, 32768, shape).astype("i2")
        fits.PrimaryHDU(pixels).writeto(tmp_path / "image.fits", overwrite=True)
        check(tmp_path / "image.fits", pixels.astype("f4"), rng)


# ---- damage ----------------------------------------------------------------------------------------------------------

SOME_VALUES = ("0", "-1", "1", "2", "3", "17", "4096", "65536", "2147483647", "4294967296", "9223372036854775807",
               "1E300", "T", "'none'", "''")  # fmt: skip
MOST_MEMORY = 600 << 20
MOST_SECONDS = 5


def damage(rng, file):
    file = bytearray(file)
    for _ in range(rng.integers(1, 4)):
        at = int(rng.integers(0, len(file)))
        match rng.integers(6):
            case 0:
                file[at] ^= 1 << int(rng.integers(8))
            case 1:
                file[at : at + 4] = rng.bytes(len(file[at : at + 4]))
            case 2:
                del file[max(at, 2881) :]
            case 3:  # near the first tiles, where the parameters of a stream are
                at = min(5760 + int(rng.integers(0, 400)), len(file) - 1)
                file[at] = int(rng.choice([0, 1, 127, 128, 255]))
            case _:  # a card of the header gets another value
                cards = [i for i in range(0, min(len(file), 14400), 80) if file[i + 8 : i + 10] == b"= "]
                card = int(rng.choice(cards)) if cards else 0
                file[card + 10 : card + 80] = f"{rng.choice(SOME_VALUES):>20}".ljust(70).encode()
    return bytes(file)


def random_box(rng, sides, most=5000):
    """A box that fits into an image, with `most` pixels at most."""
    shape = []
    for side in sides:
        shape.append(min(side, 70, most))
        most //= max(shape[-1], 1)
    return np.stack([rng.integers(0, n - side + 1, 5) for n, side in zip(sides, shape)], 1), shape


def survive(folder, seeds):
    """Read damaged copies of the files in `folder`. This runs in a process that has little memory."""
    _, most = resource.getrlimit(resource.RLIMIT_AS)
    in_use = int(Path("/proc/self/statm").read_text().split()[0]) * resource.getpagesize()
    resource.setrlimit(resource.RLIMIT_AS, (in_use + MOST_MEMORY, most))
    files = [path.read_bytes() for path in sorted(Path(folder).glob("*.fits"))]
    damaged, read = Path(folder) / "damaged", 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        damaged.write_bytes(damage(rng, files[seed % len(files)]))
        start = time.perf_counter()
        try:
            image = open_image(damaged)
            raw = bool(rng.random() < 0.3)
            image.read(*random_box(rng, image.shape), None if raw else rng.choice([None, "float32", "float64"]), raw)
            read += 1
        except (OSError, ValueError):  # anything else is a mistake of the core, such as a panic
            pass
        except BaseException:
            print(f"this was seed {seed}", flush=True)
            raise
        assert time.perf_counter() - start < MOST_SECONDS, f"seed {seed}"
    print(f"{read} of {len(seeds)} damaged files could be read")


@pytest.mark.skipif(sys.platform != "linux", reason="it finds out its memory from /proc")
def test_damage_is_survived(quick_disk, tmp_path):
    n = 0
    for write, codecs in WRITERS.items():
        for codec in codecs:
            for seed in range(5):
                try:
                    write(np.random.default_rng(seed), codec, tmp_path / f"{n}.fits")
                    n += 1
                except (OSError, ValueError):
                    (tmp_path / f"{n}.fits").unlink(missing_ok=True)
    for codec in None, *CODECS:
        for dtype in ("u2", "i4", "f8")[: 1 if codec == "PLIO_1" else None]:
            pixels = random_pixels(np.random.default_rng(n), codec, dtype, (3, 20, 30))
            fitsio.write(tmp_path / f"{n}.fits", pixels, compress=codec, tile_dims=codec and (1, 10, 30))
            n += 1
    command = [sys.executable, __file__, tmp_path, "0", "6000"]
    environment = os.environ | {"PYTHONPATH": os.pathsep.join(filter(None, sys.path))}
    done = subprocess.run(command, capture_output=True, text=True, timeout=300, env=environment)
    assert done.returncode == 0, done.stdout[-500:] + done.stderr[-2000:]
    assert 600 < int(done.stdout.split()[0]) < 5400


@pytest.mark.parametrize(
    "card, value, text",
    [
        ("TFORM1", "ZB(1)", r'TFORM1 = "ZB\(1\)" is not a type'),
        ("TFORM4", "8Z", 'TFORM4 = "8Z" is not a type'),
        ("TFORM4", "8", 'TFORM4 = "8" is not a type'),
        ("TFORM4", f"{1 << 62}M", f'TFORM4 = "{1 << 62}M" is too long'),
        ("TFORM4", f"{1 << 64}A", f'TFORM4 = "{1 << 64}A" is too long'),
        ("TFORM2", "8A", "tile 0: its row in the table cannot be read"),
        ("TFORM3", "C", "tile 0: its row in the table cannot be read"),
        (None, None, "the tiles overlap"),
    ],
)
def test_the_error_says_what_is_wrong_with_the_tiles(card, value, text, tmp_path):
    """If a column has no type or no end, nobody knows where the next one begins, also if it is one that nobody needs.
    And a small file whose tiles share their bytes could claim any number of pixels."""
    rng, path = np.random.default_rng(11), tmp_path / "image.fits"
    rows = [np.frombuffer(gzip.compress(rng.bytes(4 * 400)), "u1") for _ in range(20)]
    columns = {"COMPRESSED_DATA": ("PB()", rows), "ZSCALE": ("D", np.ones(20)), "ZZERO": ("D", np.zeros(20))}
    cards = {"ZCMPTYPE": "GZIP_1", "ZBITPIX": -32, "ZNAXIS1": 400, "ZNAXIS2": 20}
    write_table(path, 1, columns | {"OTHER": ("8A", None)}, cards)
    assert open_image(path).read().shape == (20, 400)
    with open(path, "r+b") as file:
        content = file.read()
        if card:
            file.seek(content.index(f"{card:8}= ".encode(), 2880))
            file.write(f"{card:8}= '{value}'".ljust(80).encode())
        else:
            ends = range(5760, len(content), 2880)
            table = next(at for at in ends if content[at - 2880 : at].rstrip().endswith(b"END"))
            for i in range(20):  # All of them have the whole heap.
                file.seek(table + i * (2 * 4 + 2 * 8 + 8))
                file.write(struct.pack(">2i", sum(map(len, rows)), 0))
    with pytest.raises(OSError, match=f"^{re.escape(str(path))}: {text}"):
        open_image(path).read()


@pytest.mark.parametrize("codec", ["PLIO_1", "HCOMPRESS_1", "GZIP_1", "RICE_1", "NONE"])
def test_few_bytes_cannot_claim_many_pixels(codec, tmp_path):
    path = tmp_path / "image.fits"
    fitsio.write(path, np.zeros((16, 16), "i2"), compress=None if codec == "NONE" else codec, tile_dims=(16, 16))
    file = path.read_bytes()
    prefix = b"NAXIS" if codec == "NONE" else b"ZNAXIS"
    for side in 30_000, 2_000_000_000:
        claim = file
        for keyword in (prefix + b"1", prefix + b"2", b"ZTILE1", b"ZTILE2"):
            at = claim.find(keyword.ljust(8) + b"=")
            if at >= 0:
                claim = claim[: at + 10] + f"{side:>20}".encode() + claim[at + 30 :]
        path.write_bytes(claim)
        with pytest.raises(OSError):
            open_image(path).cutouts([[0, 0]], 1, 1)


if __name__ == "__main__":
    survive(sys.argv[1], range(int(sys.argv[2]), int(sys.argv[3])))
