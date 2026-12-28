"""Pixels in any kind of memory, plain and compressed, as one image or in blocks of rows: what Astropy and we ourselves
read is what was given. And whatever cannot be an image is an error that leaves no file behind."""

import os
import re

import numpy as np
import pytest
from astropy.io import fits

from test_new_tables import disguised
from torchfits import _native

torch = pytest.importorskip("torch")

# How many random images there are.
IMAGES = int(os.environ.get("TORCHFITS_NEW_IMAGES", 400))
PLAIN = ["u1", "i1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"]
PACKED = ["u1", "i1", "i2", "u2", "i4", "f4", "f8"]
CODECS = ["RICE_1", "GZIP_1", "GZIP_2", "HCOMPRESS_1", "PLIO_1", "BZIP2_1"]


class Pixels:
    """What `write_file` looks at in an HDU."""

    def __init__(self, data, **more):
        self.data, self.header = data, {}
        self.__dict__.update(more)


class Lazy:
    """Pixels that somebody has to ask for."""

    header = None

    def __init__(self, data):
        self._data = data

    def to_tensor(self):
        return self._data


def any_pixels(random, dtype, shape, codec):
    """Pixels that each codec can keep."""
    if codec == "PLIO_1":
        return random.integers(0, {"u1": 256, "i1": 128, "i2": 32768}.get(dtype, 65536), shape).astype(dtype)
    if np.dtype(dtype).kind == "f":
        values = random.normal(size=shape).astype(dtype)
        values[random.random(shape) < 0.1] = np.nan
        return values
    info = np.iinfo(dtype)
    # HCOMPRESS_1 adds pixels in 32 or 64 bits, and those of a type with 4 bytes can be too large for it.
    low, high = (-(2**24), 2**24) if (codec, dtype) == ("HCOMPRESS_1", "i4") else (info.min, info.max)
    return random.integers(low, high, shape, dtype, endpoint=True)


def same(found, expected):
    found = np.asarray(found)
    return found.shape == expected.shape and np.array_equal(found, expected, equal_nan=expected.dtype.kind == "f")


def test_random_images(tmp_path):
    path = str(tmp_path / "a.fits")
    for seed in range(IMAGES):
        random = np.random.default_rng(seed)
        codec = str(random.choice(CODECS)) if random.random() < 0.6 else None
        # Only gzip keeps floats as they are.
        integers = [dtype for dtype in PACKED if dtype[0] != "f"]
        dtype = str(random.choice(PLAIN if codec is None else PACKED if codec.startswith("GZIP") else integers))
        axes = int(random.integers(2 if codec == "HCOMPRESS_1" else 1, 4))
        shape = tuple(random.integers(4 if codec == "HCOMPRESS_1" else 1, 40, axes).tolist())
        pixels = any_pixels(random, dtype, shape, codec)
        options = {"quantize_level": 0.0} if dtype[0] == "f" else {}
        if codec and random.random() < 0.5:
            tile = [int(random.integers(1, side + 1)) for side in shape]
            if codec == "HCOMPRESS_1":
                # It knows only two axes, and no tile with less than four pixels on a side, also at the end.
                fits_in = [[n for n in range(4, side + 1) if side % n in (0, *range(4, n))] for side in shape[-2:]]
                tile = [1] * (axes - 2) + [int(random.choice(sides)) for sides in fits_in]
            options["tile_dims"] = tile[::-1]
        why = f"TORCHFITS_NEW_IMAGES={seed + 1}: {codec} {dtype} {shape} {options}"
        given = disguised(random, pixels)
        hdu = Lazy(given) if not codec and random.random() < 0.3 else Pixels(given, _compression=options)
        checksum = random.random() < 0.3
        _native.write_file(path, [hdu], algorithm=codec, checksum=checksum, replace=True)
        number = int(codec is not None)
        assert same(_native.read_image(path, number), pixels), why
        assert not checksum or _native.verify_checksums(path, number) == (1, 1), why
        # Astropy has no bzip2, and lab/docs/corpus.md says in what else it differs from CFITSIO and from us.
        if codec != "BZIP2_1" and (codec, dtype) != ("PLIO_1", "u2"):
            with fits.open(path, memmap=False) as file:
                assert same(file[number].data, pixels), why
        if codec:
            again = str(tmp_path / f"{seed}.fits")
            stream = _native.ImageStream(again, shape, np.dtype(dtype).name, codec, options)
            first = 0
            while first < shape[0]:
                last = min(first + int(random.integers(1, 4)) * stream.tile_rows, shape[0])
                stream.write(disguised(random, pixels[first:last]), first)
                first = last
            stream.close()
            assert same(_native.read_image(again, 1), pixels), why
            os.unlink(again)


def test_how_floats_are_quantized(tmp_path):
    """The header says what the options said, and the pixels change by less than their noise."""
    path = str(tmp_path / "a.fits")
    pixels = np.random.default_rng(1).normal(100, 3, (60, 50)).astype("f4")
    pixels[7] = 0
    names = {-1: "NO_DITHER", 0: "SUBTRACTIVE_DITHER_1", 1: "SUBTRACTIVE_DITHER_1", 2: "SUBTRACTIVE_DITHER_2"}
    for method, name in names.items():
        for seed in (1, 77, 10000):
            options = {"quantize_level": 8.0, "quantize_method": method, "dither_seed": seed}
            _native.write_file(path, [Pixels(pixels, _compression=options)], algorithm="RICE_1", replace=True)
            with fits.open(path, disable_image_compression=True) as file:
                header = file[1].header
            assert header["ZQUANTIZ"] == name
            assert method == -1 or header["ZDITHER0"] == seed
            found = [np.asarray(_native.read_image(path, 1)), fits.getdata(path, 1)]
            assert np.array_equal(*found)
            assert 0 < np.abs(found[0] - pixels).max() < 1
            assert method != 2 or (found[0][7] == 0).all()


# ---- what cannot be an image ----


def wrong_images():
    """What nobody can write, with an algorithm and its options, and what the error says."""
    ones = np.ones((8, 9), "i2")
    real = ones.astype("f4")
    yield np.array(5), None, {}, "a number alone is no image, because it has no axis"
    yield np.array(5), "RICE_1", {}, "Unsupported image ndim for compressed write"
    for codec in (None, "RICE_1"):
        for dtype in ("c8", "?", "f2"):
            yield ones.astype(dtype), codec, {}, f"Unsupported tensor dtype for .*: {np.dtype(dtype).name}"
    for dtype in ("u4", "i8", "u8"):
        yield ones.astype(dtype), "RICE_1", {}, f"Unsupported tensor dtype for compressed write: {np.dtype(dtype).name}"
    yield ones, "ZIP", {}, "Unsupported compression algorithm: ZIP"
    yield [[1, 2]], None, {}, "list is no tensor and has no buffer"
    yield real, "PLIO_1", {}, "PLIO_1 compression algorithm does not support floating-point image data"
    yield ones[0], "HCOMPRESS_1", {}, "HCOMPRESS compression requires a 2D or higher-dimensional image"
    yield ones, "RICE_1", {"tile_dims": [4]}, "a tile must have one side per image axis"
    yield ones, "RICE_1", {"tile_dims": [4, 0]}, "the sides of a tile must be positive"
    yield real, "RICE_1", {"quantize_level": 0.0}, "Lossless compression of floating point images must use GZIP"
    yield real, "RICE_1", {"quantize_method": 3}, "3 is no way to dither"
    yield real, "RICE_1", {"dither_seed": 10001}, "dither_seed is a number from 0 to 10000, not 10001"
    yield real, "RICE_1", {"dither_seed": -1}, "dither_seed is a number from 0 to 10000, not -1"


@pytest.mark.parametrize(
    "hdus, why",
    [
        ([{"dat": np.ones(3)}], "an HDU has `data` and `header`, and no 'dat'"),
        ([{"data": np.ones(3), "name": "SCI"}], "an HDU has `data` and `header`, and no 'name'"),
        ([{"data": np.ones(3), 5: 5}], "an HDU has `data` and `header`, and no '5'"),
        ([{"data": np.ones(3), "header": [("A", 1)]}], "the `header` of an HDU is a dict, and not list"),
        ([3], "an HDU is a dict with `data` and `header`, or .*, and not int"),
        ({"data": np.ones(3)}, "an HDU is a dict with `data` and `header`, or .*, and not str"),
        ([], "there is no HDU to write"),
    ],
)
def test_what_is_no_hdu(tmp_path, hdus, why):
    """Most of these made an HDU without the rest, or with nothing in it. No HDU at all was blamed on the disk."""
    with pytest.raises((TypeError, ValueError), match=why):
        _native.write_file(str(tmp_path / "a.fits"), hdus)
    assert os.listdir(tmp_path) == []
    # Whoever calls this can have notes of their own there.
    _native.write_file(str(tmp_path / "a.fits"), [{"data": None, "header": {"A": 1}, "_note": 5}, {}])
    # Before compressed images is an empty HDU.
    _native.write_file(str(tmp_path / "b.fits"), [], algorithm="RICE_1")
    assert _native.read_num_hdus(str(tmp_path / "b.fits")) == 1


def test_wrong_images(tmp_path):
    """There is no new file, also if an HDU before the wrong one was fine, and an old one stays as it was."""
    path, fine = tmp_path / "a.fits", Pixels(np.zeros((8, 9), "i2"))
    for pixels, codec, options, why in wrong_images():
        wrong = Pixels(pixels, _compression=options)
        for hdus, is_old in (([wrong], False), ([fine, wrong], False), ([fine, wrong], True)):
            if is_old:
                path.write_bytes(b"old")
            with pytest.raises((RuntimeError, TypeError, ValueError), match=why):
                _native.write_file(str(path), hdus, algorithm=codec, replace=is_old)
            assert os.listdir(tmp_path) == ["a.fits"] * is_old, why
            assert not is_old or path.read_bytes() == b"old"
        path.unlink()


def test_wrong_streams(tmp_path):
    path = tmp_path / "a.fits"
    cases = [
        (((8, 9), "int16", "NONE"), "a compressed image stream needs an algorithm"),
        (((8, 9), "int16", "ZIP"), "Unsupported compression algorithm: ZIP"),
        (((8, 9), "int17", "RICE_1"), "Unsupported storage dtype for a compressed image stream: int17"),
        (((8, 9), "int64", "RICE_1"), "Unsupported storage dtype for a compressed image stream: int64"),
        (((8, 0), "int16", "RICE_1"), "a compressed image stream needs every axis > 0"),
        (((), "int16", "RICE_1"), "a compressed image stream has 1 to 3 axes"),
        (((2, 2, 2, 2), "int16", "RICE_1"), "a compressed image stream has 1 to 3 axes"),
        (((8, 9), "float32", "PLIO_1"), "PLIO_1 compression algorithm does not support floating-point"),
    ]
    for args, why in cases:
        with pytest.raises((RuntimeError, ValueError), match=why):
            _native.ImageStream(str(path), *args)
        assert not path.exists(), why


def test_a_stream_takes_only_the_rows_that_come_next(tmp_path):
    """After a wrong block, the right one can follow. Without all rows, there is no file."""
    path = tmp_path / "a.fits"
    pixels = np.arange(90, dtype="i2").reshape(10, 9)
    for rows in (10, 8):
        stream = _native.ImageStream(str(path), (10, 9), "int16", "RICE_1", {"tile_dims": [9, 4]})
        assert stream.tile_rows == 4
        wrong = [
            (pixels[:4].astype("i4"), 0, "image block dtype does not match the stream's storage dtype"),
            (pixels[0], 0, "image block must have the stream's number of axes"),
            (pixels[:4, :5], 0, "image block must span the full trailing axes"),
            (pixels[4:8], 4, "compressed image rows must be written in order"),
            (pixels[:3], 0, "compressed image bands must hold whole tile rows"),
            (np.zeros((12, 9), "i2"), 0, "image block runs past the end of the image"),
        ]
        for block, first, why in wrong:
            with pytest.raises(ValueError, match=re.escape(why)):
                stream.write(block, first)
        stream.write(pixels[:0], 0)
        for first in range(0, rows, 4):
            stream.write(pixels[first : first + 4], first)
        if rows == 10:
            stream.close()
            assert same(_native.read_image(str(path), 1), pixels)
            path.unlink()
            with pytest.raises(RuntimeError, match="the stream is closed"):
                stream.write(pixels[:4], 0)
        else:
            with pytest.raises(
                (RuntimeError, ValueError),
                match="the image is not complete: 2 of its 10 rows are missing, from row 8 on",
            ):
                stream.close()
            assert not path.exists()
