"""Boxes that reach over the edges of an image, against a model in NumPy."""

import functools
import math
import reprlib

import fitsio
import numpy as np
import pytest

import torchfits

open_image = functools.partial(torchfits.open_image, framework="numpy")


def model(pixels, start, shape, fill):
    """One box of an image, with a number for what is not there."""
    box = np.full(shape, fill, pixels.dtype)
    there = [np.arange(at, at + side) for at, side in zip(start, shape)]
    inside = [(axis >= 0) & (axis < most) for axis, most in zip(there, pixels.shape)]
    box[np.ix_(*inside)] = pixels[np.ix_(*(axis[has] for axis, has in zip(there, inside)))]
    return box


def equal(found, expected):
    return (found.dtype, found.shape) == (expected.dtype, expected.shape) and np.array_equal(
        found, expected, equal_nan=found.dtype.kind == "f"
    )


def write(rng, path, codec, sides, dtype):
    pixels = rng.normal(100, 9, sides).astype(dtype)
    tile = codec and [*(1 for _ in sides[:-2]), *(int(rng.integers(4, side + 1)) for side in sides[-2:])]
    if codec == "HCOMPRESS_1" and any(0 < side % length < 4 for side, length in zip(sides[-2:], tile[-2:])):
        tile[-2:] = sides[-2:]
    path.unlink(missing_ok=True)
    fitsio.write(path, pixels, compress=codec, tile_dims=tile, qlevel=0)
    return pixels


@pytest.mark.parametrize("codec", [None, "RICE_1", "GZIP_1", "HCOMPRESS_1"])
def test_boxes_anywhere_equal_those_of_a_larger_image(codec, tmp_path):
    path = tmp_path / "image.fits"
    for seed in range(60):
        rng = np.random.default_rng(seed)
        axes = int(rng.integers(2, 4))
        sides = (*rng.integers(1, 5, axes - 2).tolist(), *rng.integers(8, 60, 2).tolist())
        pixels = write(rng, path, codec, sides, rng.choice(["i2", "i4"] if codec else ["u1", "i2", "f4", "f8"]))
        image = open_image(path, keep=bool(rng.integers(2)))
        for _ in range(12):
            most = rng.choice([1, 0.5, 2.5])  # how large the boxes are, and so whether the image can have one
            shape = tuple(int(rng.integers(1, max(most * side, 1) + 1)) for side in sides)
            near = rng.choice([0, 1, 3])  # how many sizes of a box lie between it and the image
            n = int(rng.integers(0, 7))
            axis = [(-near * h, s + near * h - h if near else max(s - h, 0)) for h, s in zip(shape, sides)]
            starts = np.stack([rng.integers(least, most, n, endpoint=True) for least, most in axis], axis=1)
            fill, options = int(rng.integers(100)), {"threads": int(rng.integers(1, 4))}
            found = image.read(starts, shape, fill=fill, **options)
            expected = np.array([model(pixels, start, shape, fill) for start in starts], pixels.dtype)
            assert equal(found, expected.reshape(n, *shape)), (seed, starts, shape)
            if n:
                as_float = image.read(starts[0], shape, "float32", fill=math.nan, **options)
                assert equal(as_float, model(pixels.astype("f4"), starts[0], shape, np.nan)), (seed, starts[0], shape)
            # A cutout has all planes of a cube.
            corners, size = starts[:, -2:], shape[-2:]
            out = np.empty((n, *sides[:-2], *size), "f8")
            assert image.cutouts(corners, *size, out, dtype="float64", fill=0.5, **options) is out
            outer = [0] * (axes - 2)
            for cutout, corner in zip(out, corners.tolist()):
                expected = model(pixels.astype("f8"), [*outer, *corner], cutout.shape, 0.5)
                assert equal(cutout, expected), (seed, corner, size)


def test_boxes_can_be_as_far_away_as_numbers_go(tmp_path):
    fitsio.write(tmp_path / "image.fits", np.arange(12, dtype="i2").reshape(3, 4))
    image, far = open_image(tmp_path / "image.fits"), [-(1 << 63), 1 - (1 << 63), -(1 << 31), 1 << 31, (1 << 63) - 1]
    corners = [(a, b) for a in (*far, 0) for b in (*far, 0)]
    found = image.cutouts(corners, 2, 3, fill=-1)
    assert (found[:-1] == -1).all() and found[-1].tolist() == [[0, 1, 2], [4, 5, 6]]
    assert (image.cutouts(corners[:-1], 2, 3, fill=math.inf) == math.inf).all()
    assert image.cutouts([], 100, 100, fill=0).shape == (0, 100, 100)


def test_an_image_without_pixels_has_none_to_give():
    cards = "SIMPLE  =                    T", "BITPIX  = 8", "NAXIS   = 1", "NAXIS1  = 0", "END"
    image = open_image("".join(card.ljust(80) for card in cards).ljust(2880).encode(), hdu=0)
    assert image.shape == (0,) and image.read([-1], [3], fill=7).tolist() == [7, 7, 7]


def test_a_box_over_the_edge_is_an_error_without_a_fill_value(tmp_path):
    fitsio.write(tmp_path / "image.fits", np.zeros((3, 100, 120), "i2"))
    image, more = open_image(tmp_path / "image.fits"), r"\. With a number for the pixels outside \(`fill`\), it may$"
    for corners, number in ([(92, 112), (93, 0)], 1), ([(0, 113)], 0), ([(0, 0), (5, 5), (0, -1)], 2):
        at = ", ".join(map(str, corners[number]))
        text = rf"^box {number} at \(0, {at}\) with 3 x 8 x 8 pixels reaches out of the image of 3 x 100 x 120{more}"
        with pytest.raises(ValueError, match=text):
            image.cutouts(corners, 8, 8)
        assert image.cutouts(corners, 8, 8, fill=0).shape == (len(corners), 3, 8, 8)
    with pytest.raises(
        ValueError, match=f"boxes of 3 x 101 x 8 pixels do not fit into an image of 3 x 100 x 120{more}"
    ):
        image.cutouts([(0, 0)], 101, 8)


def test_the_fill_value_fits_into_the_type(tmp_path):
    for dtype, right, wrong in (
        ("u1", (0, 255, 7.0, True, np.int64(3)), (-1, 256, 0.5, math.nan, math.inf, "5", "", [1])),
        ("i2", (-32768, np.float32(5)), (32768, math.nan)),
        ("i8", (-(1 << 63), (1 << 63) - 1), (1 << 63, 1e19)),
        ("f4", (math.nan, -math.inf, 0.5, 1 << 100, np.float64(3e38)), (1e300, "nan", 1 << 200, [0.5, 1])),
        ("f8", (math.nan, 1e300), ("1", 10**400)),
    ):
        path = tmp_path / f"{dtype}.fits"
        fitsio.write(path, np.zeros((3, 4), dtype))
        image, name = open_image(path), np.dtype(dtype).name
        for fill in right:
            found = image.read((5, 5), (1, 2), fill=fill)
            assert equal(found, np.full((1, 2), fill, dtype)), fill
        for fill in wrong:
            with pytest.raises(ValueError, match=f"^fill should be a number that {name} can hold, and not ") as error:
                image.read((5, 5), (1, 2), fill=fill)
            more = '. With dtype="float64", it can be any number'
            assert str(error.value).endswith(reprlib.repr(fill) + more * (dtype[0] != "f"))
    assert np.isnan(open_image(tmp_path / "u1.fits").cutouts([(5, 5)], 1, 1, fill=math.nan)).all()  # it is float32


def test_damage_outside_of_a_box_does_not_matter(tmp_path):
    """Boxes over the edge are read a little further inside, where they want nothing."""
    path = tmp_path / "image.fits"
    pixels = np.random.default_rng(1).integers(0, 99, (100, 64), "i2")
    fitsio.write(path, pixels, compress="RICE_1", tile_dims=(1, 64))
    content, good = bytearray(path.read_bytes()), open_image(path)
    for tile in 6, 93:
        start = content.find(bytes(stream_of(good, tile)))
        content[start + 2 : start + 40] = b"\xff" * 38
    path.write_bytes(content)
    image = open_image(path)
    corners = [(-6, 0), (96, 10), (50, 50), (94, 60)]
    for cutout, corner in zip(image.cutouts(corners, 12, 14, fill=-1), corners):
        assert equal(cutout, model(pixels.astype("f4"), corner, (12, 14), -1))
    for corner, tile in ((-5, 0), 6), ((93, 60), 93):
        with pytest.raises(OSError, match=f"tile {tile}: "):
            image.cutouts([(50, 50), corner], 12, 14, fill=-1)


def stream_of(image, tile):
    about = torchfits._image.core.Tile()
    image._lib.bl_describe_tile(image._handle, tile, about)
    stream = np.zeros(about.bytes, "u1")
    image._lib.bl_read_tile(image._handle, tile, stream.ctypes.data)
    return stream
