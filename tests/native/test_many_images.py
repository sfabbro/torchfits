"""`torchfits.image.cutouts`, which reads from many images with one call, against calls for each image and a model in NumPy."""

import functools
import math
import os
import re

import fitsio
import numpy as np
import pytest

import torchfits
from test_edges import equal, model, write

open_image = functools.partial(torchfits.open_image, framework="numpy")
CODECS = [None, "RICE_1", "GZIP_1", "HCOMPRESS_1"]


@pytest.fixture
def images(tmp_path):
    """Three small images in files of their own."""
    for number in range(3):
        fitsio.write(
            tmp_path / f"{number}.fits", np.full((20, 30), number, "f4"), compress=[None, "RICE_1"][number % 2]
        )
    return [open_image(tmp_path / f"{number}.fits") for number in range(3)]


@pytest.mark.parametrize("seed", range(int(os.environ.get("TORCHFITS_TRIES", "80"))))
def test_cutouts_are_those_of_each_image_in_the_order_of_the_corners(seed, tmp_path):
    rng = np.random.default_rng(seed)
    planes, images, pixels = rng.integers(1, 4, rng.integers(0, 2)).tolist(), [], []
    codecs = rng.choice(CODECS, 1 if rng.integers(2) else 4)
    for number in range(rng.integers(1, 9)):
        path, sides = tmp_path / f"{number}.fits", (*planes, *rng.integers(8, 90, 2).tolist())
        codec = rng.choice(codecs)
        pixels.append(write(rng, path, codec, sides, rng.choice(["i2", "i4"] if codec else ["u1", "i2", "f4"])))
        images.append(open_image(path, keep=bool(rng.integers(2))))
    n, size = int(rng.integers(0, 40)), tuple(rng.integers(1, 9 if rng.integers(2) else 40, 2).tolist())
    if rng.integers(2):  # one image has most of the cutouts
        which = np.where(rng.random(n) < 0.8, rng.integers(len(images)), rng.integers(0, len(images), n))
    else:
        which = rng.integers(0, len(images), n)
    corners, fill, dtype = rng.integers(-size[0], 95, (n, 2)), None, str(rng.choice(["float32", "float64"]))
    if rng.integers(2) or any(min(image.shape[-2:]) < max(size) for image in images):
        fill = float(rng.choice([math.nan, 7]))
    else:
        corners = np.array([rng.integers(0, np.subtract(images[i].shape[-2:], size) + 1) for i in which]).reshape(n, 2)
    options = {"threads": int(rng.integers(1, 5)), "dtype": dtype, "fill": fill}
    for _time in range(3):  # later, parts of the images are in memory
        found = torchfits.image.cutouts(images, which, corners, *size, **options)
        expected = [
            model(pixels[i].astype(dtype), [0] * len(planes) + corner, (*planes, *size), 0 if fill is None else fill)
            for i, corner in zip(which, corners.tolist())
        ]
        assert equal(found, np.array(expected, dtype).reshape(n, *planes, *size))
    some = rng.permutation(n)[: n // 2]
    out = np.empty((len(some), *planes, *size), dtype)
    assert torchfits.image.cutouts(images, which[some].tolist(), corners[some], *size, out, **options) is out
    assert equal(out, found[some])


def test_only_the_images_that_somebody_wants_have_to_be_open(images):
    images[1].close()
    assert torchfits.image.cutouts(images, [2, 0, 2], [(0, 0)] * 3, 1, 1).ravel().tolist() == [2, 0, 2]
    with pytest.raises(ValueError, match="^image 1 is closed$"):
        torchfits.image.cutouts(images, [2, 1], [(0, 0)] * 2, 1, 1)
    assert torchfits.image.cutouts(images[1:], [], [], 4, 5).shape == (0, 4, 5)


def test_errors_say_which_image_or_cutout_is_wrong(images, tmp_path):
    fitsio.write(tmp_path / "cube.fits", np.zeros((4, 20, 30), "f4"))
    fitsio.write(tmp_path / "mask.fits", np.zeros((20, 30), "i4"))
    cube, mask = open_image(tmp_path / "cube.fits"), open_image(tmp_path / "mask.fits")
    for which, wrong in (([0, 3], 3), ([-1, 0], -1), ([1 << 40, 0], 1 << 40)):
        with pytest.raises(ValueError, match=f"^there is no image {wrong}, only 3 of them, counted from 0$"):
            torchfits.image.cutouts(images, which, [(0, 0)] * 2, 8, 8)
    for error, text, *arguments in (
        (ValueError, "image 0: box 1 at (13, 0) with 8 x 8 pixels reaches out of", images, [2, 0, 1], [(13, 0)] * 3),
        (ValueError, "which has 2 numbers for 1 corners", images, [1, 1], [(0, 0)]),
        (ValueError, "which should be integers, one for each cutout, and not [0.5]", images, [0.5], [(0, 0)]),
        (ValueError, "which should be integers, one for each cutout, and not 1", images, 1, [(0, 0)]),
        (ValueError, "which should be integers", images, np.array([True]), [(0, 0)]),
        (ValueError, "which should be integers", images, [[0, 1]], [(0, 0)]),
        (ValueError, "images should be a list of open images, and not []", [], [], []),
        (ValueError, "images should be a list of open images, and not <torchfits.im", images[0], [0], [(0, 0)]),
        (TypeError, "images should be a list of open images, but images[1] is 'b'", [images[0], "b"], [1], [(0, 0)]),
        (ValueError, "image 1 has the shape (4, 20, 30), and image 0 has (20, 30)", [images[0], cube], [1], [(0, 0)]),
        (ValueError, "some of these images have cutouts of float32 and some of int32", [cube, mask], [0], [(0, 0)]),
    ):  # fmt: skip
        with pytest.raises(error, match="^" + re.escape(text)):
            torchfits.image.cutouts(*arguments, 8, 8)
    with pytest.raises(ValueError, match=r"image 0: this image can be read as float32 or float64, and not as int32$"):
        torchfits.image.cutouts([images[0], mask], [1, 0], [(0, 0)] * 2, 8, 8, dtype="int32")
    with pytest.raises(ValueError, match=r"With a number for the pixels outside \(`fill`\), it may$"):
        torchfits.image.cutouts(images, [0], [(0, 0)], 21, 8)


def test_a_damaged_file_among_many_has_its_name_in_the_error(images, tmp_path):
    path = tmp_path / "damaged.fits"
    fitsio.write(path, np.random.default_rng(1).integers(0, 9999, (64, 64), "i2"), compress="GZIP_1", tile_dims=[8, 64])
    content = path.read_bytes().rstrip(b"\0")
    path.write_bytes((content[:-1000] + b"\xff" * 1000).ljust(-(-len(content) // 2880) * 2880, b"\0"))
    images.append(open_image(path))
    corners = [(0, 0)] * 4
    with pytest.raises(OSError, match=f"^image 3: {re.escape(str(path))}, HDU 1: tile "):
        torchfits.image.cutouts(images, [0, 3, 1, 3], [*corners[:3], (50, 0)], 8, 8, threads=2)
    # The rest of it is fine.
    assert np.isfinite(torchfits.image.cutouts(images, [0, 3, 1, 3], corners, 8, 8)).all()


def test_every_image_is_read_as_its_file_is_now(images, tmp_path):
    before = torchfits.image.cutouts(images, [0, 1, 2], [(0, 0)] * 3, 20, 30)
    with fitsio.FITS(tmp_path / "2.fits", "rw") as file:
        file[0].write(np.full((20, 30), 9, "f4"))
    after = torchfits.image.cutouts(images, [0, 1, 2], [(0, 0)] * 3, 20, 30, threads=2)
    assert (before == np.arange(3)[:, None, None]).all() and (after == np.array([0, 1, 9])[:, None, None]).all()


def test_tensors_of_other_libraries(images, tmp_path):
    torch = pytest.importorskip("torch")
    names = [tmp_path / f"{number}.fits" for number in range(3)]
    corners = torch.zeros(4, 2, dtype=torch.int32)
    found = torchfits.image.cutouts(
        [torchfits.open_image(name) for name in names], torch.tensor([2, 1, 0, 1]), corners, 3, 4
    )
    assert isinstance(found, torch.Tensor) and found.shape == (4, 3, 4) and found[:, 0, 0].tolist() == [2, 1, 0, 1]
    # The first image decides.
    plain = torchfits.image.cutouts([images[0], torchfits.open_image(names[1])], [1], [(0, 0)], 3, 4)
    assert isinstance(plain, np.ndarray)
