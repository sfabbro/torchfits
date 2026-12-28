"""Names of files that ask for a part of an image, such as `image.fits[1][2:5,-*]`, against slices of NumPy."""

import warnings
from random import Random

import numpy as np
import pytest
from astropy.io import fits

from torchfits import _native

TYPES = ["u1", "i1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"]


def part(random, side):
    """A part of an axis as a name says it, where pixels count from 1 and the end belongs to it, and as a slice."""
    step = random.choice([1, 1, 1, 2, 3, 4])
    if random.random() < 0.4:
        whole = ("*", slice(None)), ("-*", slice(None, None, -1)), (f"*:{step}", slice(None, None, step))
        return random.choice(whole)
    first, last = random.randint(1, side), random.randint(1, side)
    text = f"{first}:{last}" if step == 1 else f"{first}:{last}:{step}"
    if first <= last:
        return text, slice(first - 1, last, step)
    return text, slice(first - 1, last - 2 if last > 1 else None, -step)


@pytest.mark.parametrize("codec, types", [(None, TYPES), ("RICE_1", TYPES[:6]), ("GZIP_1", [*TYPES[:6], "f4"])])
def test_a_section_is_a_slice(codec, types, tmp_path):
    random, path = Random(4), str(tmp_path / "image.fits")
    for i in range(100):
        shape = tuple(random.randint(1, 12) for _ in range(random.randint(1, 4 if codec is None else 3)))
        pixels = np.random.default_rng(i).integers(0, 100, shape).astype(random.choice(types))
        if codec is None:
            image = fits.ImageHDU(pixels)
        else:
            image = fits.CompImageHDU(pixels, compression_type=codec, quantize_level=0)
        if codec is None and pixels.dtype == "i2":
            image.header["BLANK"] = 5
            pixels = np.where(pixels == 5, np.nan, pixels).astype("f4")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits.HDUList([fits.PrimaryHDU(), image]).writeto(path, overwrite=True)
        for _ in range(4):
            texts, slices = zip(*(part(random, side) for side in shape[::-1]), strict=True)
            name = f"{path}[1][{','.join(texts)}]"
            found, expected = np.asarray(_native.read_image(name, 0)), pixels[slices[::-1]]
            assert found.dtype == expected.dtype, name
            assert np.array_equal(found, expected, equal_nan=found.dtype.kind == "f"), name
