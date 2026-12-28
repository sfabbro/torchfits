"""Creating images, and writing the pixels of those that are not compressed."""

import ctypes
from ctypes import c_int, c_long

import numpy as np
import pytest
from both import Both, libraries

KINDS = [8, 10, 16, 20, 32, 40, 64, 80, -32, -64]
"""Of images: BITPIX, and the codes of CFITSIO for types that FITS does not have."""
CODES = {
    "u1": 11,
    "i1": 12,
    "u2": 20,
    "i2": 21,
    "u4": 30,
    "i4": 31,
    "u8": 80,
    "i8": 81,
    "f4": 42,
    "f8": 82,
}
"""Of pixels in memory."""


def longs(*numbers):
    return (c_long * max(len(numbers), 1))(*numbers)


def noise(kind, count, chance, stored=None):
    """Pixels of any size, and close to the limits of what a file with BITPIX = `stored` holds."""
    if kind[0] == "f":
        pixels = chance.normal(size=count) * 10.0 ** chance.integers(-3, 21, count)
        # For the largest integers, what C does with numbers just above them is not defined.
        limits = [127, 128, 255, 32767, 65535, 2**31, 2**32, 2**63, 2**64]
        limits = chance.choice(limits[:-2] if stored in (64, 80) else limits, count)
        pixels = np.where(
            chance.random(count) < 0.3, limits + chance.choice([-1, -0.5, -0.49, 0, 0.49, 0.5], count), pixels
        )
        pixels = pixels.astype(kind)
        if stored is None or stored < 0:
            pixels[chance.random(count) < 0.1] = chance.choice([np.nan, np.inf, -np.inf, -0.0, 1e-40])
        return pixels
    limits = np.iinfo(kind)
    pixels = chance.integers(limits.min, limits.max, count, kind, endpoint=True)
    small = chance.integers(max(limits.min, -300), min(limits.max, 300), count).astype(kind)
    return np.where(chance.random(count) < 0.5, pixels, small)


def write(both, pixels, first=1, **options):
    kind, data = CODES[pixels.dtype.str[1:]], pixels.ctypes.data
    return both.fits_write_pixels(kind, first, pixels.size, data, 1, None, None, **options)


@pytest.mark.parametrize("kind", KINDS)
def test_headers(tmp_path, kind):
    """The cards of images with 0 to 9 axes and more, as the first HDU and as other ones."""
    with Both(tmp_path) as both:
        both.create()
        for count in [*range(10), 20]:
            axes = longs(*range(3, 3 - count, -1)) if count < 4 else longs(*[1] * count)
            both.ffcrim(kind, count, axes)
            both.members()
        both.ffcrim(kind, 2, longs(0, 5))
        both.ffcrim(kind, 0, None)


@pytest.mark.parametrize("wrong", [(7, 1, 5), (0, 1, 5), (16, -1, 5), (16, 1000, 5), (16, 2, 5, -7), (24, 1, -5)])
def test_images_that_cannot_be(tmp_path, wrong):
    both = Both(tmp_path)
    both.create()
    kind, count, *axes = wrong
    both.ffcrim(kind, count, longs(*axes))
    assert both.status
    # CFITSIO has written the first cards by then, and we have not, so closing the files fails in two ways.
    for library, handle in zip(libraries(), both.handles):
        assert library.functions.ffclos(handle, ctypes.byref(c_int()))
        library.messages()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("pixel", CODES)
def test_pixels_of_all_types(tmp_path, kind, pixel):
    """Every type in memory into every type of image, in parts of any size, and into several HDUs."""
    if kind == 80 and pixel[0] == "f":
        pytest.skip("CFITSIO converts negative numbers here in a way that C does not define")
    chance = np.random.default_rng(KINDS.index(kind))
    with Both(tmp_path) as both:
        both.create()
        for shape in [(7,), (90, 50), (3, 40, 100)]:
            both.ffcrim(kind, len(shape), longs(*shape[::-1]))
            count = int(np.prod(shape))
            pixels = noise(pixel, count, chance, kind)
            cuts = sorted({0, count, *chance.integers(0, count, 3).tolist()})
            for start, end in zip(cuts, cuts[1:]):
                write(both, pixels[start:end], start + 1)
                both.members()
        both.ffmahd(2, None)
        write(both, noise(pixel, 1000, chance, kind), 1500)
        both.ffpscl(0.5, 100.0)
        write(both, noise(pixel, 1000, chance, kind), 2500)
        both.ffpscl(0.0, 1.0)
