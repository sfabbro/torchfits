"""Add up the cutouts of many faint objects with NumPy, to see what none shows alone.

    python numpy_only.py                             # with an image that it makes
    python numpy_only.py image.fits positions.csv    # with yours, and a line `y,x` for
                                                     # each object, counted from 0

It takes a batch of cutouts at a time into the same memory, so any number of objects
will do. Numbers have 64 bits, because sums of many float32 lose digits.
"""

import math
import sys

import numpy as np

import torchfits

SIZE = 33  # odd, so that one pixel is in the middle
BATCH = 256


def stacked(path, centers):
    """The mean of the cutouts around these pixels (y, x), without missing pixels."""
    total, count = np.zeros((SIZE, SIZE)), np.zeros((SIZE, SIZE), "i8")
    room = np.empty((BATCH, SIZE, SIZE))
    corners = np.asarray(centers) - SIZE // 2
    with torchfits.open_image(path, framework="numpy") as image:
        for first in range(0, len(corners), BATCH):
            some = corners[first : first + BATCH]
            cutouts = room[: len(some)]
            options = {"dtype": "float64", "fill": math.nan, "threads": 4}
            image.cutouts(some, SIZE, SIZE, out=cutouts, **options)
            total += np.nansum(cutouts, axis=0)
            count += np.isfinite(cutouts).sum(axis=0)
    return total / count


def make(objects=2000):
    """An image with objects that are fainter than its noise, and where they are."""
    import made_up_sky

    path, rng = made_up_sky.FOLDER / "faint.fits", np.random.default_rng(2)
    pixels = rng.normal(0, 1, (1000, 1200))
    y, x = rng.integers(0, 1000, objects), rng.integers(0, 1200, objects)
    pixels[y, x] += 0.5
    made_up_sky.write_fits(path, (pixels.astype("f4"), {}))
    return path, np.stack((y, x), axis=1)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        path, positions = sys.argv[1:]
        centers = np.loadtxt(positions, "i8", delimiter=",", skiprows=1, ndmin=2)
    else:
        path, centers = make()
    mean = stacked(path, centers)
    middle = mean[SIZE // 2, SIZE // 2]
    others = np.delete(mean.ravel(), mean.size // 2)
    print(f"The mean of {len(centers)} cutouts: {middle:.2f} in the middle,")
    print(f"and {others.std():.2f} of noise around it")
