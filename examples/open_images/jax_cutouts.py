"""The brightness of objects, measured on batches of cutouts in a compiled function.

    python jax_cutouts.py                             # on an image that it makes
    python jax_cutouts.py image.fits positions.csv    # on yours, with a line `y,x` for
                                                      # each object, counted from 0

Reading happens outside of `jax.jit`, because a compiled function cannot open files, and
the positions have to be there as numbers. The batch is an argument of the function. It
needs JAX.
"""

import math
import sys

import jax
import jax.numpy as jnp
import numpy as np

import torchfits

# Before the first array. Without it, float64 and int64 are errors.
jax.config.update("jax_enable_x64", True)

SIZE = 33
BATCH = 128  # All batches have the same shape, so JAX compiles the function once.


@jax.jit
def brightness(cutouts):
    """The sum of the pixels near the middle of each cutout, without the background."""
    y, x = jnp.mgrid[:SIZE, :SIZE] - SIZE // 2
    distance = jnp.hypot(y, x)
    around = jnp.where(distance > 13, cutouts, jnp.nan)
    background = jnp.nanmedian(around, axis=(1, 2), keepdims=True)
    inside = jnp.where(distance < 10, cutouts - background, 0)
    return jnp.nansum(inside, axis=(1, 2))


def measure(path, centers):
    corners = np.asarray(centers) - SIZE // 2
    # The last batch gets places beside the image, whose cutouts have only `fill`.
    missing = -len(corners) % BATCH
    corners = np.concatenate((corners, np.full((missing, 2), -SIZE)))
    options = {"dtype": "float64", "fill": math.nan}
    found = []
    with torchfits.open_image(path, framework="jax") as image:
        for first in range(0, len(corners), BATCH):
            some = corners[first : first + BATCH]
            cutouts = image.cutouts(some, SIZE, SIZE, **options)
            # They are in the memory of the CPU.
            cutouts = jax.device_put(cutouts, jax.devices()[0])
            found.append(brightness(cutouts))
    return np.concatenate(found)[: len(centers)]


def make():
    """An image with stars on a grid, where they are, and how bright."""
    import made_up_sky as sky

    path, rng = sky.FOLDER / "stars.fits", np.random.default_rng(3)
    pixels = rng.normal(100, 1, (sky.SIDE, sky.SIDE))
    centers = np.stack(np.mgrid[25:775:50, 25:775:50], axis=-1).reshape(-1, 2)
    fluxes = rng.uniform(5e3, 5e4, len(centers))
    for (y, x), flux in zip(centers, fluxes):
        sky.add(pixels, x, y, 1.5, flux)
    sky.write_fits(path, (pixels.astype("f4"), {}))
    return path, centers, fluxes


if __name__ == "__main__":
    if len(sys.argv) == 3:
        path, positions = sys.argv[1:]
        centers = np.loadtxt(positions, "i8", delimiter=",", skiprows=1, ndmin=2)
        print(*measure(path, centers), sep="\n")
    else:
        path, centers, fluxes = make()
        found = measure(path, centers)
        error = abs(found / fluxes - 1).max()
        print(f"{len(found)} stars, {found.dtype}: the largest error is {error:.1%}")
