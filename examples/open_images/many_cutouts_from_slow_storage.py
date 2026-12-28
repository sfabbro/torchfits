"""Many cutouts from a file that is slow to read, with an index that stays.

    python many_cutouts_from_slow_storage.py                 # an image that it makes
    python many_cutouts_from_slow_storage.py /arc/stk-r.fits ~/stk-r.index    # yours

An image that is compressed with RICE_1 consists of tiles: rows, squares, or all of the
image in one. A decoder has to begin at the start of a tile, unless somebody knows its
state at another place. An index has such states for places all over the image. It pays
if tiles are much larger than cutouts, and if somebody comes back to the file, in
another program or in many processes at once.
"""

import os
import sys

import numpy as np

import torchfits


def open_with_index(path, index):
    """The image with its index, which is made if it is not there, or if it is about
    another version of the image."""
    try:
        return torchfits.open_image(path, index=index, framework="numpy")
    except OSError as error:
        print(f"No index yet: {error}")
    with torchfits.open_image(path, framework="numpy") as image:
        # This reads all of the image once, or as much as is not in memory.
        image.save_index(index)
    return torchfits.open_image(path, index=index, framework="numpy")


def look(path, index, n=100, size=64):
    with open_with_index(path, index) as image:
        print(f"{image}, in tiles of {' x '.join(map(str, image.tile))}")
        print(f"{os.path.getsize(path):,} bytes")
        print(f"{os.path.getsize(index):,} bytes for the index")

        rng = np.random.default_rng(4)
        sides = image.shape[-2:]
        corners = np.stack([rng.integers(0, side - size, n) for side in sides], axis=1)
        for few in corners[:1], corners:
            # What these cutouts take from the file, as long as the image is not in
            # memory. This reads the index only.
            cost = image.explain(few, size, size)
            print(f"{len(few)} of {size} x {size} pixels:", end=" ")
            print(f"{cost['bytes']:,} bytes in {cost['requests']} reads, and")
            print(f"  {cost['decoded_per_wanted']:.1f} pixels to decode for each one")

        # All in one call. It puts reads together that are close to each other, and has
        # many of them open at once.
        cutouts = image.cutouts(corners, size, size, threads=4)
        print(f"Read {cutouts.shape}, with the mean {np.nanmean(cutouts):.2f}")


def make():
    """An image that is a single tile, as those of ZTF are."""
    import made_up_sky

    pixels = np.random.default_rng(5).normal(100, 10, (2000, 2400)).astype("i2")
    path = made_up_sky.FOLDER / "one-tile.fits"
    path.parent.mkdir(exist_ok=True)
    tiles = {"compress": "RICE_1", "tile_shape": pixels.shape}
    torchfits.write(path, pixels, overwrite=True, **tiles)
    return path


if __name__ == "__main__":
    if len(sys.argv) > 1:
        path = sys.argv[1]
        index = sys.argv[2] if len(sys.argv) > 2 else f"{path}.index"
    else:
        path = make()
        index = path.with_suffix(".index")
    look(path, index)
