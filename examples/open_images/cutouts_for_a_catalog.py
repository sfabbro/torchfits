"""Find the image of each object of a catalog, and write all cutouts into one file.

    python cutouts_for_a_catalog.py                              # with a made-up sky
    python cutouts_for_a_catalog.py catalog.csv stk-*.fits       # with your files
    python cutouts_for_a_catalog.py --size 128 --hdu SCI --ra RAJ2000 --dec DEJ2000 \
        --keep type catalog.fits stk-*.fits
    python cutouts_for_a_catalog.py --keep label --out list.csv \
        catalog.fits stk-*.fits                                  # the list for train.py

The catalog can be any table that astropy reads, with positions in degrees. Each object
comes from the image in which it is the farthest from an edge. Pixels that this image
does not have are NaN. An object that is in none of the images gets no cutout.

The file, cutouts.fits, has the cutouts as one image of shape (n, size, size), and a
table with a row for each of them: `row`, which is its row in the catalog, `image`, its
pixel `y` and `x` there, and the columns of the catalog that `--keep` names. If `--out`
ends with .csv, that is only the table, and no pixel is read. It needs astropy.
"""

import argparse
import math
import warnings

import numpy as np
from astropy import units
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.wcs import WCS

import torchfits
from torchfits.hdu import HDUList, TableHDU, TensorHDU


def choose(images, hdu, sky):
    """For each position, the number of the best image, or -1, and its pixel (y, x)."""
    chosen = np.full(len(sky), -1)
    centers = np.zeros((len(sky), 2), "i8")
    # Pixels to the nearest edge. The outermost pixel reaches half a pixel beyond 0.
    depth = np.full(len(sky), -0.5)
    for number, path in enumerate(images):
        with torchfits.open_image(path, hdu=hdu, framework="numpy") as image:
            height, width = image.shape[-2:]
            x, y = WCS(image.header).celestial.world_to_pixel(sky)
        to_edge = np.min([y, x, height - 1 - y, width - 1 - x], axis=0)
        # Also False for NaN, which stands for positions on the other side of the sky
        is_better = to_edge > depth
        chosen[is_better], depth[is_better] = number, to_edge[is_better]
        centers[is_better] = np.rint(np.stack((y, x), axis=1)[is_better])
    return chosen, centers


def cut(images, hdu, chosen, centers, size):
    """The cutouts, in the order of the positions."""
    cutouts = np.empty((len(chosen), size, size), "f4")
    for number, path in enumerate(images):
        here = np.flatnonzero(chosen == number)
        # Each corner is the lowest pixel (y, x) of its cutout.
        corners = centers[here] - size // 2
        with torchfits.open_image(path, hdu=hdu, framework="numpy") as image:
            # One call for all positions of an image
            cutouts[here] = image.cutouts(corners, size, size, fill=math.nan)
    return cutouts


def make(
    catalog, images, out="cutouts.fits", hdu=None, size=64, ra="ra", dec="dec", keep=()
):
    warnings.simplefilter("ignore", units.UnitsWarning)  # about units of other columns
    table = Table.read(catalog)
    sky = SkyCoord(table[ra], table[dec], unit=units.deg)
    chosen, centers = choose(images, hdu, sky)
    rows = np.flatnonzero(chosen >= 0)
    chosen, (y, x) = chosen[rows], centers[rows].T
    names = np.array(images, str)[chosen]
    of_each = Table({"row": rows, "image": names, "y": y, "x": x})
    for name in keep:
        of_each[name] = table[name][rows]
    if out.endswith(".csv"):
        of_each.write(out, overwrite=True)
        print(f"{out}: {len(rows)} of {len(table)} objects")
        return
    cutouts = cut(images, hdu, chosen, centers[rows], size)
    columns = {name: np.asarray(of_each[name]) for name in of_each.colnames}
    HDUList([TensorHDU(cutouts), TableHDU(columns)]).write(out, overwrite=True)

    at_edges = np.isnan(cutouts).any(axis=(1, 2)).sum()
    print(f"{out}: {len(rows)} cutouts of {len(table)} objects.")
    print(f"{at_edges} of them have missing pixels.")
    look(out)


def look(path):
    """What a training does with this file: it takes any cutouts in any order, and their
    rows in the table."""
    with torchfits.open_image(path, framework="numpy") as image:
        some = np.random.default_rng(1).permutation(image.shape[0])[:3]
        starts = [(one, 0, 0) for one in some]
        batch = image.read(starts, (1, *image.shape[1:]))[:, 0]
    print(f"A batch of shape {batch.shape} from it:")
    print(torchfits.table.read_astropy(path, 1)[some])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("catalog", nargs="?")
    parser.add_argument("images", nargs="*")
    parser.add_argument("--out", default="cutouts.fits")
    parser.add_argument("--hdu", help="name or number of the image in each file")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--ra", default="ra")
    parser.add_argument("--dec", default="dec")
    parser.add_argument("--keep", default="", help="columns, with commas between them")
    options = parser.parse_args()
    options.keep = options.keep.split(",") if options.keep else []
    if options.catalog is None:
        import made_up_sky

        sky = made_up_sky.survey()
        options.catalog, options.images = sky.catalog, sky.images
        options.keep = ["label"]
    if options.hdu and options.hdu.isdigit():
        options.hdu = int(options.hdu)
    make(**vars(options))
