"""Images of a sky that does not exist, for examples that get no files of yours.

    python made_up_sky.py        # writes everything into the folder made-up-sky

The other examples import this file. Nothing here has to do with torchfits, and you need
none of it for your own images. It needs NumPy only.
"""

import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np

FOLDER = Path("made-up-sky")
SIDE = 800  # pixels of an image on each side
SCALE = 0.5 / 3600  # degrees for a pixel
CENTERS = [(150.0, 2.2), (150.09, 2.2), (150.045, 2.29)]  # of the images, which overlap
STAR, GALAXY = 0, 1
WIDTHS = 1.2, 2.6  # pixels, of a star and of a galaxy


class Sky(NamedTuple):
    images: list[Path]  # each has the HDUs SCI and MASK
    catalog: Path  # `ra,dec,label,flux` of each object, also of some outside the images
    positions: Path  # `image,y,x,label` of each object in each image, counted from 0


def survey(folder=FOLDER, objects=1500, seed=1):
    """Write three images that overlap, and a catalog of the objects in them."""
    folder, rng = Path(folder), np.random.default_rng(seed)
    ra, dec = rng.uniform(149.93, 150.16, objects), rng.uniform(2.13, 2.36, objects)
    label, flux = rng.integers(0, 2, objects), 10 ** rng.uniform(2.8, 4, objects)
    images, positions = [], []
    for number, center in enumerate(CENTERS):
        x, y = pixels_of(ra, dec, center)
        pixels = rng.normal(100, 1, (SIDE, SIDE))
        for one in range(objects):
            add(pixels, x[one], y[one], WIDTHS[label[one]], flux[one])
        mask = np.zeros((SIDE, SIDE), "i4")
        for column in rng.integers(0, SIDE, 12):  # a detector has some bad columns
            pixels[:, column], mask[:, column] = 60000, 1
        path = folder / f"field-{number}.fits"
        science = {"EXTNAME": "SCI", "OBJECT": f"field {number}", **wcs_of(center)}
        flags = {"EXTNAME": "MASK"}
        write_fits(path, (None, {}), (pixels.astype("f4"), science), (mask, flags))
        images.append(path)
        row, column = np.rint(y).astype(int), np.rint(x).astype(int)
        is_inside = (0 <= row) & (row < SIDE) & (0 <= column) & (column < SIDE)
        for one in np.flatnonzero(is_inside):
            positions.append((path, row[one], column[one], label[one]))
    catalog = zip(ra, dec, label, flux)
    write_csv(folder / "catalog.csv", ("ra", "dec", "label", "flux"), catalog)
    write_csv(folder / "positions.csv", ("image", "y", "x", "label"), positions)
    return Sky(images, folder / "catalog.csv", folder / "positions.csv")


def pixels_of(ra, dec, center):
    """The column and the row of positions, counted from 0, in the projection TAN."""
    ra, dec, (ra_0, dec_0) = np.radians(ra), np.radians(dec), np.radians(center)
    ahead = np.cos(dec) * np.cos(ra - ra_0)
    depth = np.sin(dec_0) * np.sin(dec) + np.cos(dec_0) * ahead
    east = np.cos(dec) * np.sin(ra - ra_0) / depth
    north = (np.cos(dec_0) * np.sin(dec) - np.sin(dec_0) * ahead) / depth
    middle = (SIDE - 1) / 2
    return middle - np.degrees(east) / SCALE, middle + np.degrees(north) / SCALE


def wcs_of(center):
    """The same as cards of a header, in which the first pixel has the number 1."""
    ra, dec = center
    return {
        **{"CTYPE1": "RA---TAN", "CRVAL1": ra, "CRPIX1": (SIDE + 1) / 2},
        **{"CTYPE2": "DEC--TAN", "CRVAL2": dec, "CRPIX2": (SIDE + 1) / 2},
        **{"CDELT1": -SCALE, "CDELT2": SCALE},
    }


def add(pixels, x, y, width, flux):
    """Put an object into an image, if some of it is there."""
    reach = int(5 * width) + 1
    rows, columns = (
        np.arange(max(round(place) - reach, 0), min(round(place) + reach + 1, SIDE))
        for place in (y, x)
    )
    if len(rows) and len(columns):
        distance = (rows[:, None] - y) ** 2 + (columns - x) ** 2
        height = flux / (2 * np.pi * width**2)
        pixels[np.ix_(rows, columns)] += height * np.exp(-distance / (2 * width**2))


def write_fits(path, *images):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(fits_of(*images))


def fits_of(*images):
    """The bytes of a FITS file with images that are not compressed, each of them as its
    pixels, or None, and more cards for its header."""
    parts = []
    for number, (pixels, more) in enumerate(images):
        kind = {"XTENSION": "IMAGE"} if number else {"SIMPLE": True}
        if pixels is None:
            pixels, sides = np.zeros(0, "u1"), {}
        else:
            axes = enumerate(reversed(pixels.shape), 1)
            sides = {f"NAXIS{axis}": side for axis, side in axes}
        bitpix = 8 * pixels.itemsize * (-1 if pixels.dtype.kind == "f" else 1)
        count = {"PCOUNT": 0, "GCOUNT": 1} if number else {}
        size = {"BITPIX": bitpix, "NAXIS": len(sides), **sides}
        cards = {**kind, **size, **count, **more}
        lines = [f"{name:8}= {value_of(value)}" for name, value in cards.items()]
        header = "".join(line.ljust(80) for line in [*lines, "END"])
        parts.append(blocks(header.encode(), b" "))
        parts.append(blocks(pixels.astype(pixels.dtype.newbyteorder(">")).tobytes()))
    return b"".join(parts)


def blocks(data, filler=b"\0"):
    """Everything in a FITS file takes a multiple of 2,880 bytes."""
    return data.ljust(-(-len(data) // 2880) * 2880, filler)


def value_of(value):
    if isinstance(value, str):
        return f"'{value:8}'"
    return f"{'FT'[value] if isinstance(value, bool) else value!s:>20}"


def write_csv(path, names, rows):
    with open(path, "w", newline="") as file:
        csv.writer(file).writerows([names, *rows])


if __name__ == "__main__":
    print(*survey(), sep="\n")
