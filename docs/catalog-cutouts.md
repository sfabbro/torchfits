# From a Catalog to Cutouts

You have a table with positions on the sky, and images. This page makes a cutout around
each position. The images are those of [the first steps](open-images.md#first-steps).
torchfits reads the header and the pixels, and Astropy knows from the header where on
the sky a pixel is.

```python
import math

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.wcs import WCS

import torchfits

SIZE = 64
path = "made-up-sky/field-0.fits"
table = Table.read("made-up-sky/catalog.csv")
sky = SkyCoord(table["ra"], table["dec"], unit="deg")

with torchfits.open_image(path, hdu="SCI") as image:
    rows, columns = WCS(image.header).world_to_array_index(sky)
    height, width = image.shape
    is_inside = (rows >= 0) & (rows < height) & (columns >= 0) & (columns < width)
    corners = np.stack((rows, columns), axis=1)[is_inside] - SIZE // 2
    cutouts = image.cutouts(corners, SIZE, SIZE, fill=math.nan)

table = table[is_inside]
print(
    len(sky),
    "objects,",
    tuple(cutouts.shape),
    "cutouts, and",
    len(table),
    "rows for them",
)
```

```text
1500 objects, (361, 64, 64) cutouts, and 361 rows for them
```

Row `i` of `table` belongs to `cutouts[i]`, because the same `is_inside` has chosen
both.

## What to decide

**Where the object is.** torchfits wants the corner of a cutout, and a catalog has its
middle. With `- SIZE // 2`, the object is in the pixel `[SIZE // 2, SIZE // 2]`. If
`SIZE` is odd, that is exactly the middle. `world_to_array_index` rounds to whole
pixels, and torchfits does not shift an image by parts of one.

**Rows first.** A corner is (y, x) here, and (x, y) for `torchfits.read_cutouts()`.
`world_to_array_index` returns rows and columns, in this order. `world_to_pixel` returns
x and y, which is the other one. Both come as two arrays, and `np.stack(.., axis=1)`
makes pairs of them. If you forget it, that is an error.

**Over the edge.** With `fill`, a cutout may reach out of the image, or lie beside it,
and the pixels that the image does not have get this number. NaN is a good choice for
floats, because missing pixels inside of the image are NaN as well. Without `fill`, one
such cutout is an error for the whole call. To leave them out instead, choose corners
from 0 to `height - SIZE` and `width - SIZE`.

**Objects that are elsewhere.** Without `is_inside`, all positions outside get a cutout
with nothing but `fill`, also those on the other side of the sky. That takes hardly any
time, but a training should not see them.

**Several images.** Where they overlap, an object is in more than one, and near an edge
one of them has more of its surroundings than the other.
[`cutouts_for_a_catalog.py`](published-examples/open_images/cutouts_for_a_catalog.py)
takes each object from the image in which it is the farthest from an edge. It writes all
cutouts into one file, with the row of the catalog for each of them, or with
`--out list.csv` only the image and the pixel of each object:

    python cutouts_for_a_catalog.py --size 64 catalog.csv stk-*.fits

**Several bands.** If their images have the same pixels, use the same corners for each
of them, and stack the results:
`torch.stack([image.cutouts(corners, 64, 64) for image in images], dim=1)`. A cube has
them in one file, and `cutouts` returns all its planes.

**Masks.** Read them with the same corners, and with a number that means "bad", for
example `fill=1`. They come in their own type if that has 32 bits or more, and else as
float32, unless you add `dtype=mask.dtype`.

## Results for DS9 and TOPCAT

A table with a new column, and a cutout as an image of its own:

```python
table["brightest"] = np.nanmax(cutouts, axis=(1, 2))
torchfits.table.write("results.fits", table, overwrite=True)

y, x = corners[0]
header = torchfits.read_header(path, "SCI")
header["CRPIX1"] -= x  # the cutout begins at the pixel (y, x) of the image
header["CRPIX2"] -= y
torchfits.write("object-0.fits", cutouts[0], header=header, overwrite=True)

with torchfits.open_image("object-0.fits") as cutout:
    place = WCS(cutout.header).world_to_array_index(sky[is_inside][0])
print("In its cutout, the first object is at", *place)
```

```text
In its cutout, the first object is at 32 32
```

Without the new CRPIX, DS9 would show the cutout at another place on the sky.
[`whole_image.py`](published-examples/open_images/whole_image.py) writes an image and a
table that belong to a whole image.

## Single planes of a cube

`cutouts` returns all planes at each corner. To choose the planes as well, use `read`.
It takes a start for each box, with a number for every axis, and the sides of all boxes:

```python
made_up = np.arange(5, dtype="f4")[:, None, None] * np.ones((300, 200), "f4")
torchfits.write("cube.fits", made_up, overwrite=True)

with torchfits.open_image("cube.fits") as cube:
    starts = [(3, 100, 20), (0, 100, 20), (3, 230, 90)]  # plane, y, x
    boxes = cube.read(starts, (1, SIZE, SIZE), fill=math.nan)

print(tuple(boxes.shape), "from planes", boxes[:, 0, 0, 0].tolist())
```

```text
(3, 1, 64, 64) from planes [3.0, 0.0, 3.0]
```

With `(5, SIZE, SIZE)`, each box has five planes, from the one in its start on. Nothing
is read of the planes that no box needs, unless a compressed image has several of them
in one tile: `image.tile` says so.

## How many at once

Ask for all cutouts of an image in one call. Each of them then takes a third of the time
of a call of its own, and they are read in the order of the file, whatever the order of
the corners is. The result needs `4 * SIZE * SIZE` bytes for each cutout, 1.6 GB for
100,000 of 64 x 64 pixels. If this is too much, take some thousand at a time, sorted by
their rows.

If the images can stay open,
`torchfits.image.cutouts(images, which, corners, SIZE, SIZE, fill=math.nan)` reads from
many of them with one call: cutout `i` comes from the image `images[which[i]]`. [The
page about training](training-on-cutouts.md) uses it.

`threads=4` shares the work among four threads. If the images are on a network, or their
tiles are large, read about [storage and the index](slow-storage.md).
