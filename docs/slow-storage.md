# Slow Storage, and an Index

This page is for [images that stay open](open-images.md) on a shared file system or on a
disk that turns, and for programs that open the same files again and again. For images
that are in the memory of the system, you need nothing of it.

An index is a small file that belongs to one image. It tells torchfits where in the
compressed bytes it can start to decode.

```python
import numpy as np

import torchfits

path, index = "made-up-sky/one-tile.fits", "made-up-sky/one-tile.index"
with torchfits.open_image(path, framework="numpy") as image:
    image.save_index(index)  # reads the whole image once

with torchfits.open_image(path, index=index, framework="numpy") as image:
    corners = np.random.default_rng(4).integers(0, 1900, (100, 2))
    cost = image.explain(corners[:1], 64, 64)
    cutouts = image.cutouts(corners, 64, 64, threads=4)

# For example {'bytes': 114800, 'requests': 1, 'cells': 128, 'decoded_per_wanted': 2.0}
print(cost)
```

[`many_cutouts_from_slow_storage.py`](published-examples/open_images/many_cutouts_from_slow_storage.py)
makes this image, and does the same with yours:
`python many_cutouts_from_slow_storage.py IMAGE INDEX`.

## Whether an index pays

A compressed image consists of tiles, whose size is `image.tile`. A decoder has to begin
at the start of a tile. torchfits notes where it has been, so the second visit to a tile
is quick even without an index. A saved one helps the first visit, in each process that
opens the file.

| Tiles | For example | An index |
| --- | --- | --- |
| the whole image, or many rows | ZTF | always pays. Without it, the first cutout has to decode all pixels before it |
| rows | Pan-STARRS, DES, MegaCam | pays if you open the file often and take a few cutouts each time |
| small squares | Legacy Survey | hardly ever pays |
| not RICE_1, or no compression | masks with GZIP or HCOMPRESS | never pays. The file is empty but for its head |

`torchfits.image.info` shows the compression of each image. [The format of the
index](https://github.com/astroai/torchfits/blob/main/rust/docs/index-format.md) has
measured times for five surveys, with and without one.

## How long it takes

These are the images of [the table about speed](performance.md#open-images), on the same
machine, and torchfits 1.4.1 for comparison:

- **The first cutout from an open image** takes 0.02 to 0.21 ms, and 7.4 ms from the
  single tile of ZTF, or 0.6 ms with a saved index. 1.4.1 needs 0.06 to 2.8 ms, and 45
  ms for ZTF.
- **One cutout from a file that is not open** takes 0.05 to 0.7 ms with a saved index,
  and 1.4.1 needs 0.04 to 71 ms. From a cold disk these are 0.3 to 1.3 ms and 0.6 to 76
  ms.
- **100 cutouts from a file on a cold disk** take 1 to 39 ms, and 1.4.1 needs 16 to 330
  ms.
- **On storage that is shared over a network**, nearly all of the time is waiting.
  torchfits notices this and reads up to 64 ranges at once. On `/arc` at CANFAR it
  opened a file and read 65 cutouts in 70 to 340 ms, and 1.4.1 in 260 to 1,490 ms.

## Where to keep it

- An index has at most a tenth of the size of the compressed image, and 2 to 5 per cent
  for those of the surveys above.
- It may lie anywhere: beside the image, or on a quicker disk if you cannot write there.
  Its name is up to you.
- Any number of processes may use it, and save it, at the same time.
- `save_index` replaces an old index, and refuses to replace any other file.
- **If the image changes**, `torchfits.open_image(path, index=index)` is an error that
  says "it belongs to another image". Make a new one then, as `open_with_index` does in
  the example. A copy of the image with the same bytes can use the same index.

## How to read `explain`

`image.explain(corners, height, width)` says what these cutouts take from the file if
nothing is in memory:

- `bytes` and `requests`: how much is read, and in how many pieces. On a network each
  round of requests waits for some milliseconds, and 64 of them can be under way at
  once. So `requests / 64` rounds and `bytes` tell how long it takes.
- `decoded_per_wanted`: how many pixels are decoded for each one that you get. With an
  index it is 1 to 2 for cutouts of 64 x 64 pixels. If it is much larger, your cutouts
  are smaller than what the codec can decode at once.

It needs to know the tiles that these cutouts touch. With an index that is quick.
Without one it reads and decodes them.

## What else helps

- **Ask for all cutouts of an image in one call.** torchfits then puts ranges together
  that are close to each other, and has many reads under way at the same time. One call
  for each cutout waits each time.
- **Copy what you need again and again** to a disk of the machine: the image, as
  [`stage()`](api-remote.md#stage) does it, or [a file of
  cutouts](training-on-cutouts.md#from-the-images-or-from-a-file-of-cutouts).
- **Leave `readers` and `gap` alone**, unless you have measured that other numbers are
  better. torchfits sees how long its reads take, and chooses them.
- **Unpack files that gzip has packed as a whole** (`.fits.gz`), because all of such a
  file is [read for a single cutout](training-on-cutouts.md#memory). For images that you
  compress yourself, take tiles, as `torchfits.write(..., compress="RICE_1")` makes
  them. It rounds floats, unless you tell it not to: see
  [Compress](cookbook.md#compress).
