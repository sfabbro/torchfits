# Open Images

`torchfits.open_image` opens one image and keeps it open, for programs that take many
pieces out of it: cutouts around the objects of a catalog, or batches for training. It
reads and decodes only what a piece needs. The pixels come as tensors of PyTorch, or as
arrays of JAX or NumPy.

| You want | Use |
|---|---|
| a whole image, once | [`read()`](api-core-io.md#read) |
| one box, or one batch of cutouts, from a file or a URL | [`read_subset()`](api-core-io.md#read_subset), [`read_cutouts()`](api-core-io.md#read_cutouts) |
| many requests to the same images, cutouts from many images in one call, arrays of JAX or NumPy, or an index for slow storage | `open_image()`, on this page |

!!! warning "Rows first"
    Positions are (y, x) here, in the order of `image.shape` and of `data[y, x]` in
    NumPy. `read_subset()` and `read_cutouts()` want x first, as DS9 and the headers do.

This page goes from a file to its pixels. For positions on the sky, go on with
[From a catalog to cutouts](catalog-cutouts.md), and for the training of a network with
[Training on cutouts](training-on-cutouts.md).

## First steps

The programs on these pages read images of a sky that does not exist. In a copy of the
repository, this writes them into the folder `made-up-sky`:

    python examples/open_images/made_up_sky.py

It needs NumPy, and everything about the sky needs Astropy. Or put the name of a file of
yours in the place of these.

```python
import torchfits

path = "made-up-sky/field-0.fits"
for hdu in torchfits.image.info(path):
    print(hdu)

with torchfits.open_image(path) as image:
    print(image.shape, image.dtype)
    cutouts = image.cutouts([(368, 368), (100, 200)], 64, 64)

print(cutouts.shape, cutouts.dtype)
```

```text
   0                           image          no pixels
   1  SCI                      image          800 x 800                float32
   2  MASK                     image          800 x 800                int32
(800, 800) torch.float32
torch.Size([2, 64, 64]) torch.float32
```

The cutouts are one tensor of PyTorch, with a place for each corner.
`torchfits.open_image(path, framework="numpy")` gives arrays of NumPy, and
`framework="jax"` those of JAX. Whatever it is, `np.asarray(image)` reads the whole
image as an array, and `plt.imshow(image)` shows it.

## Which image

A file has one or more HDUs, and each can hold an image or a table.
`torchfits.image.info` lists them, and so does `torchfits info FILE` in a shell.
`torchfits.open_image(path)` takes the first one with pixels. For another one, say

```python
torchfits.open_image(path, hdu=2)  # its number, counted from 0
torchfits.open_image(path, hdu="MASK")  # its name, in letters of any size
torchfits.open_image(path, hdu=("MASK", 1))  # its name and its version, which is EXTVER
```

The name of the file has no brackets here, as in `field-0.fits[2]`, and is no URL.

## Where a pixel is

A position is always (y, x): the row and then the column, both counted from 0. So
`cutouts[0]` above holds the pixels `data[368:432, 368:432]` of the whole image, and the
corner of a cutout is its pixel with the lowest numbers.

               x = 200         x = 263
    y = 163      +----------------+
                 |                |        image.cutouts([(100, 200)], 64, 64)
                 |  64 x 64       |
                 |                |        cutouts[0][0, 0] is the pixel (100, 200),
    y = 100      +----------------+        and cutouts[0][0, 1] is its neighbour (100, 201)

This is how DS9 shows it, with row 0 at the bottom. Matplotlib needs `origin="lower"`
for that:

```python
import matplotlib.pyplot as plt

plt.imshow(cutouts[0], origin="lower")
plt.savefig("cutout.png")
```

DS9 and the headers of FITS files count from 1 and say (x, y). So the pixel that DS9
calls (201, 101) is (100, 200) here.

## A box of any size

`cutouts` is for many places of one size. `read` gives the whole image, or a box with a
start and a side for each axis:

```python
image = torchfits.open_image(path)
image.read()  # everything
image.read((0, 100))  # everything from this pixel on
image.read((10, 20), (200, 300))  # 200 rows and 300 columns
```

They differ in the type of their results. `read` returns the type that holds all values
of the image, and `cutouts` mostly float32.
[Types and missing pixels](pixel-types.md) has the details.

A cube works in the same way, with a number more for each axis:
`read((3, 10, 20), (1, 200, 300))` is a part of plane 3. `cutouts` returns all planes,
as [n, planes, height, width].

## The header

`image.hdu` is the number of the HDU, for all other functions of torchfits.
`image.header` is the header as text, from which `WCS` of `astropy.wcs` knows where on
the sky a pixel is. For a compressed image, it is the header that the image had before.

```python
header = torchfits.read_header(path, image.hdu)
print(header["OBJECT"])
```

```text
field 0
```

## Close it

An open image keeps its file open, and a part of it in memory. `with`, as above, closes
it at the end of the block. In a notebook, `image.close()` does the same, and so does
Python when nobody uses `image` any more.

## Where to go next

| You want to | Read |
|---|---|
| cut out the objects of a catalog, and write the results | [From a catalog to cutouts](catalog-cutouts.md) |
| train a network with PyTorch or JAX, or work with NumPy alone | [Training on cutouts](training-on-cutouts.md) |
| know which type the numbers have, and what NaN means | [Types and missing pixels](pixel-types.md) |
| read from a network or a slow disk, or keep an index | [Slow storage, and an index](slow-storage.md) |
| understand an error, or a result that surprises you | [When something goes wrong](image-errors.md) |
| look up a function or an argument | [Images](api-images.md) |

## Programs to copy

Each of them works at once, on files that it makes itself, and with yours as arguments.
Its first lines say how.

- [`look_at_a_file.py`](published-examples/open_images/look_at_a_file.py) shows the
  HDUs, the header, the shape and the type, and reads a part.
- [`cutouts_for_a_catalog.py`](published-examples/open_images/cutouts_for_a_catalog.py)
  goes from positions on the sky to a file with all cutouts and their rows of the
  catalog, or to the list that the next one reads.
- [`train.py`](published-examples/open_images/train.py) trains a small network with
  PyTorch, with several workers.
- [`whole_image.py`](published-examples/open_images/whole_image.py) runs a network over
  a whole image, and writes an image and a table for DS9 and TOPCAT.
- [`jax_cutouts.py`](published-examples/open_images/jax_cutouts.py) measures how bright
  stars are in a compiled function of JAX, with 64 bits.
- [`numpy_only.py`](published-examples/open_images/numpy_only.py) adds up the cutouts of
  thousands of objects.
- [`many_cutouts_from_slow_storage.py`](published-examples/open_images/many_cutouts_from_slow_storage.py)
  makes an index, keeps it, and shows what it saves.
- [`made_up_sky.py`](published-examples/open_images/made_up_sky.py) makes the images for
  all of them.
