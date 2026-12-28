# Types and Missing Pixels

This page says which type of numbers you get from [an open image](open-images.md), what
becomes of pixels that nobody has measured, and when a number loses digits on the way.

```python
import torch

import torchfits

path = "made-up-sky/field-0.fits"
image, mask = (torchfits.open_image(path, hdu=name) for name in ("SCI", "MASK"))
for one in image, mask:
    print(one.stored, one.read().dtype, one.cutouts([(0, 0)], 64, 64).dtype)

is_good = (mask.read() == 0) & ~torch.isnan(image.read())
print(f"{is_good.float().mean():.1%} of all pixels are good")
```

```text
torch.float32 torch.float32 torch.float32
torch.int32 torch.int32 torch.int32
98.5% of all pixels are good
```

## Which type

`image.stored` is the type of the numbers in the file. The header can turn them into
others: the value of a pixel is `stored * BSCALE + BZERO`, and an integer that equals
`BLANK` stands for a missing pixel. `image.dtype` is the type for these values, and
`read()` returns it. `cutouts()` returns float32, except for whole numbers that may be
too large for it.

| BITPIX | The header has | `image.stored` | `read()` | `cutouts()` |
| --- | --- | --- | --- | --- |
| 8 | nothing else | uint8 | uint8 | float32 |
| 8 | BZERO = -128 | uint8 | int8 | float32 |
| 8 | another BSCALE or BZERO, or BLANK | uint8 | float32 | float32 |
| 16 | nothing else | int16 | int16 | float32 |
| 16 | BZERO = 32768 | int16 | uint16 | float32 |
| 16 | another BSCALE or BZERO, or BLANK | int16 | float32 | float32 |
| 32 | nothing else | int32 | int32 | int32 |
| 32 | BZERO = 2147483648 | int32 | uint32 | uint32 |
| 32 | BLANK, or BSCALE and BZERO that are whole numbers | int32 | float64 | float64 |
| 32 | BSCALE or BZERO with a fraction | int32 | float64 | float32 |
| 64 | nothing else | int64 | int64 | int64 |
| 64 | BZERO = 9223372036854775808 | int64 | uint64 | uint64 |
| 64 | BLANK, or BSCALE and BZERO that are whole numbers | int64 | float64 | float64 |
| 64 | BSCALE or BZERO with a fraction | int64 | float64 | float32 |
| -32 | anything | float32 | float32 | float32 |
| -64 | anything | float64 | float64 | float32 |

A compressed image is the same as one that is not, with ZBITPIX in the place of BITPIX,
and ZBLANK in that of BLANK.

Both functions take a `dtype`: float32, float64, or the type that `read()` has. It can
be a name such as `"float64"`, or the type itself, such as `torch.float64`. All other
types are an error, because they could not hold all pixels.

## Missing pixels

**They are NaN**, in float32 as well as in float64. This holds for integers that equal
BLANK, for pixels that are NaN in the file, and for those that a compressed image marks
as missing. If the header has a BLANK, `read()` returns floats, also if no pixel is
missing. An image that `read()` returns as integers has no missing pixels.

**Pixels outside of the image** are not missing in this sense. They get the number that
you pass as `fill`, and it has to fit into the type. So `fill=math.nan` is an error for
a mask of int32. A flag of the mask that means "no data" is better there anyway.

**A mask in another HDU** is an image of its own. torchfits does not know that it
belongs to the pixels. Read both with the same corners.

## When digits get lost

- **float32 holds whole numbers up to 16,777,216**, and about seven digits of all
  others. This matters for masks that use more than 24 bits, for numbers of objects in a
  segmentation map, and for counts on a high background. Images with integers of 32 and
  64 bits keep their type for this reason.
- **An image of float64** loses digits in `cutouts()`. Ask for `dtype="float64"` if they
  matter.
- **A sum of many float32** loses digits as well, wherever they come from. Add them up
  in float64.
- **float64 holds whole numbers up to 9,007,199,254,740,992**. Larger ones in an image
  of int64 with a BLANK are only exact with `raw`.
- **Compressed images of floats** mostly have rounded pixels. That happened when the
  file was made, and every reader gets the same ones.

The last digit can also differ from that of astropy, which scales integers of 16 bits in
float32. torchfits and CFITSIO compute in float64 and round once.

## The numbers as they are stored

`image.read(raw=True)` returns the numbers in the file, before BSCALE, BZERO and BLANK,
in the type `image.stored`. Use it

- to keep int16 in memory, which takes half the room of float32. Multiply later, with
  BSCALE and BZERO from the header
- to compare files, or to see which pixels are BLANK
- for whole numbers of 64 bits with a BLANK.
