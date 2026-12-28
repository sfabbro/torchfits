# Cutouts from HCOMPRESS_1 tiles

Many masks and exposure maps are stored with the codec HCOMPRESS_1, those of the Legacy Surveys among them. CFITSIO
decodes whole tiles, also when a cutout needs only a corner. The operation `hcompress_boxes` gives the pixels of any
rectangle of a tile. Its rules are in [contract.md](contract.md), its types in [kernels.h](../tiles/include/kernels.h).

Two engines in [`tiles/engines/hcompress_boxes`](../tiles/engines/hcompress_boxes) do it. `reference` follows CFITSIO
step by step and is written to be read. `planes` is the fast one, and the core contains it. Its sources give three
versions: for AVX-512, for AVX2, and a portable one, which the core uses on 64-bit ARM. On other processors, and for
tiles that are larger than the contract allows, the core uses [`tiles/src/hcompress.rs`](../tiles/src/hcompress.rs).

## The codec

An image becomes a pyramid. Each block of 2 x 2 pixels is replaced by its sum and three differences: between its rows,
between its columns, and across its diagonals. The sums are an image of half the size, which goes through the same step,
until one sum is left. In a smooth image nearly all differences are zero or small. With a `SCALE` above 1 they are also
divided by it and rounded.

The numbers fill four quarters: the coarser levels with the sum of all pixels, and the three kinds of differences of the
finest level. Each quarter is stored as bit planes, the highest one first. A plane is a tree, in which every node says
which of its four children hold a one, or a plain bitmap where that is shorter. The code of a node has 3 to 6 bits. At
the end comes a sign for each number that is not zero.

A pixel depends on the sums above it and the differences beside them. So a box needs only a few blocks of every level.
With smoothing, a block also looks at its eight neighbours, and the box needs one block more on each side of a level.

## How the fast decoder works

It keeps the numbers as bit planes for as long as it can, because one word then holds a bit of 64 numbers.

1. **Read the codes.** The codes of a plane go to one string per level of the tree. Only this step goes code after code.
   A table takes 12 bits at a time, which are up to four codes.
2. **Place the ones.** The strings of many planes become words of ones together, level by level. The steps of one plane
   wait for each other, and those of different planes do not. A bitmap has no codes, and becomes words at once.
3. **Read the signs**, up to 64 of them at once.
4. **Compute the pixels, only where the box is.** Planes become numbers by turning matrices of bits around, and numbers
   become pixels for up to 64 blocks at a time. A tile without any difference has one value, which fills the box.

CFITSIO computes with 64 bits unless `ZBITPIX` is 8 or 16. The sum of all pixels and the number of bit planes often show
that 32 bits are enough, and then the decoder uses 32. The AVX-512 code that turns numbers into pixels is for the usual
tiles, with 32 bits, a small `SCALE` and no smoothing. All others take a general path, which the compiler turns into
vectors.

## What limits it

**The codes have to be read one after the other**, because the end of a code is only known when it is read. No box can
avoid this, however small, because a stream does not say where anything starts. So the time for a box of one pixel is
nearly all spent in the first three steps. Microseconds per tile of 100 x 100 pixels, for the tiles that hold more than
one value:

| image | bytes per tile | AVX-512, one pixel | whole tile | AVX2, one pixel | whole tile |
|---|---:|---:|---:|---:|---:|
| `maskbits` HDU 1 | 382 | 3.3 | 6.2 | 3.7 | 9.8 |
| `maskbits` HDU 2 | 301 | 2.9 | 5.5 | 3.2 | 9.3 |
| `nexp-r` | 235 | 2.1 | 4.6 | 2.3 | 7.8 |

With AVX-512, about half the time of a whole tile goes into the first three steps, and a small box saves the rest. Two
thirds of the tiles of the first mask and four fifths of the second hold only one value, and take 0.4 microseconds each.

An index that says where the codes are does not help here. A prototype made cutouts of 64 x 64 pixels from tiles of 256
x 256 pixels 1.3 to 1.4 times as fast, and those from the masks slower. Its numbers are in commit 402ab9b of this page.

## The times

The gate gave each version 1,500 problems with CFITSIO's answers and 1,000 damaged ones, and accepted all of them. Then
each raced against the best one before it, on new tiles made from real images, in cutouts of 48 to 96 pixels on each
side. Nanoseconds per pixel, with those of the other one in the same race in parentheses:

| version | `maskbits` HDU 1 | `maskbits` HDU 2 | `nexp-r` | times as fast (95% range) |
|---|---:|---:|---:|---|
| `reference` | 80.9 | 33.4 | 107.8 |  |
| portable | 3.4 (66.7) | 1.3 (24.5) | 4.1 (44.2) | 15.15 (12.96 to 18.20) of `reference` |
| AVX2 | 1.9 (3.0) | 1.2 (1.7) | 3.2 (5.5) | 1.58 (1.41 to 1.60) of portable |
| AVX-512 | 1.7 (1.9) | 1.3 (1.4) | 2.4 (2.9) | 1.15 (1.12 to 1.31) of AVX2 |

The machine has 4 CPUs of an Intel Xeon and was busy with other work, so compare times within a race only. AVX-512 gains
little over AVX2 for such boxes, because both need nearly the same time for the first three steps. It was 1.08 to 1.15
times as fast in four races, and only the last one, which is in the table, was clear enough for the gate.

Whole cutouts with `image.cutouts`, in microseconds, from a file in the page cache, on one core. CFITSIO 4.6 was called
through fitsio, one cutout at a time, and both took turns. In the last column, 500 cutouts came with one call.

| image | cutout | CFITSIO | torchfits | torchfits, many in a call |
|---|---|---:|---:|---:|
| `maskbits` HDU 1 | 64 x 64 | 555 | 19 | 5.9 |
| | 160 x 160 | 1289 | 41 | 30 |
| `maskbits` HDU 2 | 64 x 64 | 398 | 15 | 4.3 |
| | 160 x 160 | 992 | 32 | 23 |
| `nexp-r` | 64 x 64 | 517 | 24 | 9.0 |
| | 160 x 160 | 1268 | 58 | 34 |

All these images have tiles of 100 x 100 pixels, no `SCALE` and no smoothing. The gate checks other tiles, `SCALE` and
smoothing too, but does not time them.
