# The cell index, and its file, version 2

A tile that is compressed with RICE_1 can only be decoded from its start, unless the state of the decoder is known at
some place inside it. The cell index holds such states, so that a cutout decodes little more than its own pixels.

**It fills itself.** `torchfits.open_image(path)` reads the header and the table, and decodes nothing. The first request
that touches a tile decodes it from its start to the last pixel that is wanted, as any other reader has to do. The
second one decodes it to its end and notes its states, and all later ones use them. `image.build_index()` does this for
all tiles at once.

**Long tiles** do not wait for a second request. Some surveys, such as ZTF, compress a whole image as one tile. When a
tile has a million pixels or more, and somebody wants more than its first half, `tiles/src/scan.rs` finds all of its
states first. It starts decoders at many places of the stream. After some blocks, each of them meets the true ones by
chance, and stays with them. One walk from the start of the tile then puts their states together, and takes over nothing
that it has not reached itself. That takes less than half as long as to decode the tile from its start, and several
threads can share the work, as they share the tile afterwards.

**It can be saved.** `image.save_index(path)` completes the index and writes it to a file. With
`torchfits.open_image(..., index=path)`, a request reads the states of the tiles that it touches, and no tile is ever
decoded as a whole.

The file gets its name once it is complete, so any number of processes can save the same index. It may replace another
index, and no other file: `save_index("image.fits")` is an error, and the image stays as it is.

## What it holds

Every tile is cut into cells of `cell_px` pixels, and its last cell can be shorter. The index has one state for the
start of each cell and one more for the end of the tile, so cell `i` lies between states `i` and `i + 1`. A tile of `p`
pixels has `ceil(p / cell_px) + 1` states. A tile that is not compressed with RICE_1 has none, for example one that
holds floats because CFITSIO could not turn them into integers.

A state is the `bl_state` of [`tiles/include/kernels.h`](../tiles/include/kernels.h): `bit` counts the bits of the tile
before this place, and `last` is the pixel before it. The first state of a tile lies behind the raw pixel with which
every tile starts. That pixel is also its `last`, because the first block begins with a difference of 0.

## The bytes

The file has a head of 64 bytes, a directory with 8 bytes for every tile, and then the states of all tiles without gaps.
Tiles are numbered from 0 in the order of the table. Numbers of fixed width are little-endian and unsigned.

| Offset | Type | Content of the head |
| --- | --- | --- |
| 0 | 8 bytes | `BLCELLS` and the version, a byte with the value 2 |
| 8 | uint64 | the size of the FITS file |
| 16 | uint64 | the first byte of the HDU's header in the FITS file |
| 24 | uint64 | the first byte after the rows of its table |
| 32 | uint64 | the checksum of the bytes between these two, started with 0 |
| 40 | uint64 | the number of the HDU, counted from 0 |
| 48 | uint64 | `cell_px`, a multiple of the block size and at most 2^20. When it is 0, the file ends after the head |
| 56 | uint64 | the checksum of the 56 bytes before, started with 0 |

| Offset | Type | Entry of tile `t` in the directory |
| --- | --- | --- |
| 64 + 8 t | uint32 | where its states end, counted in bytes from the end of the directory. They start where those of tile `t - 1` end |
| 68 + 8 t | uint32 | the low 32 bits of the checksum of its packed states, started with `t` |

**States.** Those of a tile are packed on their own, as a list of numbers with a sign: first `last` of the first state,
whose `bit` is always `8 * BYTEPIX`. Then every cell has two numbers for the state at its end:

1. Its length in bits, minus the length of the cell before it. For the first cell, that length counts as 0.
2. `last`, minus the `last` of the state before.

Both are taken modulo 2^32, as signed 32-bit integers `d`. Each becomes `(d << 1) ^ (d >> 31)`, which keeps small
numbers of either sign small. The result takes one byte for every seven bits, the lowest first, and the highest bit of a
byte says that more follow. For example, take a tile with `BYTEPIX = 4` that starts with the pixel 5 and has two cells.
The first one ends at bit 100 with the pixel 7, and the second one at bit 166 with the pixel 6. So the states are (32,
5), (100, 7) and (166, 6), the numbers are 5, 68, 2, -2, -1, and the bytes are `0A 88 01 04 03 01`.

**Checksum.** It has a start value of 64 bits and takes bytes in groups of 32. The last group is filled up with zeros.
All numbers have 64 bits, and `*` drops what does not fit:

```
step(h, word) = rotate_left((h ^ word) * 0x9E3779B97F4A7C15, 32)

lanes[0..4] = start, start, start, start
for each group, for i in 0..4:   lanes[i] = step(lanes[i], little-endian word i of the group)
h = the number of bytes, without the zeros that were filled in
for i in 0..4:                   h = step(h, lanes[i])
```

`tests/native/test_core.py` has a reader in Python that was written from this page.

## What a reader checks

When it opens the file, it refuses it if

- the version or the checksum of the head is wrong,
- the size of the FITS file, or the checksum of header and table, is not that of the image,
- `cell_px` is not a multiple of the block size, or larger than 2^20.

When a request touches a tile for the first time, it is an error if

- the checksum of the tile is wrong, which also notices entries that were exchanged,
- a `bit` does not grow, or lies behind the end of the tile, or a `last` does not fit into `BYTEPIX` bytes,
- the states end too early or too late.

This error concerns only the requests that touch the tile. The checksum of header and table does not cover the
compressed pixels, because opening an image should not have to read them. When they are damaged later, a cell hardly
ever ends in the state that the index gives, and reading it is an error. In a test with 36,000 single flipped bits in
four survey images, 10 went unnoticed that changed something, 2 to 5 pixels each. Others changed nothing, because they
hit the raw pixel at the start of a tile, which the index has as well, or the unused bits at the end.

**The checksums find accidents, not attacks.** An index that was forged on purpose can make an image show wrong pixels,
although it can never make the reader leave the file. Take an index only from someone whose images you would trust.

## Size

Cells have 64 pixels, unless the caller of `open` chooses `cell_px`. A state then takes 2.1 to 3.1 bytes on four survey
images, because a cell is about as long as the one before it. In images that compress very well, such as masks, that can
be too much. So `save_index` doubles the size of the cells until the file has at most a tenth of the bytes of the image.
When that never happens, or when no tile is compressed with RICE_1, it writes only the head, which still says where the
image is.

In memory a state takes 8 bytes. For images of more than 400 million pixels, the automatic choice starts with larger
cells, so that all states together stay below 48 MB.

## What it costs

**Reads in a row.** On shared storage each one is a round trip, and most of the time goes there. So a request reads all
its ranges at once, and what will be needed next comes along:

| | `open` | one cutout | 64 in a call |
| --- | --- | --- | --- |
| with a saved index | 2 | 1 | 1 |
| without one | 1 or 2, and 1 for every HDU before the image | 1 | 1 |

With an index, the first read takes the whole index, up to 4 MB, and the start of the image. On a disk it takes only the
directory, and a tile that is touched for the first time needs one more read for its states. When a file turns out to be
slower than `open` found it, the request plans again, which costs one more read for each of the two files. This was
counted with reads that wait for 30 ms, and `tests/native/test_core.py` counts it too.

**Times.** `lab/benchmarks/times.py` made these tables, on an Intel Xeon with AVX-512, with one thread and cutouts of 64
x 64 pixels at random places. They are medians. In the first table, the second number is for files that the page cache
had to drop before, on a local disk.

| One cutout from a file that is not open, ms | Pan-STARRS | MegaCam | Legacy Survey | DES | ZTF |
| --- | --- | --- | --- | --- | --- |
| with a saved index | 0.13 / 0.9 | 0.10 / 0.4 | 0.07 / 0.35 | 0.24 / 1.3 | 0.67 / 1.2 |
| without one | 0.20 / 0.9 | 0.12 / 0.8 | 0.09 / 0.29 | 0.32 / 1.1 | 7.9 / 11 |
| torchfits 1.4.1 | 1.9 / 2.4 | 0.80 / 1.4 | 0.22 / 0.57 | 2.9 / 3.5 | 71 / 76 |
| fitsio 1.4.2 | 16 / 16 | 25 / 29 | 3.9 / 4.3 | 13 / 14 | 177 / 181 |

| With a saved index, µs | Pan-STARRS | MegaCam | Legacy Survey | DES | ZTF |
| --- | --- | --- | --- | --- | --- |
| `open` | 42 | 38 | 24 | 76 | 18 |
| the first cutout | 86 | 55 | 36 | 121 | 607 |
| one after many, when much of the image is unpacked | 7.8 | 8.0 | 7.7 | 18 | 6.8 |
| one of 2,000 in a call after that | 2.8 | 2.4 | 2.1 | 9.6 | 1.3 |
| one after many, torchfits | 1,724 | 519 | 97 | 2,794 | 2,647 |
| one after many, fitsio | 6,139 | 1,967 | 401 | 10,700 | 2,656 |

The image of ZTF is a single tile of 9.5 million pixels. The first cutout has to check and unpack all of its states, and
other readers have to decode all of its pixels.
