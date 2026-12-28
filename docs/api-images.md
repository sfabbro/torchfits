# Images

Everything about [open images](open-images.md): `torchfits.open_image()`, what it
returns, and the functions of `torchfits.image` that go with it, with all of their
arguments. `help(torchfits.open_image)` says the same in Python.
[`image.writer()`](api-core-io.md#imagewriter), which writes an image piece by piece, is
on the page [Core I/O](api-core-io.md).

<!-- scripts/make_images_reference.py makes this page from the docstrings. -->

## `torchfits.open_image()`

```python
def open_image(
    path: str | os.PathLike[str] | IO[bytes] | Any,
    hdu: SupportsIndex | str | tuple[str, SupportsIndex] | None = None,
    index: str | bytes | os.PathLike[str] | None = None,
    cell_px: SupportsIndex | None = None,
    keep: bool = True,
    readers: SupportsIndex | None = None,
    gap: SupportsIndex | None = None,
    header: SupportsIndex | None = None,
    framework: ModuleType | str | None = "torch",
) -> Image: ...
```

Open an image with any number of axes.

This reads its header and its table, and the rest when it is first needed.

Other programs may write to the file meanwhile. Each request gives one version of it as
a whole, and later ones give the new version, or an error if its shape, type or tiles
are others. If another file gets the name of this one, the image stays with the old
file. docs/image-errors.md names two ways of writing that nobody can see.

- **`path`**: the name of a FITS file, a file that is open for reading in binary mode,
  or the bytes of a file. Nobody should change the bytes as long as the image exists.
  The name can end with an HDU as in "image.fits[SCI,2]" in place of `hdu`. If gzip or
  bzip2 has packed the whole file, all of it is unpacked into memory at once, and again
  in each process that opens it.
- **`hdu`**: the number of the HDU, counted from 0, or its name, which is EXTNAME or
  HDUNAME in letters of any size, or its name and its EXTVER as in ("SCI", 2), where 0
  stands for any version. The first image that fits counts. None takes the one that the
  index is about, or the first HDU that holds pixels of an image. `torchfits.image.info`
  lists them.
- **`index`**: a file that `Image.save_index` wrote. Without it, a tile is decoded from
  its start when it is needed, as any other reader does all the time. The second time
  puts it into the index, and later ones are fast.
- **`cell_px`**: pixels per cell when there is no saved index. None takes 64, or more
  for very large images.
- **`keep`**: whether the image may stay in memory. It is read as a whole when the
  cutouts so far have cost about as much, so one cutout costs one cutout, and many cost
  less than twice as much as reading it at once. A file in the page cache is mapped
  instead. Pixels of compressed images that were wanted often stay unpacked, 256 MB of
  them for all images together, unless `torchfits.image.keep_unpacked` has set another
  limit.
- **`readers`**: how many reads there are at the same time. None lets the last reads
  decide: one for every thread when the page cache has the file, up to 8 on a disk, and
  64 on shared storage.
- **`gap`**: ranges of the file that are closer than this many bytes are read as one.
  None takes 2 KB, or 256 KB from shared storage.
- **`header`**: the first byte of the header of this HDU, if that is known. Then no
  other header is read.
- **`framework`**: whose tensors the pixels become: "torch", "jax", "numpy", or any
  other module that has `from_dlpack`, or its name. None returns
  `torchfits.image.Numbers`, for which this function of any library makes a tensor.

## `Image`

An image. Any number of threads can use it at the same time.

Its files stay open as long as it exists, or until `close`, or to the end of a `with`
block. `numpy.asarray(image)` reads all of it, whatever its framework is, and so does
all else that makes arrays of NumPy, such as Matplotlib.

- **`hdu`**: the number of its HDU, counted from 0
- **`shape`**, **`tile`**: the sides of the image and of its tiles, the fastest axis
  last
- **`dtype`**: the type that can hold all values, as the framework calls it. `read`
  returns it
- **`stored`**: the type of the numbers in the file, before BSCALE and BZERO are applied
- **`is_compressed`**: whether the pixels are in tiles
- **`compression`**: the codec of its tiles, as ZCMPTYPE calls it, such as "RICE_1", or
  None
- **`bytepix`**, **`block`**: with RICE_1, the bytes of a number before it was packed,
  and how many numbers make a block
- **`cell_px`**: with RICE_1, the pixels between two places in a tile where the index
  lets a decoder begin
- **`header`**: the header as text, for `astropy.io.fits.Header.fromstring` and
  `astropy.wcs.WCS`. For a compressed image, it is the one that the image had before, as
  `astropy.io.fits.getheader` returns it

### `Image.close()`

```python
def close() -> None: ...
```

Close the files and give back the memory, as soon as no other thread is in a call.

Closing it twice is no error. Using it afterwards is one, except for `shape` and what
else describes the image.

### `Image.read()`

```python
def read(
    start: Any = None,
    shape: Sequence[SupportsIndex] | None = None,
    dtype: Any = None,
    raw: bool = False,
    out: Any = None,
    threads: SupportsIndex | None = None,
    fill: float | None = None,
) -> Any: ...
```

Read the image or a part of it.

- **`start`**: the lowest pixel, with a number for every axis, counted from 0. None
  takes the first one. A list or tensor [n, axes] stands for n boxes of the same shape,
  and then the result is [n, *shape].
- **`shape`**: the sides of the box. None takes everything from `start` on.
- **`dtype`**: float32, float64, or the type of this image, which None takes. Missing
  pixels are NaN.
- **`raw`**: read the stored numbers instead, without BSCALE and BZERO.
- **`out`**: a tensor of any library for the result, in the memory of the CPU, for
  example in pinned memory. After an error, it can hold anything.
- **`threads`**: how many may work on it, but never more than there are cores. None
  takes one.
- **`fill`**: a number for all pixels that the image does not have. Without it, a box
  has to lie inside the image.

### `Image.cutouts()`

```python
def cutouts(
    corners: Any,
    height: SupportsIndex,
    width: SupportsIndex,
    out: Any = None,
    threads: SupportsIndex | None = None,
    dtype: Any = None,
    fill: float | None = None,
) -> Any: ...
```

Read cutouts of height x width pixels as [n, height, width].

Missing pixels are NaN.

An image with more axes gives all of its planes, as [n, ..., height, width].

- **`corners`**: integers [n, 2], the lowest pixel (y, x) of each cutout, counted from
  0, in a list or in a tensor of any library.
- **`out`**: a tensor of any library for the result, in the memory of the CPU, for
  example in pinned memory. After an error, it can hold anything.
- **`threads`**: how many may work on it, but never more than there are cores. None
  takes one.
- **`dtype`**: float32, float64, or the type of this image. None takes float32, which
  holds whole numbers of 24 bits. So it takes the type of the image if that has whole
  numbers of 32 or 64 bits, as many masks have.
- **`fill`**: a number for all pixels that the image does not have, such as `math.nan`.
  With it, a cutout may reach over the edges, or lie beside the image. Without it, that
  is an error.

### `Image.explain()`

```python
def explain(
    corners: Any,
    height: SupportsIndex,
    width: SupportsIndex,
) -> dict[str, int | float]: ...
```

What `cutouts` with these arguments takes when the index is complete and the image is
not in memory.

To find out, tiles that the index does not know yet are added to it.

- **`bytes`**, **`requests`**: compressed bytes, and the number of ranges in which they
  are read
- **`cells`**: how many cells are decoded
- **`decoded_per_wanted`**: the pixels in these cells, divided by the pixels of the
  cutouts

### `Image.build_index()`

```python
def build_index(threads: SupportsIndex | None = None) -> None: ...
```

Complete the index at once, instead of tile by tile when they are needed.

None takes one thread.

### `Image.save_index()`

```python
def save_index(path: str | bytes | os.PathLike[str]) -> None: ...
```

Complete the index and write it to a file.

With `torchfits.open_image(..., index=path)`, no tile is ever decoded as a whole.

Unless the image was opened with a `cell_px`, the file has larger cells where that is
needed to keep it below a tenth of the image. It may replace another index, but no other
file.

### `Image.use()`

```python
def use(operation: str, path: str | os.PathLike[str], symbol: str) -> None: ...
```

Take a function of another shared library to decode or to convert pixels, for whoever
works on a faster one.

- **`operation`**: "rice_cells", "to_float32" or "hcompress_boxes".
  rust/tiles/include/kernels.h says what each of them does
- **`path`**: the shared library
- **`symbol`**: the name of the function in it

## `torchfits.image.cutouts()`

```python
def cutouts(
    images: Sequence[Image],
    which: Any,
    corners: Any,
    height: SupportsIndex,
    width: SupportsIndex,
    out: Any = None,
    threads: SupportsIndex | None = None,
    dtype: Any = None,
    fill: float | None = None,
) -> Any: ...
```

Read cutouts from many images as [n, height, width], in the order of `corners`.

Missing pixels are NaN.

The cutouts of an image are read together, in whatever order they are, and `threads`
share the images. All other arguments are those of `Image.cutouts`.

- **`images`**: open images of any height and width. If they have more axes, those are
  the same for all.
- **`which`**: integers [n], the number of the image in this list for each cutout,
  counted from 0, in a list or in a tensor of any library.
- **`out`**: a tensor for the result. None makes one of the framework of the first
  image.
- **`dtype`**: None takes the type that `Image.cutouts` has for these images. If it is
  not the same for all, say which.

## `torchfits.image.info()`

```python
def info(path: str | os.PathLike[str] | IO[bytes] | Any) -> list[Hdu]: ...
```

All HDUs of a file.

This reads their headers, and the tables of compressed images.

If one of them is damaged, nobody knows what follows, and the `OSError` says what is
wrong and lists those before it.

- **`path`**: the name of a FITS file, a file that is open for reading in binary mode,
  or the bytes of a file, as in `torchfits.open_image`. If gzip or bzip2 has packed the
  whole file, all of it is unpacked once.

## `Hdu`

One HDU of a file.

- **`number`**: counted from 0, as `torchfits.open_image` wants it
- **`name`**: EXTNAME, or HDUNAME if there is only that, or None
- **`version`**: EXTVER, which is 1 in a header without it
- **`kind`**: "image", "table", "ascii table", or "random groups"
- **`shape`**: the sides of an image, the fastest axis last, and nothing for one without
  pixels. The rows and columns of a table
- **`type`**: the type that can hold all values of an image, as in `Image.dtype`. None
  for other HDUs, and for an image that `torchfits.open_image` cannot read
- **`compression`**: the codec of a compressed image, such as "RICE_1", or those of the
  columns of a compressed table, such as "GZIP_2, RICE_1". None without compression

## `torchfits.image.keep_unpacked()`

```python
def keep_unpacked(bytes: SupportsIndex) -> None: ...
```

Let all images of this process together keep no more than this many bytes of unpacked
pixels.

Pixels that were wanted often stay unpacked, so that the next cutouts from the same
place need no decoding. What was not used for the longest time goes first, and what is
there above the new limit goes now. Before anyone calls this, the limit is 256 MB. More
of it helps if the places that are read again and again have more pixels than that, for
example in an epoch of a training, and 0 keeps none. Each worker of a DataLoader is a
process of its own.

## `Numbers`

```python
def Numbers(dtype: str, shape: tuple[int, ...]) -> Numbers: ...
```

Memory for numbers in C order.

`from_dlpack` of any library makes a tensor of it, once, and without a copy.

- **`dtype`**, **`shape`**: the type, by the name that PyTorch and NumPy have for it,
  and the sides
- **`address`**, **`size`**: where the numbers are in memory, and how many bytes they
  take
