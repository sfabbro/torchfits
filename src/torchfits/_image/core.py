"""Open an image, read it or cutouts of it, explain a request.

A thin layer over rust/tiles/include/torchfits.h.

It needs nothing but Python, and the library whose tensors it should return.
"""

from __future__ import annotations

import array
import ctypes as C
import functools
import importlib
import io
import math
import os
import reprlib
import sys
import warnings

from .._errors import (
    FileChangedError,
    FITSFileNotFoundError,
    FITSFormatError,
    FITSPermissionError,
    TruncatedFITSError,
    _ImageNotFoundError,
)
from .._io_engine.paths import at_home, coerce_fits_path
from .._io_engine.which_hdu import is_auto, which_hdu
from . import tensors
from .tensors import (
    CODES,
    TYPES,
    View,
    integers,
    packed,
    should_have_numbers,
    type_name,
    view_of,
    whole,
)

TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType, TracebackType
    from typing import IO, Any, SupportsIndex

CLOSED = "the image is closed"
NEEDED = "path should be the name of a file, a file that is open, or the bytes of one"
MOST = (1 << 31) - 1  # the largest number that fits into an int32_t
VERSION_0 = -1 << 63  # BL_VERSION_0: EXTVER = 0, where 0 itself is any version


def open(
    path: str | os.PathLike[str] | IO[bytes] | Any,
    hdu: SupportsIndex | str | tuple[str, SupportsIndex] | None = None,
    index: str | bytes | os.PathLike[str] | None = None,
    cell_px: SupportsIndex | None = None,
    keep: bool = True,
    readers: SupportsIndex | None = None,
    gap: SupportsIndex | None = None,
    header: SupportsIndex | None = None,
    framework: ModuleType | str | None = "torch",
) -> Image:
    """Open an image with any number of axes.

    This reads its header and its table, and the rest when it is first needed.

    Other programs may write to the file meanwhile. Each request gives one version of it
    as a whole, and later ones give the new version, or an error if its shape, type or
    tiles are others. If another file gets the name of this one, the image stays with
    the old file. docs/image-errors.md names two ways of writing that nobody can see.

    path: the name of a FITS file, a file that is open for reading in binary mode, or
        the bytes of a file. Nobody should change the bytes as long as the image exists.
        The name can end with an HDU as in "image.fits[SCI,2]" in place of `hdu`. If gzip
        or bzip2 has packed the whole file, all of it is unpacked into memory at once,
        and again in each process that opens it.
    hdu: the number of the HDU, counted from 0, or its name, which is EXTNAME or HDUNAME
        in letters of any size, or its name and its EXTVER as in ("SCI", 2). The first
        image that fits counts. None or "auto" takes the one that the index is about, or
        the first HDU that holds pixels of an image.
        `torchfits.image.info` lists them.
    index: a file that `Image.save_index` wrote. Without it, a tile is decoded from its
        start when it is needed, as any other reader does all the time. The second time
        puts it into the index, and later ones are fast.
    cell_px: pixels per cell when there is no saved index. None takes 64, or more for
        very large images.
    keep: whether the image may stay in memory. It is read as a whole when the cutouts
        so far have cost about as much, so one cutout costs one cutout, and many cost
        less than twice as much as reading it at once. A file in the page cache is
        mapped instead. Pixels of compressed images that were wanted often stay
        unpacked, 256 MB of them for all images together, unless
        `torchfits.image.keep_unpacked` has set another limit.
    readers: how many reads there are at the same time. None lets the last reads decide:
        one for every thread when the page cache has the file, up to 8 on a disk, and 64
        on shared storage.
    gap: ranges of the file that are closer than this many bytes are read as one. None
        takes 2 KB, or 256 KB from shared storage.
    header: the first byte of the header of this HDU, if that is known. Then no other
        header is read.
    framework: whose tensors the pixels become: "torch", "jax", "numpy", or any other
        module that has `from_dlpack`, or its name. None returns
        `torchfits.image.Numbers`, for which this function of any library makes a
        tensor.
    """
    if isinstance(path, (str, os.PathLike)):
        path = coerce_fits_path(path)
    path, hdu = which_hdu(path, hdu)
    if is_auto(hdu):
        hdu = None
    return Image(path, hdu, index, cell_px, keep, readers, gap, header, framework)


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
) -> Any:
    """Read cutouts from many images as [n, height, width], in the order of `corners`.

    Missing pixels are NaN.

    The cutouts of an image are read together, in whatever order they are, and `threads`
    share the images. All other arguments are those of `Image.cutouts`.

    images: open images of any height and width. If they have more axes, those are the
        same for all.
    which: integers [n], the number of the image in this list for each cutout, counted
        from 0, in a list or in a tensor of any library.
    out: a tensor for the result. None makes one of the framework of the first image.
    dtype: None takes the type that `Image.cutouts` has for these images. If it is not
        the same for all, say which.
    """
    first = opened(images, 0)
    box, (where, n, _owner) = first._box(height, width), first._corners(corners)
    numbers = one_for_each(n, which)
    handles, handles_in_use = (C.c_void_p * len(images))(), []
    for number in set(numbers):
        if not 0 <= number < len(images):
            continue  # The core has an error for it.
        image = opened(images, number)
        if image.shape[:-2] != first.shape[:-2]:
            text = f"image {number} has the shape {image.shape}, and image 0 has {first.shape}"
            raise ValueError(f"{text}. Only the last two sides may differ")
        if (handle := image._handle) is None:
            raise ValueError(f"image {number} is closed")
        handles[number] = handle
        handles_in_use.append(handle)  # so that nobody closes it now
    if dtype is None:
        # Those of all images, so that the type does not depend on which of them these
        # cutouts need.
        dtypes = sorted(
            {opened(images, number)._of_cutouts for number in range(len(images))}
        )
        if len(dtypes) > 1:
            raise ValueError(
                f"some of these images have cutouts of {' and some of '.join(dtypes)}, so choose a dtype"
            )
        dtype = dtypes[0]
    dtype = type_name(dtype)
    made, to, _view, missing = first._room(dtype, (n, *box), out, fill)
    listed = handles, len(images), numbers.buffer_info()[0]
    boxes = where, n, (C.c_int64 * len(box))(*box)
    threads = 0 if threads is None else number_of(threads)
    first._lib.bl_read_many(*listed, CODES[dtype], False, *boxes, threads, missing, to)
    return first._finished(made, out)


def keep_unpacked(bytes: SupportsIndex) -> None:
    """Let all images of this process together keep no more than this many bytes of
    unpacked pixels.

    Pixels that were wanted often stay unpacked, so that the next cutouts from the same
    place need no decoding. What was not used for the longest time goes first, and what
    is there above the new limit goes now. Before anyone calls this, the limit is 256
    MB. More of it helps if the places that are read again and again have more pixels
    than that, for example in an epoch of a training, and 0 keeps none. Each worker of a
    DataLoader is a process of its own.
    """
    library().bl_keep_unpacked(whole(bytes, "bytes"))


def built_in_kernels() -> str:
    """What the kernels that `open` uses on this processor are made for: "avx512",
    "avx2", "neon" or "scalar".
    """
    name: bytes = library().bl_built_in_kernels()
    return name.decode()


class Image:
    """An image. Any number of threads can use it at the same time.

    Its files stay open as long as it exists, or until `close`, or to the end of a
    `with` block. `numpy.asarray(image)` reads all of it, whatever its framework is, and
    so does all else that makes arrays of NumPy, such as Matplotlib.

    hdu: the number of its HDU, counted from 0
    shape, tile: the sides of the image and of its tiles, the fastest axis last
    dtype: the type that can hold all values, as the framework calls it. `read` returns
        it
    stored: the type of the numbers in the file, before BSCALE and BZERO are applied
    is_compressed: whether the pixels are in tiles
    compression: the codec of its tiles, as ZCMPTYPE calls it, such as "RICE_1", or None
    bytepix, block: with RICE_1, the bytes of a number before it was packed, and how
        many numbers make a block
    cell_px: with RICE_1, the pixels between two places in a tile where the index lets a
        decoder begin
    header: the header as text, for `astropy.io.fits.Header.fromstring` and
        `astropy.wcs.WCS`. For a compressed image, it is the one that the image had
        before, as `astropy.io.fits.getheader` returns it
    """

    hdu: int
    shape: tuple[int, ...]
    tile: tuple[int, ...]
    compression: str | None
    is_compressed: bool
    bytepix: int
    block: int
    cell_px: int

    def __init__(
        self,
        path: Any,
        hdu: Any,
        index: Any,
        cell_px: Any,
        keep: Any,
        readers: Any,
        gap: Any,
        header: Any = None,
        framework: Any = "torch",
    ) -> None:
        self._handle, self._lib, about = None, library(), About()
        number, name, version = (-1, None, 0) if hdu is None else which(hdu)
        index = None if index is None else file_name(index, "index")
        if keep not in (False, True, 2):
            raise ValueError(
                f"keep should be True or False, and not {reprlib.repr(keep)}"
            )
        if framework is not None and not isinstance(framework, str):
            framework = name_of_module(framework)
        options = Options(
            number,
            -1 if header is None else whole(header, "header"),
            None if index is None else os.fsencode(index),
            0 if cell_px is None else whole(cell_px, "cell_px"),
            int(keep),
            0 if readers is None else min(whole(readers, "readers"), MOST),
            -1 if gap is None else whole(gap, "gap"),
            name,
            version,
        )
        handle = Handle()
        where = C.byref(options), C.byref(handle)
        path = path.getvalue() if isinstance(path, io.BytesIO) else path
        source = source_of(path)
        if isinstance(source, str):
            path = source
            self._lib.bl_open(os.fsencode(path), *where)
        elif isinstance(source, int):
            self._lib.bl_open_file(source, *where)
        else:
            handle.bytes = source
            self._lib.bl_open_memory(source.address, source.size, *where)
        self._opened = path, hdu, index, cell_px, keep, readers, gap, header, framework
        self._handle = handle
        self._lib.bl_describe(handle, C.byref(about))
        self.hdu, self.is_compressed = about.hdu, bool(about.is_compressed)
        self.compression = about.compression.decode() if self.is_compressed else None
        self.shape, self.tile = (
            tuple(about.shape[: about.axes]),
            tuple(about.tile[: about.axes]),
        )
        self._values, self._stored = TYPES[about.values], TYPES[about.stored]
        # float32 has 24 bits for whole numbers, and a mask often uses all of its 32.
        self._of_cutouts = (
            self._values
            if about.is_whole and self._stored[-2:] in ("32", "64")
            else "float32"
        )
        self.bytepix, self.block, self.cell_px = (
            about.bytepix,
            about.block,
            about.cell_px,
        )
        if warning := self._lib.bl_warning(handle):
            warnings.warn(f"{self}: {warning.decode()}", stacklevel=3)

    def close(self) -> None:
        """Close the files and give back the memory, as soon as no other thread is in a
        call.

        Closing it twice is no error. Using it afterwards is one, except for `shape` and
        what else describes the image.
        """
        self._handle = None

    def __enter__(self) -> Image:
        self._should_be_open()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()

    def _should_be_open(self) -> None:
        if self._handle is None:
            raise ValueError(CLOSED)

    def __reduce__(self) -> tuple[type[Image], tuple[Any, ...]]:
        """Another process, such as a worker of a DataLoader, opens the files again,
        with the built-in kernels.
        """
        self._should_be_open()
        return Image, self._opened

    def __repr__(self) -> str:
        path = self._opened[0]
        name = getattr(path, "name", path)  # of a file that was open
        name = repr(name) if isinstance(name, str) else reprlib.repr(name)
        sides = " x ".join(map(str, self.shape))
        state = "" if self._handle else ", closed"
        return f"<torchfits.image.Image {name}, HDU {self.hdu}: {sides} {self._values}, {self.compression or 'plain'}{state}>"

    @functools.cached_property
    def _framework(self) -> ModuleType | None:
        """The module that makes tensors. Nothing imports it before the first one."""
        name = self._opened[-1]
        if name is None:
            return None
        others = '`open` also takes framework="torch", "jax", "numpy" or None'
        try:
            module = importlib.import_module("jax.numpy" if name == "jax" else name)
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError(
                f"{name} is not here to make tensors of the pixels. {others}"
            ) from error
        if not hasattr(module, "from_dlpack"):
            raise ValueError(
                f"the module {name} has no from_dlpack to make tensors of the pixels. {others}"
            )
        return module

    @property
    def dtype(self) -> Any:
        return (
            getattr(self._framework, self._values) if self._framework else self._values
        )

    @property
    def stored(self) -> Any:
        return (
            getattr(self._framework, self._stored) if self._framework else self._stored
        )

    @property
    def header(self) -> str:
        text = C.c_char_p()
        self._lib.bl_header(self._handle, C.byref(text))
        return (text.value or b"").decode()

    def read(
        self,
        start: Any = None,
        shape: Sequence[SupportsIndex] | None = None,
        dtype: Any = None,
        raw: bool = False,
        out: Any = None,
        threads: SupportsIndex | None = None,
        fill: float | None = None,
    ) -> Any:
        """Read the image or a part of it.

        start: the lowest pixel, with a number for every axis, counted from 0. None
            takes the first one. A list or tensor [n, axes] stands for n boxes of the
            same shape, and then the result is [n, *shape].
        shape: the sides of the box. None takes everything from `start` on.
        dtype: float32, float64, or the type of this image, which None takes. Missing
            pixels are NaN.
        raw: read the stored numbers instead, without BSCALE and BZERO.
        out: a tensor of any library for the result, in the memory of the CPU, for
            example in pinned memory. After an error, it can hold anything.
        threads: how many may work on it, but never more than there are cores. None
            takes one.
        fill: a number for all pixels that the image does not have. Without it, a box
            has to lie inside the image.
        """
        start = [0] * len(self.shape) if start is None else start
        where, n, owner = integers(start, len(self.shape), "start", one=True)
        if shape is None:
            if n is not None:
                raise ValueError("boxes with many starts need a shape")
            first = (*(C.c_int64 * len(self.shape)).from_address(where or 0),)
            # With `fill`, the box can begin in front of the image, but it needs an end.
            if any(
                at > max(side - 1, 0) or at < 0 and fill is None
                for at, side in zip(first, self.shape)
            ):
                raise ValueError(
                    f"without a shape, start should be a pixel of {self}, and not {first}"
                )
            shape = [side - at for side, at in zip(self.shape, first)]
        shape = sides_of(shape, len(self.shape))
        dtype = (
            type_name(dtype)
            if dtype is not None
            else self._stored
            if raw
            else self._values
        )
        return self._read(
            (where, n, owner), shape, dtype, bool(raw), out, threads, fill
        )

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> Any:
        """The whole image for `numpy.asarray`, whatever its framework is.

        Each call reads it again.
        """
        if copy is False:
            raise ValueError(
                "an array of these pixels is always a new one, so copy should not be False"
            )
        numpy = importlib.import_module("numpy")
        pixels = self.read(out=numpy.empty(self.shape, self._values))
        return pixels if dtype is None else pixels.astype(dtype, copy=False)

    def cutouts(
        self,
        corners: Any,
        height: SupportsIndex,
        width: SupportsIndex,
        out: Any = None,
        threads: SupportsIndex | None = None,
        dtype: Any = None,
        fill: float | None = None,
    ) -> Any:
        """Read cutouts of height x width pixels as [n, height, width].

        Missing pixels are NaN.

        An image with more axes gives all of its planes, as [n, ..., height, width].

        corners: integers [n, 2], the lowest pixel (y, x) of each cutout, counted from
            0, in a list or in a tensor of any library.
        out: a tensor of any library for the result, in the memory of the CPU, for
            example in pinned memory. After an error, it can hold anything.
        threads: how many may work on it, but never more than there are cores. None
            takes one.
        dtype: float32, float64, or the type of this image. None takes float32, which
            holds whole numbers of 24 bits. So it takes the type of the image if that
            has whole numbers of 32 or 64 bits, as many masks have.
        fill: a number for all pixels that the image does not have, such as `math.nan`.
            With it, a cutout may reach over the edges, or lie beside the image. Without
            it, that is an error.
        """
        dtype = self._of_cutouts if dtype is None else type_name(dtype)
        box = self._box(height, width)
        return self._read(self._corners(corners), box, dtype, False, out, threads, fill)

    def _box(self, height: Any, width: Any) -> tuple[int, ...]:
        """The shape of a cutout on all axes."""
        if len(self.shape) < 2:
            raise ValueError(
                f"cutouts need an image with two axes or more, and not one of shape {self.shape}"
            )
        return *self.shape[:-2], whole(height, "height"), whole(width, "width")

    def _corners(self, corners: Any) -> tuple[Any, Any, Any]:
        """The start of each cutout on all axes."""
        return integers(corners, 2, "corners", zeros=max(len(self.shape) - 2, 0))

    def _room(
        self, dtype: str, shape: tuple[int, ...], out: Any, fill: Any
    ) -> tuple[Any, Any, View | None, bytes | None]:
        """Where pixels go, and what those outside get: a tensor, its address, what
        holds its memory, and the bytes of `fill`.
        """
        if dtype not in CODES:
            raise ValueError(
                f"dtype should be one of {', '.join(CODES)}, and not {dtype}"
            )
        if fill is not None:
            fill = packed(fill, dtype, "fill")
        if out is None:
            made, to = tensors.new(self._framework, dtype, shape)
            return made, to, None, fill
        view = tensors.output(out, dtype, shape)
        return out, view.address, view, fill

    def _finished(self, made: Any, out: Any) -> Any:
        """The result, once the pixels are there.

        It is `out` if the caller has given one.
        """
        return out if out is not None else tensors.finished(self._framework, made)

    def _read(
        self,
        starts: tuple[Any, Any, Any],
        box: tuple[int, ...],
        dtype: str,
        raw: bool,
        out: Any,
        threads: Any,
        fill: Any,
    ) -> Any:
        where, n, _ = starts
        sides = (C.c_int64 * len(box))(*box)
        try:
            made, to, _view, fill = self._room(
                dtype, box if n is None else (n, *box), out, fill
            )
        except (MemoryError, RuntimeError, ValueError):
            if fill is None:
                # No memory has room for a side that somebody got wrong, and the core
                # says so if the image has none.
                self._lib.bl_read(
                    self._handle, CODES["float32"], False, None, 0, sides, 0, None
                )
            raise
        n = 1 if n is None else n
        threads = 0 if threads is None else number_of(threads)
        if fill is None:
            self._lib.bl_read(
                self._handle, CODES[dtype], raw, where, n, sides, threads, to
            )
        else:
            self._lib.bl_read_filled(
                self._handle, CODES[dtype], raw, where, n, sides, threads, fill, to
            )
        return self._finished(made, out)

    def explain(
        self, corners: Any, height: SupportsIndex, width: SupportsIndex
    ) -> dict[str, int | float]:
        """What `cutouts` with these arguments takes when the index is complete and the
        image is not in memory.

        To find out, tiles that the index does not know yet are added to it.

        bytes, requests: compressed bytes, and the number of ranges in which they are
            read
        cells: how many cells are decoded
        decoded_per_wanted: the pixels in these cells, divided by the pixels of the
            cutouts
        """
        box, (where, n, _owner), cost = (
            self._box(height, width),
            self._corners(corners),
            Cost(),
        )
        self._lib.bl_explain(
            self._handle, where, n, (C.c_int64 * len(box))(*box), C.byref(cost)
        )
        wanted = max(n * math.prod(box), 1)
        return {
            "bytes": cost.bytes,
            "requests": cost.requests,
            "cells": cost.cells,
            "decoded_per_wanted": cost.pixels / wanted,
        }

    def build_index(self, threads: SupportsIndex | None = None) -> None:
        """Complete the index at once, instead of tile by tile when they are needed.

        None takes one thread.
        """
        self._lib.bl_build_index(
            self._handle, 0 if threads is None else number_of(threads)
        )

    def save_index(self, path: str | bytes | os.PathLike[str]) -> None:
        """Complete the index and write it to a file.

        With `torchfits.open_image(..., index=path)`, no tile is ever decoded as a
        whole.

        Unless the image was opened with a `cell_px`, the file has larger cells where
        that is needed to keep it below a tenth of the image. It may replace another
        index, but no other file.
        """
        self._lib.bl_save_index(self._handle, os.fsencode(file_name(path, "path")))

    def use(self, operation: str, path: str | os.PathLike[str], symbol: str) -> None:
        """Take a function of another shared library to decode or to convert pixels, for
        whoever works on a faster one.

        operation: "rice_cells", "to_float32" or "hcompress_boxes".
            rust/tiles/include/kernels.h says what each of them does
        path: the shared library
        symbol: the name of the function in it
        """
        if operation not in KERNELS:
            raise ValueError(
                f"operation should be one of {', '.join(KERNELS)}, not {operation!r}"
            )
        kernel = C.CDLL(os.path.abspath(path))[symbol]
        self._lib[f"bl_use_{operation}"](self._handle, C.cast(kernel, C.c_void_p))


def which(hdu: Any) -> tuple[int, bytes | None, int]:
    """An HDU as the core wants it: its number, its name and its EXTVER, or -1, None and
    0 where it is not given.
    """
    name, version = getattr(hdu, "name_and_version", hdu), 0
    if isinstance(name, (tuple, list)) and len(name) == 2:
        name, version = name
        version = whole(version, "the version of an HDU") or VERSION_0
    if (
        isinstance(name, str) and "\0" not in name
    ):  # which ends a text in C, and is in no header
        return -1, name.encode(), version
    try:
        return whole(hdu, "hdu"), None, 0
    except ValueError:
        needed = 'hdu should be a number counted from 0, a name, or a name and a version as in ("SCI", 2)'
        raise ValueError(f"{needed}, and not {reprlib.repr(hdu)}") from None


def opened(images: Any, number: int) -> Image:
    """One of many images."""
    try:
        image = images[number]
    except (TypeError, KeyError, IndexError):
        raise ValueError(
            f"images should be a list of open images, and not {reprlib.repr(images)}"
        ) from None
    if not isinstance(image, Image):
        raise TypeError(
            f"images should be a list of open images, but images[{number}] is {reprlib.repr(image)}"
        )
    return image


def one_for_each(n: int | None, which: Any) -> array.array[int]:
    """The number of the image of each cutout, as int64."""
    try:
        numbers = array.array(
            "q", which.tolist() if hasattr(which, "tolist") else list(which)
        )
    except (TypeError, OverflowError) as error:
        should_have_numbers(error, "which")
        numbers = None
    if numbers is None or type_name(getattr(which, "dtype", "")) == "bool":
        raise ValueError(
            f"which should be integers, one for each cutout, and not {reprlib.repr(which)}"
        )
    if len(numbers) != n:
        raise ValueError(f"which has {len(numbers)} numbers for {n} corners")
    return numbers


def name_of_module(framework: Any) -> str:
    try:
        return str(framework.__name__)
    except AttributeError:
        raise TypeError(
            f"framework should be a module or its name, and not {reprlib.repr(framework)}"
        ) from None


def source_of(path: Any) -> str | int | View:
    """What a file is read from: its name from the root, the descriptor of one that is
    open, or the `View` of its bytes.
    """
    if isinstance(path, (str, os.PathLike)):
        return file_name(path, "path")
    if hasattr(path, "fileno"):
        try:
            return int(path.fileno())
        except (
            io.UnsupportedOperation,
            AttributeError,
        ):  # the second one is from a member of a tar file
            why = "which has no descriptor. Its `read()` gives the bytes"
            raise TypeError(f"{NEEDED}, and not {reprlib.repr(path)}, {why}") from None
    view = view_of(path)
    if view is None:
        raise TypeError(f"{NEEDED}, and not {reprlib.repr(path)}")
    return view


def file_name(path: Any, name: str) -> str:
    """The name of a file from the root, which stays right when the process moves. As in
    all functions of torchfits, `~` is the home folder."""
    if not isinstance(path, str):
        try:
            path = os.fsdecode(path)
        except TypeError:
            raise TypeError(
                f"{name} should be the name of a file, and not {reprlib.repr(path)}"
            ) from None
    if not path:
        raise ValueError(f"{name} should be the name of a file, and it is empty")
    path = at_home(path)
    if "\0" in path:  # In C, it would be the name of another file.
        raise ValueError(
            f"{name} should be the name of a file without null characters, and not {reprlib.repr(path)}"
        )
    text: str = path
    return text if text.startswith("/") else os.path.abspath(text)


def sides_of(shape: Any, axes: int) -> tuple[int, ...]:
    """The shape of a box in an image with so many axes."""
    try:
        sides = tuple(shape)
    except TypeError:
        sides = ()
    if len(sides) != axes:
        needed = (
            f"shape should have {axes} whole numbers, one for each axis of the image"
        )
        raise ValueError(f"{needed}, and not {reprlib.repr(shape)}")
    return tuple(whole(side, f"shape[{axis}]") for axis, side in enumerate(sides))


def number_of(threads: Any) -> int:
    """As the core wants it. It never starts more of them than there are cores."""
    return min(whole(threads, "threads", least=1), MOST)


class Handle(C.c_void_p):
    """An open image of the core.

    It is closed when nobody has it any more, and so never in the middle of a call.
    """

    # The memory of the file, which has to be there until then.
    bytes: View | None = None

    def __del__(self, is_finalizing: Any = sys.is_finalizing) -> None:
        # When the interpreter ends, the image stays open, because other threads can
        # still be reading.
        if self and not is_finalizing():
            library().bl_close(self)


# The structs of torchfits.h, and bl_cell of kernels.h.
class Options(C.Structure):
    _fields_ = [
        ("hdu", C.c_int64),
        ("header", C.c_int64),
        ("index", C.c_char_p),
        ("cell_px", C.c_int64),
        ("keep", C.c_int32),
        ("readers", C.c_int32),
        ("gap", C.c_int64),
        ("name", C.c_char_p),
        ("version", C.c_int64),
    ]


class About(C.Structure):
    _fields_ = [
        ("hdu", C.c_int64),
        *(
            (name, C.c_int32)
            for name in (
                "bitpix",
                "stored",
                "values",
                "is_compressed",
                "bytepix",
                "block",
            )
        ),
        *((name, C.c_int64) for name in ("cell_px", "tiles", "axes")),
        ("shape", C.c_int64 * 9),
        ("tile", C.c_int64 * 9),
        ("is_whole", C.c_int32),
        ("unread", C.c_int32),
        ("compression", C.c_char_p),
    ]


class Cost(C.Structure):
    _fields_ = [(name, C.c_int64) for name in ("bytes", "requests", "cells", "pixels")]


class Tile(C.Structure):
    names = "pixels", "bytes", "cells"
    _fields_ = [
        *((name, C.c_int64) for name in names),
        ("states", C.POINTER(C.c_uint32)),
    ]


# The operations whose kernel can be replaced.
KERNELS = "rice_cells", "to_float32", "hcompress_boxes"


def about_file(text: str) -> OSError:
    """The exception for something wrong with a file, which is that of all functions."""
    for part, kind in (
        ("(os error 2)", FITSFileNotFoundError),
        ("(os error 13)", FITSPermissionError),
        ("(os error", OSError),
        ("another program has written to the file", FileChangedError),
        ("the file ends at byte", TruncatedFITSError),
        ("there is no memory", OSError),
        (": there is no image ", _ImageNotFoundError),
        (", without HDU ", _ImageNotFoundError),
    ):
        if part in text:
            return kind(text)
    return FITSFormatError(text)


@functools.cache
def library() -> Any:
    """The functions of torchfits.h, which the compiled module of torchfits has for C as
    well.
    """
    from torchfits import _native

    lib: Any = C.CDLL(_native.__file__)
    image, array, long, int_ = C.c_void_p, C.c_void_p, C.c_int64, C.c_int32

    def check(code: int, function: Any, arguments: Any) -> None:
        if code != 0:
            text = lib.bl_error().decode(errors="replace")
            if code == 1:  # BL_ARGUMENT
                raise ValueError(CLOSED if text == "the image is NULL" else text)
            raise about_file(text) if code == 2 else RuntimeError(text)  # BL_FILE

    function: Any
    for function, *arguments in (
        (lib.bl_open, C.c_char_p, C.POINTER(Options), C.POINTER(image)),
        (lib.bl_open_file, int_, C.POINTER(Options), C.POINTER(image)),
        (lib.bl_open_memory, array, long, C.POINTER(Options), C.POINTER(image)),
        (lib.bl_build_index, image, int_),
        (lib.bl_save_index, image, C.c_char_p),
        (lib.bl_read, image, int_, int_, array, long, C.POINTER(long), int_, array),
        (
            lib.bl_read_filled,
            image,
            int_,
            int_,
            array,
            long,
            C.POINTER(long),
            int_,
            C.c_char_p,
            array,
        ),
        (
            lib.bl_read_many,
            array,
            long,
            array,
            int_,
            int_,
            array,
            long,
            C.POINTER(long),
            int_,
            C.c_char_p,
            array,
        ),
        (lib.bl_header, image, C.POINTER(C.c_char_p)),
        (lib.bl_explain, image, array, long, C.POINTER(long), C.POINTER(Cost)),
        *(
            (getattr(lib, f"bl_use_{operation}"), image, C.c_void_p)
            for operation in KERNELS
        ),
        (lib.bl_describe_tile, image, long, C.POINTER(Tile)),
        (lib.bl_read_tile, image, long, array),
        (lib.bl_rice_cells_scalar, array, long, int_, int_, int_, array, array),
    ):
        function.argtypes, function.errcheck = arguments, check
    lib.bl_describe.argtypes = [
        image,
        C.POINTER(About),
    ]  # it cannot fail for an image that is open
    for text in lib.bl_error, lib.bl_built_in_kernels:
        text.argtypes, text.restype = [], C.c_char_p
    lib.bl_warning.argtypes, lib.bl_warning.restype = [image], C.c_char_p
    lib.bl_close.argtypes, lib.bl_close.restype = [image], None
    lib.bl_keep_unpacked.argtypes, lib.bl_keep_unpacked.restype = [long], None
    return lib
