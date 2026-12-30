"""Out-of-core image writes: ``torchfits.image.writer()``.

An image too large for memory (a mosaic, a cube) is written section by
section into one image HDU of a new file. The file is built under a temp name
next to the target and published only when the writer closes cleanly; an
exception, :meth:`ImageWriter.abort` or a failed :meth:`ImageWriter.write`
leaves an existing destination byte-identical and no partial file behind.

Uncompressed images are written as a primary HDU: the header is laid down by
the same native writer ``torchfits.write`` uses (so cards, unsigned/int8
``BZERO`` conventions and checksum placeholders are identical), the data unit
is pre-sized as a sparse file, and each section's big-endian bytes go to their
place with ``pwrite`` -- in any order, any box. Pixels never written hold the
stored value 0: zero in signed-integer and float images, the storage offset
(-128, 2**15, 2**31, 2**63) in int8 / unsigned ones.

Tile-compressed images (``compress=``) are written as an empty primary plus
one compressed image extension, exactly as ``write(compress=...)`` lays them
out. Sections must be bands of whole tile rows along the first (slowest) axis,
written in order; each band is encoded on several threads like a
whole-image write, so memory stays at one band of tiles.
"""

from __future__ import annotations

import itertools
import math
import os
import threading
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Optional

from torchfits import _posix
from torchfits._int_codes import OFFSET_CONVENTION
from .._numpy import array_memory, array_tensor, np, tensor_array

__all__ = ["ImageWriter", "box_runs", "writer"]

_BLOCK = 2880


class _Abandoned(Exception):
    """Internal: the stream was abandoned, so the temp file is discarded."""


# torch dtype name -> (numpy dtype, stored big-endian dtype, sign-flip mask).
# The flip turns unsigned values into the signed storage FITS defines with
# BZERO = 2**(bits-1) (FITS 4.0 §5.3), and int8 into the unsigned byte that
# CFITSIO's BZERO = -128 convention stores; it is value XOR the sign bit.
_STORAGE: dict[str, tuple[str, str, Optional[int]]] = {
    "uint8": ("u1", "u1", None),
    "int8": ("i1", "u1", abs(OFFSET_CONVENTION["int8"][1])),
    "int16": ("i2", ">i2", None),
    "uint16": ("u2", ">i2", OFFSET_CONVENTION["uint16"][1]),
    "int32": ("i4", ">i4", None),
    "uint32": ("u4", ">i4", OFFSET_CONVENTION["uint32"][1]),
    "int64": ("i8", ">i8", None),
    "uint64": ("u8", ">i8", OFFSET_CONVENTION["uint64"][1]),
    "float32": ("f4", ">f4", None),
    "float64": ("f8", ">f8", None),
}


def _torch_dtype(dtype: Any) -> Any:
    """``dtype`` (torch dtype, numpy dtype or name) as a torch dtype."""
    import torch

    if isinstance(dtype, torch.dtype):
        out = dtype
    else:
        try:
            np_dtype = np.dtype(dtype)
        except TypeError:
            raise TypeError(
                f"dtype must be a torch or numpy dtype (or its name), got {dtype!r}"
            ) from None
        try:
            out = array_tensor(np.empty(0, dtype=np_dtype)).dtype
        except TypeError:
            out = None
    name = str(out).removeprefix("torch.") if out is not None else str(dtype)
    if name not in _STORAGE:
        raise TypeError(
            f"image dtype {name} is not supported; use one of {sorted(_STORAGE)}"
        )
    return out


def _normalize_shape(shape: Any) -> tuple[int, ...]:
    import operator

    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        raise TypeError("shape must be a sequence of positive ints")
    dims = []
    for n in shape:
        if isinstance(n, bool):
            raise TypeError("shape must be a sequence of positive ints")
        try:
            n = operator.index(n)
        except TypeError:
            raise TypeError("shape must be a sequence of positive ints") from None
        if n < 1:
            raise ValueError(f"every image axis must be >= 1, got shape {tuple(shape)}")
        dims.append(int(n))
    if not dims:
        raise ValueError("an image needs at least one axis")
    if len(dims) > 999:
        raise ValueError("FITS images have at most 999 axes")
    return tuple(dims)


def _patch_naxis(path: str, shape: tuple[int, ...]) -> int:
    """Give the header of ``path`` (written for a zero-size image of this
    rank) the real ``NAXISn`` values; returns the header's length in bytes.

    The cards are fixed-format integers (FITS 4.0 §4.2.3), right-justified in
    columns 11-30, so the header keeps its length and every other byte.
    """
    ndim = len(shape)
    with open(path, "r+b") as fh:
        head = bytearray()
        while True:
            block = fh.read(_BLOCK)
            if len(block) != _BLOCK:
                raise RuntimeError(f"incomplete FITS header in {path!r}")
            head += block
            if any(block[i : i + 8] == b"END     " for i in range(0, _BLOCK, 80)):
                break
        seen = set()
        for i in range(0, len(head), 80):
            key = head[i : i + 8].decode("ascii").rstrip()
            if key == "END":
                break
            if not (key.startswith("NAXIS") and key[5:].isdigit()):
                continue
            axis = int(key[5:])
            if not 1 <= axis <= ndim or head[i + 8 : i + 10] != b"= ":
                continue
            value = f"{shape[ndim - axis]:>20d}".encode("ascii")
            head[i + 10 : i + 30] = value
            seen.add(axis)
        if seen != set(range(1, ndim + 1)):
            raise RuntimeError(f"NAXISn cards missing from the header of {path!r}")
        fh.seek(0)
        fh.write(head)
    return len(head)


def _block_array(block: Any, np_dtype: Any) -> Any:
    """``block`` as a numpy array of the image dtype.

    Safe casts (``int16`` into an ``int32`` image, ``bool`` into any integer)
    and float narrowing (``float64`` into a ``float32`` image) are applied;
    anything that could wrap or truncate (``float`` into an integer image,
    ``int64`` into ``int16``) raises ``TypeError``.
    """
    import torch

    if isinstance(block, torch.Tensor):
        block = block.detach()
        if block.device.type != "cpu":
            block = block.cpu()
        arr = tensor_array(block)
    else:
        arr = np.asarray(block)
    if arr.dtype == np_dtype:
        return arr
    if np.can_cast(arr.dtype, np_dtype, "safe") or (
        arr.dtype.kind == "f" and np_dtype.kind == "f"
    ):
        return arr.astype(np_dtype)
    raise TypeError(
        f"block dtype {arr.dtype} cannot be stored in this {np_dtype} image without "
        "loss; convert it first"
    )


def _stored_be(arr: Any, stored: str, flip: Optional[int]) -> Any:
    """C-contiguous big-endian FITS storage values of ``arr``."""
    if flip is not None:
        size = arr.dtype.itemsize
        if size == 1:
            # int8 -> unsigned byte + 128 (BZERO = -128).
            return np.ascontiguousarray(arr.view(np.uint8) ^ np.uint8(flip))
        signed = np.dtype(f"i{size}")
        mask = np.array(flip, dtype=np.dtype(f"u{size}")).view(signed)
        arr = arr.view(signed) ^ mask
    return np.ascontiguousarray(arr, dtype=np.dtype(stored))


def box_runs(
    full: Sequence[int], shape: Sequence[int], start: Sequence[int]
) -> Iterator[tuple[tuple[int, ...], int]]:
    """``(index, element offset)`` of the contiguous runs of a box.

    A box of ``shape`` at ``start`` in a C-ordered array of shape ``full``:
    axes ``k..`` of the box are contiguous in the array when every axis after
    ``k`` spans it, so the box is one run per index of the axes before ``k``
    (``block[index]`` is the run, of ``prod(shape[k:])`` elements).
    """
    ndim = len(full)
    k = ndim - 1
    while k > 0 and shape[k] == full[k]:
        k -= 1
    strides = [1] * ndim
    for axis in range(ndim - 2, -1, -1):
        strides[axis] = strides[axis + 1] * full[axis + 1]
    base = sum(start[a] * strides[a] for a in range(ndim))
    for index in itertools.product(*map(range, shape[:k])):
        yield index, base + sum(i * st for i, st in zip(index, strides))


class ImageWriter:
    """Incremental FITS image writer returned by :func:`torchfits.image.writer`.

    Call :meth:`write` once per section, then :meth:`close` (or use it as a
    context manager). Nothing appears at ``path`` until :meth:`close`
    succeeds; :meth:`abort`, an exception inside the ``with`` block, or a
    failed :meth:`write` discard the image and leave ``path`` untouched.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        shape: Sequence[int],
        dtype: Any,
        *,
        header: Optional[Mapping[str, Any]] = None,
        compress: bool | str = False,
        tile_shape: Optional[Sequence[int]] = None,
        quantize_level: Optional[float] = None,
        quantize_method: Optional[str] = None,
        dither_seed: Optional[int] = None,
        int_to_float: bool = False,
        checksum: bool = False,
        overwrite: bool = False,
    ) -> None:
        from ._file_ops import _resolve_compression_algorithm, atomic_write_target
        from ._tile_compression import canonical_algorithm, compression_options
        from .paths import guard_write_path

        self._closed = True  # until the temp target is set up
        self._process = os.getpid()
        self._new_locks()
        _posix.new_locks_in_child(self)
        self._fd: Optional[int] = None
        self._native: Any = None
        self._path = os.fspath(path)
        self._shape: tuple[int, ...] = ()
        self._dtype: Any = None
        self._algorithm: Optional[str] = None
        path = guard_write_path(path)
        if str(path).rstrip().lower().endswith(".bz2"):
            raise ValueError(
                "Writing bzip2-wrapped FITS files ('.bz2') is not supported; "
                "use compress='BZIP2_1' for tile compression inside the file."
            )
        shape = _normalize_shape(shape)
        torch_dtype = _torch_dtype(dtype)
        name = str(torch_dtype).removeprefix("torch.")
        np_code, stored, flip = _STORAGE[name]
        algorithm = _resolve_compression_algorithm(compress)
        if algorithm is not None and canonical_algorithm(algorithm) == "NONE":
            algorithm = None
        options = compression_options(
            compress if algorithm is not None else False,
            tile_shape=tile_shape,
            quantize_level=quantize_level,
            quantize_method=quantize_method,
            dither_seed=dither_seed,
            int_to_float=int_to_float,
        )
        if os.path.isdir(path):
            raise IsADirectoryError(path)
        if not overwrite and os.path.exists(path):
            raise FileExistsError(
                f"File '{path}' already exists. Use overwrite=True to overwrite."
            )
        self._path = path
        self._target_path = os.path.realpath(path)
        self._shape = shape
        self._dtype = torch_dtype
        self._np_dtype = np.dtype(np_code)
        self._stored = stored
        self._flip = flip
        self._checksum = bool(checksum)
        self._algorithm = None if algorithm is None else canonical_algorithm(algorithm)
        self._next_row = 0
        # The cards that only an image that is there can get.
        self._later: list[Any] = []
        self._plio_check = False
        # Rows of a compressed image that do not fill their tiles yet.
        self._held: Any = None
        # int_to_float on an integer image: each band is converted to float32
        # physical values (fpack -i2f), exactly as write(int_to_float=True).
        self._i2f_cards: Any = None
        self._int_to_float = bool(
            options is not None
            and options.int_to_float
            and not torch_dtype.is_floating_point
        )
        self._target = atomic_write_target(path, overwrite, target=self._target_path)
        self._temp = self._target.__enter__()
        self._closed = False
        try:
            if self._algorithm is None:
                self._begin_uncompressed(header)
            else:
                self._begin_compressed(header, options)
        except BaseException:
            self.abort()
            raise

    def _new_locks(self) -> None:
        self._lock = threading.Lock()

    # -- public API ----------------------------------------------------------

    @property
    def path(self) -> str:
        return self._path

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> Any:
        return self._dtype

    @property
    def compressed(self) -> bool:
        return self._algorithm is not None

    @property
    def rows_written(self) -> int:
        """Rows (along the first axis) written by sequential :meth:`write` calls."""
        return self._next_row

    @property
    def tile_rows(self) -> int:
        """Band granularity: a compressed band holds a multiple of this many rows
        (1 for uncompressed images)."""
        if self._native is not None:
            return int(self._native.tile_rows)
        return 1

    @property
    def closed(self) -> bool:
        return self._closed

    def write(self, block: Any, start: Optional[Sequence[int]] = None) -> None:
        """Write one section of the image.

        ``block`` is a tensor or array. With ``start=None`` it continues the image
        after the rows written so far: ``block`` holds whole rows along the
        first axis (``block.shape[1:] == shape[1:]``), or is one plane of a
        cube (``block.shape == shape[1:]``). ``start=(z, y, x)`` (tensor axis
        order, one start index per axis) places a box anywhere in an
        uncompressed image, in any order; a compressed image only takes the
        next band, so ``start`` must then be ``(rows_written, 0, ...)``.

        A block that cannot be written raises and abandons the whole image.
        """
        with self._lock:
            self._check_open()
            try:
                self._write(block, start)
            except BaseException:
                self._abort_locked()
                raise

    def close(self) -> None:
        """Finish the image (header cards, checksums) and publish it at ``path``."""
        from torchfits import _native

        from ._file_ops import _invalidate_written_target, only_in_process
        from .caches import invalidate_path_caches

        with self._lock:
            if self._closed:
                return
            only_in_process(self._process, "ImageWriter")
            try:
                if self._native is not None:
                    if self._next_row != self._shape[0]:
                        raise ValueError(
                            f"compressed image incomplete: {self._next_row} of "
                            f"{self._shape[0]} rows written; a tile-compressed "
                            "image must be written in full"
                        )
                    self._native.close()
                    self._native = None
                    if self._later:
                        _native.write_cards(self._temp, 1, self._later)
                else:
                    self._close_fd()
                if self._checksum:
                    from .write_api import _write_all_checksums

                    _write_all_checksums(self._temp)
                invalidate_path_caches(self._temp)
            except BaseException:
                self._abort_locked()
                raise
            self._closed = True
            self._target.__exit__(None, None, None)
        # After the rename, never before: see atomic_write_target.
        _invalidate_written_target(self._path, self._target_path)

    def abort(self) -> None:
        """Discard the image: nothing is published and ``path`` is untouched."""
        with self._lock:
            self._abort_locked()

    def __enter__(self) -> "ImageWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            self.abort()
        else:
            self.close()

    def __del__(self) -> None:
        try:
            self.abort()
        except Exception:
            pass  # finalizer: exceptions here are only printed as noise

    def __repr__(self) -> str:
        state = "closed" if self._closed else "open"
        codec = f", compress={self._algorithm!r}" if self._algorithm else ""
        return (
            f"ImageWriter({self._path!r}, shape={self._shape}, "
            f"dtype={self._dtype}{codec}, {state})"
        )

    # -- internals -------------------------------------------------------------

    def _check_open(self) -> None:
        from ._file_ops import only_in_process

        if self._closed:
            raise ValueError("ImageWriter is closed")
        only_in_process(self._process, "ImageWriter")

    def _abort_locked(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._native is not None:
                native, self._native = self._native, None
                try:
                    native.close()
                except Exception:
                    pass  # the file is discarded anyway
            if self._fd is not None:
                fd, self._fd = self._fd, None
                os.close(fd)
            from .caches import invalidate_path_caches

            invalidate_path_caches(self._temp)
        finally:
            self._target.__exit__(_Abandoned, _Abandoned(), None)

    def _close_fd(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            os.close(fd)

    def _begin_uncompressed(self, header: Any) -> None:
        import torch

        from torchfits import _native

        from ._write_coerce import image_hdu_dicts_for_write

        # The native image writer lays down exactly the header write() would
        # give this dtype -- for a zero-size image of this rank, so it writes
        # no pixels -- and the NAXISn cards are then set to the real sizes.
        proto = torch.empty((0,) * len(self._shape), dtype=self._dtype)
        hdus = image_hdu_dicts_for_write(proto, header, None)
        _native.write_file(self._temp, hdus, checksum=self._checksum)
        self._data_offset = _patch_naxis(self._temp, self._shape)
        nbytes = math.prod(self._shape) * self._np_dtype.itemsize
        padded = -(-nbytes // _BLOCK) * _BLOCK
        # A sparse data unit: unwritten pixels (and the block padding) read
        # as zero without being written.
        os.truncate(self._temp, self._data_offset + padded)
        self._fd = _posix.open(self._temp, os.O_RDWR)

    def _begin_compressed(self, header: Any, options: Any) -> None:
        import torch

        from torchfits import _native

        from ._hdu_rewrite import (
            _reject_64bit_integer_tile_compression,
            _reject_plio_float,
            _reject_small_default_hcompress_tile,
            cards_for_compressed_write,
        )
        from ..hdu import Header
        from ._tile_compression import integer_image_as_float, require_quantizable_image
        from ._write_helpers import _image_hdu_dict_for_fits_write

        if len(self._shape) > 3:
            raise ValueError(
                "tile-compressed streaming supports 1-3 dimensional images, "
                f"got shape {self._shape}"
            )
        algorithm = str(self._algorithm)
        # A zero-cost stand-in with the image's shape and dtype for the
        # write(compress=) validators and option resolution.
        proto = torch.empty((), dtype=self._dtype).expand(self._shape)
        _reject_64bit_integer_tile_compression(proto, algorithm, 1)
        if options is None or options.tile_shape is None:
            _reject_small_default_hcompress_tile(proto, algorithm, 1)
        require_quantizable_image(
            options, proto.is_floating_point() or self._int_to_float
        )
        if self._int_to_float:
            # fpack -i2f: a float32 stream; each band is converted on write.
            storage = "float32"
            self._stream_flip = None
        else:
            if algorithm == "PLIO_1" and proto.is_floating_point():
                _reject_plio_float(1)
            name = str(self._dtype).removeprefix("torch.")
            # Storage exactly as write(compress=) hands it over: unsigned
            # images as signed storage plus replayed BSCALE/BZERO, except
            # uint16 under PLIO (which cannot store the negative codes).
            storage = name
            if name in ("uint16", "uint32") and not (
                name == "uint16" and self._algorithm == "PLIO_1"
            ):
                storage = {"uint16": "int16", "uint32": "int32"}[name]
                self._stream_flip = _STORAGE[name][2]
            else:
                self._stream_flip = None
        self._stream_dtype = storage
        self._plio_check = self._algorithm == "PLIO_1" and storage in ("int16", "int32")
        hdu_dict = _image_hdu_dict_for_fits_write(
            torch.empty((0,) * len(self._shape), dtype=self._dtype), header
        )
        if self._int_to_float:
            # The storage cards each band converts with, then the float
            # image's header (without BSCALE/BZERO/BLANK).
            self._i2f_cards = hdu_dict.get("_replay") or Header()
            integer_image_as_float(hdu_dict)
            proto = torch.empty((), dtype=torch.float32).expand(self._shape)
        replay = hdu_dict.get("_replay")
        mapping, cards, later = cards_for_compressed_write(
            Header() if replay is None else replay
        )
        self._later = later
        compression = (
            options.image_options(proto, 1, converted=self._int_to_float)
            if options is not None
            else None
        )
        self._native = _native.ImageStream(
            self._temp,
            list(self._shape),
            storage,
            algorithm,
            compression,
            mapping,
            len(later) + 4,
            cards=cards,
        )
        # Some tiles of HCOMPRESS_1 are longer than asked, so that the last one is not too
        # short. Bands of the height that was asked for (16 rows by default) are taken, too.
        self._asked_rows = int(self._native.tile_rows)
        if algorithm == "HCOMPRESS_1":
            asked = (compression or {}).get("tile_dims")
            self._asked_rows = 16 if asked is None else int(asked[-1])

    def _band_as_float(self, arr: Any) -> Any:
        """One integer band as float32 physical values (``int_to_float``)."""

        from ._tile_compression import integer_values_as_float
        from ._write_helpers import _unsigned_image_storage_for_fits_write

        storage, _cards = _unsigned_image_storage_for_fits_write(array_tensor(arr))
        return tensor_array(integer_values_as_float(storage, self._i2f_cards))

    def _placement(
        self, shape: tuple[int, ...], at: Optional[Sequence[int]]
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """(block shape, start) of a section, both of the image's rank."""
        import operator

        ndim = len(self._shape)
        if at is None:
            if len(shape) == ndim - 1 and ndim > 1:
                shape = (1, *shape)
            if len(shape) != ndim or tuple(shape[1:]) != self._shape[1:]:
                raise ValueError(
                    f"a sequential block must hold whole rows of the image: shape "
                    f"(n, *{self._shape[1:]}) or {self._shape[1:]}, got {shape}"
                )
            start = (self._next_row,) + (0,) * (ndim - 1)
        else:
            if isinstance(at, (str, bytes)) or not isinstance(at, Sequence):
                raise TypeError("start must be a sequence of ints (one per image axis)")
            if any(isinstance(v, bool) for v in at):
                raise TypeError("start must hold ints, not bools (True means index 1)")
            try:
                start = tuple(operator.index(v) for v in at)
            except TypeError:
                raise TypeError(
                    "start must be a sequence of ints (one per image axis)"
                ) from None
            if len(start) != ndim:
                raise ValueError(
                    f"start has {len(start)} entries but the image has {ndim} axes"
                )
            if len(shape) > ndim:
                raise ValueError(
                    f"block has {len(shape)} axes but the image has {ndim}"
                )
            shape = (1,) * (ndim - len(shape)) + tuple(shape)
        for axis, (s0, n, size) in enumerate(zip(start, shape, self._shape)):
            if s0 < 0 or s0 + n > size:
                raise ValueError(
                    f"block of shape {shape} at {start} does not fit the image "
                    f"{self._shape} (axis {axis})"
                )
        return tuple(shape), start

    def _write(self, block: Any, at: Optional[Sequence[int]]) -> None:
        arr = _block_array(block, self._np_dtype)
        shape, start = self._placement(tuple(arr.shape), at)
        arr = arr.reshape(shape)
        if 0 in shape:
            return
        if self._native is not None:
            self._write_band(arr, start)
            self._next_row += shape[0]
        else:
            self._write_box(arr, start)
            if at is None:
                self._next_row += shape[0]

    def _write_box(self, arr: Any, start: tuple[int, ...]) -> None:
        data = _stored_be(arr, self._stored, self._flip)
        assert self._fd is not None
        for index, offset in box_runs(self._shape, data.shape, start):
            _posix.pwrite_all(
                self._fd,
                array_memory(data[index]),
                self._data_offset + offset * data.itemsize,
            )

    def _write_band(self, arr: Any, start: tuple[int, ...]) -> None:
        first = start[0]
        if any(start[1:]) or tuple(arr.shape[1:]) != self._shape[1:]:
            raise ValueError(
                "a tile-compressed image is written in bands of whole rows: "
                f"block must have shape (n, *{self._shape[1:]}) at "
                f"({self._next_row}, 0, ...)"
            )
        if first != self._next_row:
            raise ValueError(
                f"a tile-compressed image is written in order: the next band "
                f"starts at row {self._next_row}, not {first}"
            )
        rows = arr.shape[0]
        tile = int(self._native.tile_rows)
        is_last = first + rows == self._shape[0]
        if not is_last and rows % tile and rows % self._asked_rows:
            raise ValueError(
                f"a tile-compressed band must hold whole tile rows: {rows} rows is "
                f"not a multiple of the tile height {tile} (only the last band "
                "may be shorter)"
            )
        if self._int_to_float:
            arr = self._band_as_float(np.ascontiguousarray(arr))
        if self._stream_flip is not None:
            size = arr.dtype.itemsize
            signed = np.dtype(f"i{size}")
            mask = np.array(self._stream_flip, dtype=np.dtype(f"u{size}")).view(signed)
            arr = arr.view(signed) ^ mask
        arr = np.ascontiguousarray(arr, dtype=np.dtype(self._stream_dtype))
        if self._plio_check and arr.size:
            lo, hi = int(arr.min()), int(arr.max())
            if lo < 0 or hi >= 2**24:
                raise ValueError(
                    "PLIO_1 can only store pixel values 0..2**24-1, but this band "
                    f"holds stored values {lo}..{hi}; use RICE_1 or GZIP_1"
                )
        if self._held is not None:
            first -= len(self._held)
            arr = np.concatenate([self._held, arr])
            self._held = None
        rest = 0 if is_last else len(arr) % tile
        if rest:
            self._held = arr[-rest:].copy()
            arr = arr[:-rest]
        if len(arr):
            self._native.write(arr, first)


def writer(
    path: str | os.PathLike[str],
    shape: Sequence[int],
    dtype: Any,
    *,
    header: Optional[Mapping[str, Any]] = None,
    compress: bool | str = False,
    tile_shape: Optional[Sequence[int]] = None,
    quantize_level: Optional[float] = None,
    quantize_method: Optional[str] = None,
    dither_seed: Optional[int] = None,
    int_to_float: bool = False,
    checksum: bool = False,
    overwrite: bool = False,
) -> ImageWriter:
    """Open an incremental image writer; see :class:`ImageWriter`."""
    return ImageWriter(
        path,
        shape,
        dtype,
        header=header,
        compress=compress,
        tile_shape=tile_shape,
        quantize_level=quantize_level,
        quantize_method=quantize_method,
        dither_seed=dither_seed,
        int_to_float=int_to_float,
        checksum=checksum,
        overwrite=overwrite,
    )
