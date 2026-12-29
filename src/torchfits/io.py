"""FITS I/O surface, on top of ``torchfits._native``.

This module owns FITS file reads, writes, HDU operations, header extraction,
checksum helpers, subset reads, batch reads, and FITS cache controls.
Arrow-native table APIs live in :mod:`torchfits.table`.
"""

from __future__ import annotations

import atexit
import os
from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from typing import TYPE_CHECKING, Any, Literal, overload

if TYPE_CHECKING:
    from torch import Tensor

    from ._io_engine.subset import SubsetReader
    from ._io_engine.table_reader_api import TableReaderHandle
    from .hdu import HDUList, Header

# Nothing below imports ``torch`` or the native extension at module scope.  The
# extension links no libtorch and may be loaded lazily by metadata calls; only a
# call that returns a tensor imports the Python ``torch`` module.  The data
# modules (image payloads, the read pipeline, subset/table readers, writes) are
# imported inside the functions that need them.  ``import torchfits.io`` is
# therefore cheap even though most of its calls are not.
from torchfits import _native

from ._hdu.card import Card as _Card
from ._hdu.header import Header as _Header
from ._io_engine.caches import (
    cache_lock as _cache_lock,
    cache_stats as _cache_stats,
    cache_subsystem_policy as _cache_subsystem_policy_impl,
    clear_cache_subsystem as _clear_cache_subsystem_impl,
    clear_file_cache as _clear_file_cache_impl,
    get_cache_performance as _get_cache_performance_impl,
    invalidate_path_caches as _invalidate_path_caches_impl,
)
from ._io_engine.checksum_api import verify_checksums as _verify_checksums_impl
from ._io_engine.checksum_api import write_checksums as _write_checksums_impl
from ._io_engine.device import to_device as _to_device
from ._io_engine.device import validate_device as _validate_device
from ._io_engine.hdu_api import autodetect_hdu as _autodetect_hdu_impl
from ._io_engine.hdu_api import get_header as _get_header_impl
from ._io_engine.hdu_api import open_hdulist as _open_hdulist_impl
from ._io_engine.hdu_api import read_colnames as _read_colnames_impl
from ._io_engine.hdu_api import read_extname as _read_extname_impl
from ._io_engine.hdu_api import read_hdu_type as _read_hdu_type_impl
from ._io_engine.hdu_api import read_keys as _read_keys_impl
from ._io_engine.hdu_api import read_nrows as _read_nrows_impl
from ._io_engine.hdu_api import read_num_hdus as _read_num_hdus_impl
from ._io_engine.hdu_api import read_shape as _read_shape_impl
from ._io_engine.hdu_api import read_table_info as _read_table_info_impl
from ._worker_threads import share_cpus_in_worker

_READ_EXC_TYPES = (
    RuntimeError,
    OSError,
    ValueError,
)


def _invalidate_path_caches(path: str) -> None:
    _invalidate_path_caches_impl(path)


def read(
    path: Any,
    hdu: Any = None,
    device: str = "cpu",
    mmap: bool | str = "auto",
    mode: str = "auto",
    return_header: bool = False,
    *,
    fp16: bool = False,
    bf16: bool = False,
    raw_scale: bool = False,
    scale_on_device: bool = True,
    use_cache: bool | None = None,
    columns: str | Sequence[str] | None = None,
    start_row: int = 1,
    num_rows: int = -1,
    cache_capacity: int = 10,
    fast_header: bool = True,
    row_slice: slice | tuple[int, int] | None = None,
) -> Any:
    """Read a FITS image or table from the given path and HDU.

    Returns a ``torch.Tensor`` (images) or ``dict[str, torch.Tensor]``
    (tables as column tensors), optionally with the FITS header.

    ``row_slice`` selects table rows as :func:`torchfits.table.read` does: a
    0-based ``slice(start, stop)`` or ``(start, stop)`` pair. The older
    ``start_row`` (1-based) / ``num_rows`` pair selects the same rows; pass
    one form or the other.

    ``hdu`` is a number counted from 0, a name, a name and its ``EXTVER`` as in
    ``("SCI", 2)``, or a list of those for several HDUs. By default, it is the first
    HDU with an image that has pixels, or else the first table.

    For dataframe workflows (Arrow / ``where=`` / Polars), prefer
    :func:`torchfits.table.read` or :func:`torchfits.table.read_polars`.
    For explicit image tensors, prefer :func:`read_tensor`.
    """
    share_cpus_in_worker()
    if columns is not None:
        columns = [columns] if isinstance(columns, str) else list(columns)
    if row_slice is not None:
        if start_row != 1 or num_rows != -1:
            raise ValueError(
                "read() takes row_slice= or start_row=/num_rows=, not both"
            )

        from ._io_engine.paths import coerce_fits_path
        from ._io_engine.which_hdu import which_hdu

        file: Any
        file, hdu = which_hdu(coerce_fits_path(path), hdu)

        def read_rows() -> Any:
            table, first, count = _rows_of_slice(file, hdu, row_slice)
            return read(
                file,
                table,
                device,
                mmap,
                mode,
                return_header,
                fp16=fp16,
                bf16=bf16,
                raw_scale=raw_scale,
                scale_on_device=scale_on_device,
                use_cache=use_cache,
                columns=columns,
                start_row=first,
                num_rows=count,
                cache_capacity=cache_capacity,
                fast_header=fast_header,
            )

        if not isinstance(file, str):
            return read_rows()
        from ._io_engine.one_version import of_one_version

        return of_one_version(file, read_rows)
    # Most calls want an image, without options. Whatever is not one or cannot be
    # read goes the long way, which also knows what is wrong.
    is_no_image = False
    if (
        (mode == "auto" or mode == "image")
        and not (fp16 or bf16 or raw_scale)
        and (mmap is True or mmap is False or mmap == "auto")
        and (use_cache is None or use_cache is True or use_cache is False)
        and columns is None
        and start_row == 1
        and num_rows == -1
    ):
        if device != "cpu":
            device = _validate_device(device)
        there = None
        if return_header:
            both = _native.read_image_and_header(path, hdu, _Header, _Card)
            image, header = both or (None, None)
        else:
            there = device if device.startswith("cuda") else None
            image, header = _native.read_if_image(path, hdu, device=there), None
        if image is not None:
            with _cache_lock:
                _cache_stats["total_requests"] += 1
                _cache_stats["misses"] += 1
            if device != "cpu" and not there:
                image = _to_device(image, device)
            return (image, header) if return_header else image
        is_no_image = mode == "auto" and not return_header

    pipeline = _pipeline()
    return pipeline.read_unified(
        path=path,
        hdu=hdu,
        device=device,
        mmap=mmap,
        is_no_image=is_no_image,
        options=pipeline.ReadOptions(
            fp16=fp16,
            bf16=bf16,
            raw_scale=raw_scale,
            scale_on_device=scale_on_device,
            use_cache=use_cache,
            columns=columns,
            start_row=start_row,
            num_rows=num_rows,
            cache_capacity=cache_capacity,
            fast_header=fast_header,
            mode=mode,
        ),
        return_header=return_header,
    )


@cache
def _pipeline() -> Any:
    """What reads everything but a plain image. It imports torch."""
    from ._io_engine import _read_pipeline

    return _read_pipeline


def _rows_of_slice(path: Any, hdu: Any, row_slice: Any) -> tuple[Any, int, int]:
    """The table, ``start_row`` and ``num_rows`` of a ``read(row_slice=)`` window,
    clipped to the table as :func:`torchfits.table.read` clips it (a window past the
    end selects no row). Without an HDU, it is about the first table. An image HDU or a
    list of HDUs is refused."""
    from ._table.utils import _normalize_row_slice

    from ._io_engine.which_hdu import is_auto

    if isinstance(hdu, (list, tuple)):
        raise ValueError("row_slice= selects the rows of one table HDU, not a list")
    start_row, num_rows = _normalize_row_slice(row_slice)
    if is_auto(hdu):
        if not isinstance(path, str):
            return hdu, start_row, num_rows  # each file has its own
        hdu = _first_table_of(path)
        if hdu is None:
            raise ValueError(f"row_slice= selects table rows, and {path} has no table")
    kind = str(read_hdu_type(path, hdu))
    if "TABLE" not in kind.upper():
        raise ValueError(
            f"row_slice= selects table rows; HDU {hdu!r} of {path} is {kind}"
        )
    if start_row - 1 >= int(read_nrows(path, hdu)):
        return hdu, 1, 0
    return hdu, start_row, num_rows


def _first_table_of(path: str) -> int | None:
    from ._io_engine.paths import guard_fits_path, is_remote_read_url

    path = guard_fits_path(path)
    if is_remote_read_url(path):
        from ._io_engine.remote_partial import localize_metadata

        path, _ = localize_metadata(path)
    number: int | None = _native.find_table(path)
    return number


@overload
def read_tensor(
    path: str,
    hdu: int | str | tuple[str, int] = ...,
    device: str = ...,
    mmap: bool = ...,
    fp16: bool = ...,
    bf16: bool = ...,
    raw_scale: bool = ...,
    return_header: Literal[False] = ...,
    fallback_get_header: Any = ...,
) -> Tensor: ...


@overload
def read_tensor(
    path: str,
    hdu: int | str | tuple[str, int] = ...,
    device: str = ...,
    mmap: bool = ...,
    fp16: bool = ...,
    bf16: bool = ...,
    raw_scale: bool = ...,
    *,
    return_header: Literal[True],
    fallback_get_header: Any = ...,
) -> tuple[Tensor, Header]: ...


def read_tensor(
    path: str,
    hdu: int | str | tuple[str, int] = 0,
    device: str = "cpu",
    mmap: bool = True,
    fp16: bool = False,
    bf16: bool = False,
    raw_scale: bool = False,
    return_header: bool = False,
    fallback_get_header: Any = None,
) -> Tensor | tuple[Tensor, Header]:
    """Read an N-dimensional array directly to a PyTorch Tensor."""
    share_cpus_in_worker()
    from ._io_engine.image import read_image as _read_image_impl

    return _read_image_impl(
        path=path,
        hdu=hdu,
        device=device,
        mmap=mmap,
        fp16=fp16,
        bf16=bf16,
        raw_scale=raw_scale,
        return_header=return_header,
        fallback_get_header=fallback_get_header,
    )


def read_hdus(
    path: str,
    hdus: Sequence[int | str | tuple[str, int]],
    *,
    device: str = "cpu",
    mmap: bool | str = "auto",
    return_header: bool = False,
) -> list[Any]:
    """Read multiple HDUs from a single FITS file. Returns a list of tensors.

    ``mmap`` is accepted as in :func:`read`, and makes no difference.
    """
    share_cpus_in_worker()
    from ._io_engine.image import read_hdus as _read_hdus_impl

    result: list[Any] = _read_hdus_impl(
        path,
        hdus,
        device=device,
        mmap=mmap,
        return_header=return_header,
    )
    return result


def read_subset(
    path: str,
    hdu: int | str | tuple[str, int],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> Tensor:
    """Read a rectangular subset from an image HDU: box corners (x1, y1)-(x2, y2), half-open."""
    share_cpus_in_worker()
    from ._io_engine.subset import read_subset as _read_subset_impl

    return _read_subset_impl(path, hdu, x1, y1, x2, y2)


def read_cutouts(
    path: str,
    hdu: int | str | tuple[str, int],
    corners: Any,
    size: int | Sequence[int],
    *,
    out: Tensor | None = None,
    fill: float | None = None,
    device: str = "cpu",
    threads: int | None = None,
) -> Tensor:
    """Read many cutouts of one size from an image HDU into one tensor.

    ``corners`` holds the first column and row ``(x, y)`` of each cutout: a
    list, an array or a tensor of shape ``(n, 2)``. ``size`` is ``(height,
    width)``, or one number for squares. The result has the shape ``(n, height,
    width)``, or ``(n, ..., height, width)`` for a cube, whose planes are all
    read. Every pixel is the one that :func:`read_subset` returns.

    All cutouts are read in one native call, without the GIL and on several
    threads. A tile that several of them need is decoded once, and the pages of
    the file are read in the order in which they are stored.

    A cutout that reaches out of the image raises ``ValueError``, unless
    ``fill`` gives the value of the pixels that are missing.

    ``out`` is a tensor of the result's shape to read into, for example the
    pinned memory of a training loop. It may have any type: the pixels are read
    as ``float32`` or ``float64`` when it has one of them. The result is ``out``
    then, and otherwise a new tensor on ``device``.

    ``threads`` limits the threads of this call. The default is what
    :func:`torchfits.get_num_threads` says.
    """
    share_cpus_in_worker()
    if out is None and fill is None:
        # A list of corners in a file on disk. In a new file, the way through Python
        # would take a third of the time. Anything else, and whatever goes wrong, takes
        # that way.
        if device != "cpu":
            device = _validate_device(device)
        there = device if device.startswith("cuda") else None
        cutouts: Tensor | None = _native.cut_if_there(
            path, hdu, corners, size, threads, there
        )
        if cutouts is not None:
            return cutouts if device == "cpu" or there else _to_device(cutouts, device)
    from ._io_engine.subset import read_cutouts as _read_cutouts_impl

    return _read_cutouts_impl(
        path, hdu, corners, size, out=out, fill=fill, device=device, threads=threads
    )


def write_subset(
    path: str | os.PathLike[str],
    data: Any,
    start: Sequence[int],
    hdu: int | str | tuple[str, int] = 0,
    *,
    atomic: bool = False,
) -> None:
    """Overwrite a box of an uncompressed image HDU of an existing file in place.

    ``data`` (a tensor or array of physical values, as ``read`` returns them)
    goes at ``start`` -- one index per axis, tensor axis order, so
    ``write_subset(path, cut, (y1, x1), hdu)`` puts back
    ``cut = read_subset(path, hdu, x1, y1, x2, y2)``. Values are stored through
    the HDU's ``BSCALE``/``BZERO`` (rounded; NaN -> ``BLANK``) and unsigned /
    signed-byte conventions; ``DATASUM``/``CHECKSUM`` are refreshed when
    present. The update is in place and not atomic; ``atomic=True`` copies
    the file and publishes the edited copy instead. Tile-compressed HDUs,
    tables and gzip-wrapped files raise ``ValueError``.
    """
    from ._io_engine.subset_write import write_subset as _write_subset_impl

    _write_subset_impl(path, data, start, hdu, atomic=atomic)


def open_subset_reader(
    path: str, hdu: int | str | tuple[str, int] = 0, device: str = "cpu"
) -> SubsetReader:
    """Open a reusable subset reader for repeated cutout access on an image HDU."""
    share_cpus_in_worker()
    from ._io_engine.subset import open_subset_reader as _open_subset_reader_impl

    return _open_subset_reader_impl(path, hdu=hdu, device=device)


def open_table_reader(
    path: str, hdu: int | str | tuple[str, int] = 1
) -> TableReaderHandle:
    """Open a reusable table reader for repeated column/row access on one HDU.

    Filtered reads (``where=``) are not supported on the persistent reader;
    use :func:`torchfits.table.read_torch` with ``where=`` instead.
    """
    share_cpus_in_worker()
    from ._io_engine.table_reader_api import (
        open_table_reader as _open_table_reader_impl,
    )

    return _open_table_reader_impl(path, hdu=hdu)


def open(path: str, mode: str = "r", *, inherit: bool = False) -> HDUList:
    """Open a FITS file and return an HDUList for low-level HDU/header access.

    ``inherit=True`` merges the primary header into each extension header
    that has ``INHERIT = T`` (see :func:`read_header`).
    """
    share_cpus_in_worker()
    return _open_hdulist_impl(path, mode=mode, inherit=inherit)


def write(
    path: str | os.PathLike[str],
    data: Any,
    header: Header | dict[str, Any] | Sequence[Any] | None = None,
    overwrite: bool = False,
    compress: bool | str = False,
    quantize: Any = None,
    checksum: bool = False,
    *,
    tile_shape: Sequence[int] | None = None,
    quantize_level: float | None = None,
    quantize_method: str | None = None,
    dither_seed: int | None = None,
    int_to_float: bool = False,
) -> None:
    """Write a tensor or numpy array to a FITS file (primary or image extension).

    ``quantize="robust"`` (or a ``lo_q``/``hi_q`` dict) packs float images to
    ``BITPIX=16`` with robust ``BSCALE``/``BZERO``. Default keeps native float.

    ``compress`` takes a codec name: ``"RICE_1"``, ``"GZIP_1"``, ``"GZIP_2"``,
    ``"HCOMPRESS_1"``, ``"PLIO_1"`` or ``"BZIP2_1"``;
    ``True`` is ``"RICE_1"``. It compresses the image HDUs: a table
    is written uncompressed, as ``fpack`` leaves one without ``-table``
    (``torchfits.table.write(compress=)`` writes a tile-compressed table).
    Integer images are lossless with every codec. Float images are lossless with ``GZIP_1`` (and with ``GZIP_2``
    under ``quantize_level=0``); ``GZIP_2``, ``RICE_1``, ``HCOMPRESS_1`` and
    ``BZIP2_1`` quantize them (lossy) at CFITSIO's default level unless
    ``quantize_level`` says otherwise, and ``PLIO_1`` refuses them. BZIP2_1
    files are only readable by CFITSIO builds compiled with bzip2.

    ``checksum=True`` writes DATASUM/CHECKSUM keywords for every HDU
    after the payload lands; verify later with :func:`verify_checksums`.

    ``tile_shape`` sets the compression tile per image axis (tensor axis
    order, trailing axes; ``-1`` = whole axis), like ``fpack -t``. Default:
    one row per tile (16 rows for ``HCOMPRESS_1``). Requires ``compress=``.

    ``quantize_level`` / ``quantize_method`` / ``dither_seed`` control how
    float images are quantized in a tile-compressed write (``fpack -q``):
    ``quantize_level > 0`` is noise-relative, ``< 0`` an absolute step and
    ``0`` lossless (``GZIP_1``/``GZIP_2``); ``quantize_method`` is
    ``"subtractive_dither_1"`` (default), ``"subtractive_dither_2"`` or
    ``"no_dither"``; ``dither_seed`` (1..10000) makes the output reproducible.
    ``int_to_float=True`` compresses integer images as quantized float32
    (``fpack -i2f``; lossy, the image reads back as ``float32``).
    """
    from ._io_engine.write_api import write as _write_impl

    if header is not None and not isinstance(header, dict):
        from .hdu import Header as CardHeader  # a list of cards

        header = CardHeader(header)
    return _write_impl(
        path,
        data,
        header=header,
        overwrite=overwrite,
        compress=compress,
        quantize=quantize,
        checksum=checksum,
        tile_shape=tile_shape,
        quantize_level=quantize_level,
        quantize_method=quantize_method,
        dither_seed=dither_seed,
        int_to_float=int_to_float,
    )


def write_tensor(
    path: str,
    tensor: Any,
    header: Any = None,
    overwrite: bool = False,
    compress: bool | str = False,
    quantize: Any = None,
    checksum: bool = False,
    *,
    tile_shape: Sequence[int] | None = None,
    quantize_level: float | None = None,
    quantize_method: str | None = None,
    dither_seed: int | None = None,
    int_to_float: bool = False,
) -> None:
    """Write a single PyTorch Tensor directly to a FITS image extension.

    Takes the same tile-compression keywords as :func:`write`.
    """
    import torch

    if not isinstance(tensor, torch.Tensor):
        raise TypeError("tensor must be a torch.Tensor")
    return write(
        path,
        tensor,
        header=header,
        overwrite=overwrite,
        compress=compress,
        quantize=quantize,
        checksum=checksum,
        tile_shape=tile_shape,
        quantize_level=quantize_level,
        quantize_method=quantize_method,
        dither_seed=dither_seed,
        int_to_float=int_to_float,
    )


def insert_hdu(
    path: str,
    data: Any,
    index: int = 1,
    header: dict[str, Any] | None = None,
    compress: bool | str = False,
    *,
    tile_shape: Sequence[int] | None = None,
    quantize_level: float | None = None,
    quantize_method: str | None = None,
    dither_seed: int | None = None,
    int_to_float: bool = False,
) -> None:
    """Insert a new image HDU into an existing FITS file at the given index.

    ``compress=`` and the tile-compression keywords of :func:`write`
    (``tile_shape``, ``quantize_level``, ...) apply to the new HDU only.
    """
    from ._io_engine.write_api import insert_hdu as _insert_hdu_impl

    return _insert_hdu_impl(
        path,
        data,
        index=index,
        header=header,
        compress=compress,
        tile_shape=tile_shape,
        quantize_level=quantize_level,
        quantize_method=quantize_method,
        dither_seed=dither_seed,
        int_to_float=int_to_float,
    )


def replace_hdu(
    path: str,
    hdu: int | str | tuple[str, int],
    data: Any,
    header: dict[str, Any] | None = None,
    compress: bool | str = False,
    *,
    tile_shape: Sequence[int] | None = None,
    quantize_level: float | None = None,
    quantize_method: str | None = None,
    dither_seed: int | None = None,
    int_to_float: bool = False,
) -> None:
    """Replace an existing HDU in a FITS file with new data.

    ``compress=`` and the tile-compression keywords of :func:`write`
    (``tile_shape``, ``quantize_level``, ...) apply to the replacement only.
    """
    from ._io_engine.write_api import replace_hdu as _replace_hdu_impl

    return _replace_hdu_impl(
        path,
        hdu,
        data,
        header=header,
        compress=compress,
        tile_shape=tile_shape,
        quantize_level=quantize_level,
        quantize_method=quantize_method,
        dither_seed=dither_seed,
        int_to_float=int_to_float,
    )


def delete_hdu(
    path: str,
    hdu: int | str | tuple[str, int],
    compress: bool | str = False,
) -> None:
    """Delete an HDU from a FITS file by index or name."""
    # Torch-free: the write_api module imports torch for the tensor writers.
    from ._io_engine._hdu_edit import delete_hdu as _delete_hdu_impl

    return _delete_hdu_impl(path, hdu, compress=compress)


def read_header(
    path: str, hdu: Any = 0, *, inherit: bool = False, decompress: bool = True
) -> Header:
    """Read the FITS header for the given HDU as a Header dict-like object.

    Default ``hdu=0``. Pass ``hdu=None`` or ``hdu="auto"`` to autodetect.
    ``inherit=True`` applies the ``INHERIT`` convention: an extension header
    with ``INHERIT = T`` also carries the primary header's keywords (its own
    values win; mandatory/structural keywords, ``CHECKSUM``/``DATASUM`` and
    ``COMMENT``/``HISTORY`` are not inherited) and reads back ``INHERIT = F``.
    The header of a tile-compressed image or table is the one that funpack
    restores, with the ``BITPIX`` and ``NAXISn`` of the pixels and rows that the
    readers return. ``decompress=False`` gives the cards as they are in the
    file, where it is a ``BINTABLE`` with cards about its compression.
    """

    def read() -> Header:
        header = _get_header_impl(
            path, hdu, autodetect_hdu=_autodetect_hdu_impl, stored=not decompress
        )
        if inherit and "XTENSION" in header:
            from ._hdu.header import _header_flag, merge_inherited

            if _header_flag(header.get("INHERIT")):
                primary = _get_header_impl(path, 0, autodetect_hdu=_autodetect_hdu_impl)
                header = merge_inherited(primary, header)
        return header

    if not inherit:
        return read()
    from ._io_engine.one_version import of_one_version

    return of_one_version(path, read)


def read_nrows(path: str, hdu: Any = 1) -> int:
    """Return table ``NAXIS2`` / row count without materializing the full header.

    Default ``hdu=1``. For bloated headers
    prefer this over ``read_header(...).get("NAXIS2")``.
    """
    return _read_nrows_impl(path, hdu)


def read_keys(path: str, keys: Any, hdu: Any = 0) -> dict[str, Any]:
    """Read selected header keywords without materializing the full header.

    Each key gets the value :func:`read_header` gives it (native code reads
    the same header text by the same rules). Missing keys raise
    :class:`torchfits.KeywordNotFoundError` (a ``KeyError`` and ``RuntimeError``).
    Default ``hdu=0`` matches :func:`read_header`.
    """
    return _read_keys_impl(path, keys, hdu=hdu)


def read_shape(path: str, hdu: Any = 0) -> tuple[int, tuple[int, ...]]:
    """Return ``(bitpix, shape)`` without materializing the full header.

    Shape is torch / row-major order. Default ``hdu=0``.
    """
    return _read_shape_impl(path, hdu)


def read_hdu_type(path: str, hdu: Any = 0) -> str:
    """Return HDU type (``IMAGE`` / ``BINARY_TABLE`` / …) without a full header dump."""
    return _read_hdu_type_impl(path, hdu)


def read_num_hdus(path: str) -> int:
    """Return the number of HDUs in ``path`` (one open; no header dump)."""
    return _read_num_hdus_impl(path)


def read_colnames(path: str, hdu: Any = 1) -> list[str]:
    """Return table column names without materializing the full header."""
    return _read_colnames_impl(path, hdu)


def read_extname(path: str, hdu: Any = 0) -> str | None:
    """Return ``EXTNAME`` for an HDU, or ``None`` if absent."""
    return _read_extname_impl(path, hdu)


def read_table_info(path: str, hdu: Any = 1) -> dict[str, Any]:
    """Return ``{nrows, colnames, tforms}`` in one open (no full header dump)."""
    return _read_table_info_impl(path, hdu)


def _write_header_cards_if_supported(
    path: str,
    hdu: int,
    header: dict[str, Any] | list[tuple[str, Any, str]] | Header | None,
    *,
    invalidate: bool = True,
    is_alone: bool = False,
) -> None:
    """Replay selected header cards, without torch.

    When the header *is_alone*, the file ends with it, and its data come later.
    """
    if not header:
        return
    header_obj = header if isinstance(header, _Header) else _Header(header)
    if not header_obj.cards:
        return

    if invalidate:
        _invalidate_path_caches(path)
    _native.write_cards(path, int(hdu), list(header_obj.cards), is_alone=is_alone)
    if invalidate:
        _invalidate_path_caches(path)


def _delete_header_key_if_supported(
    path: str, hdu: int, key: str, *, is_alone: bool = False
) -> None:
    """Delete one header key, without torch."""
    _invalidate_path_caches(path)
    _native.delete_key(path, int(hdu), str(key), is_alone=is_alone)
    _invalidate_path_caches(path)


def read_batch(
    file_paths: list[str],
    hdu: int = 0,
    device: str = "cpu",
    *,
    strict: bool = False,
) -> list[Tensor]:
    """Read the same HDU from multiple FITS files.

    Returns a ``list`` of tensors, one per input path and in input order.

    A path that cannot be read always raises: the result list is never
    silently short, so positions always map 1:1 onto ``file_paths``. A
    missing file (``FileNotFoundError``) or HDU (``HDUNotFoundError``) keeps
    its type. With ``strict=False`` (the default) any other failure is
    re-raised as a ``RuntimeError`` naming the path and how many files
    preceded it; with ``strict=True`` the original exception propagates
    unchanged.
    """
    share_cpus_in_worker()
    import logging

    from ._io_engine.batch import read_batch as _read_batch_impl

    return _read_batch_impl(
        read_func=read,
        read_exc_types=_READ_EXC_TYPES,
        log=logging.getLogger(__name__),
        file_paths=file_paths,
        hdu=hdu,
        device=device,
        strict=strict,
    )


def read_batch_info(file_paths: list[str]) -> Any:
    """Count how many of *file_paths* exist before a batch read.

    Returns ``{"num_files": ..., "existing_files": ...}``. It neither opens
    the files nor compares their shapes or dtypes.
    """
    from ._io_engine.batch import get_batch_info as _get_batch_info_impl

    return _get_batch_info_impl(file_paths)


def get_cache_performance() -> dict[str, Any]:
    """Return cache hit/miss statistics for the in-process I/O caches."""
    return _get_cache_performance_impl()


def clear_file_cache(
    *,
    data: bool = True,
    meta: bool = True,
    hdu_types: bool = True,
    stats: bool = True,
    cpp: bool = True,
) -> None:
    """Clear in-process FITS I/O caches, counters, and native shared metadata."""
    return _clear_file_cache_impl(
        data=data,
        meta=meta,
        hdu_types=hdu_types,
        stats=stats,
        cpp=cpp,
    )


def cache_subsystem_policy(name: str) -> dict[str, bool]:
    """Return the clear flags for a named FITS I/O cache subsystem."""
    return _cache_subsystem_policy_impl(name)


def clear_cache_subsystem(name: str) -> None:
    """Clear all caches for the given subsystem name."""
    _clear_cache_subsystem_impl(name)


# At interpreter exit, while what frees the arrays is still there.
atexit.register(_clear_file_cache_impl)


def write_checksums(
    path: str, hdu: int | str | tuple[str, int] = 0, *, atomic: bool = False
) -> None:
    """Write DATASUM and CHECKSUM keywords for the given HDU (index or EXTNAME).

    With ``atomic=True``, that happens in a copy, which then replaces the file.
    """
    return _write_checksums_impl(path, hdu=hdu, atomic=atomic)


def verify_checksums(path: str, hdu: int | str | tuple[str, int] = 0) -> dict[str, Any]:
    """Verify DATASUM and CHECKSUM for the given HDU (index or EXTNAME).

    Returns a dict of status.
    """
    return _verify_checksums_impl(path, hdu=hdu)


def update_header(
    path: str | os.PathLike[str],
    updates: Mapping[str, Any] | None = None,
    *,
    hdu: int | str | tuple[str, int] = 0,
    delete: str | Iterable[str] = (),
    rename: Mapping[str, str] | None = None,
    history: str | Iterable[str] = (),
    comment: str | Iterable[str] = (),
    checksum: Literal["keep", "write"] = "keep",
    atomic: bool = False,
) -> None:
    """Edit one HDU's header keywords in place.

    ``updates`` maps keyword -> value, or -> ``(value, comment)`` to also set
    the card comment (a bare value keeps the existing comment). Keywords
    longer than 8 characters or with spaces are written as ``HIERARCH``
    cards; long strings use ``CONTINUE`` cards. ``delete`` removes keywords,
    ``rename`` maps OLD -> NEW (value and comment kept), and ``history`` /
    ``comment`` append ``HISTORY`` / ``COMMENT`` lines. Edits run in that
    order: delete, rename, set, history, comment.

    The whole request is validated before any byte is written: a structural
    keyword (``SIMPLE``, ``BITPIX``, ``NAXISn``, ``TFORMn``, ...) raises
    ``ValueError``, and a deleted or renamed keyword the HDU lacks raises
    :class:`KeywordNotFoundError`; the file is then unchanged. When the
    new cards fit in the header's blank padding only header bytes change;
    otherwise, and with ``atomic=True``, the file is rewritten to a copy that
    replaces it atomically.
    With ``checksum="keep"`` (default) an HDU that carried
    ``CHECKSUM``/``DATASUM`` keeps them up to date, without a look at its
    data; ``"write"`` computes both, and adds them where absent. Whole-file compressed (``.gz``) and remote files are
    refused. Same code path as ``torchfits setkey``.
    """
    from ._io_engine._header_edit import update_header as _update_header_impl

    _update_header_impl(
        path,
        updates,
        hdu=hdu,
        delete=delete,
        rename=rename,
        history=history,
        comment=comment,
        checksum=checksum,
        atomic=atomic,
    )


def _normalize_cpp_table_data(
    table_dict: dict[str, Any], *, fixed_strings: bool = False
) -> dict[str, Any]:
    from ._io_engine._write_helpers import (
        _normalize_cpp_table_data as _impl,
    )

    return _impl(table_dict, fixed_strings=fixed_strings)


__all__ = [
    "cache_subsystem_policy",
    "clear_cache_subsystem",
    "clear_file_cache",
    "delete_hdu",
    "get_cache_performance",
    "insert_hdu",
    "open",
    "open_subset_reader",
    "open_table_reader",
    "read",
    "read_batch",
    "read_batch_info",
    "read_colnames",
    "read_cutouts",
    "read_extname",
    "read_hdu_type",
    "read_header",
    "read_hdus",
    "read_keys",
    "read_nrows",
    "read_num_hdus",
    "read_shape",
    "read_subset",
    "read_table_info",
    "read_tensor",
    "replace_hdu",
    "update_header",
    "verify_checksums",
    "write",
    "write_checksums",
    "write_tensor",
]
