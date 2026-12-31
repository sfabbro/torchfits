"""FITS write helpers for the torchfits I/O engine."""

from __future__ import annotations

import os
from functools import partial
from typing import Any, Callable, Dict, Optional, Sequence, Union

from .._env import durable
from .._errors import FileChangedError, TruncatedFITSError
from ..hdu import HDUList, Header
from .paths import guard_write_path
from .checksum_api import write_checksums as _write_checksums_impl
from ._tile_compression import (
    CompressionOptions,
    canonical_algorithm,
    compression_options,
)
from ._hdu_copies import write_hdus
from ._hdu_rewrite import _write_hdus_with_optional_compression
from ._file_ops import (
    _invalidate_written_target,
    _reclaim_stale_temps,
    _require_writable_parent,
    already_exists,
    another_file,
    hdus_written_again,
)
from .caches import invalidate_path_caches
from .groups_write import is_random_groups_payload
from ._ragged import join_rows

# Re-exported: _table/write.py imports the atomic publish helper from here.
from ._file_ops import atomic_write_target as atomic_write_target
from ._write_coerce import (
    compressed_hdus_for_write,
    refuse_quantize,
    image_hdu_dicts_for_write,
)
from ._write_helpers import (
    _aligned_table_header,
    _can_use_cpp_table_writer,
    unwritable_columns_error,
    encode_logical_nulls,
    split_logical_nulls,
    _normalize_cpp_table_data,
    plain_layout,
    with_typed_lists,
    _normalize_table_input,
    _prepare_quantized_table_data_for_write,
    _prepare_unsigned_table_data_for_write,
    _write_boundary_header,
    _without_unfit_column_cards,
    _replay_cards,
    is_unnamed_table,
)

from ._hdu_edit import delete_hdu
from ._hdu_rewrite import (
    insert_hdu,
    replace_hdu,
)

__all__ = [
    "write",
    "insert_hdu",
    "replace_hdu",
    "delete_hdu",
]


def _write_all_checksums(path: str) -> None:
    """Write DATASUM/CHECKSUM for every HDU of a freshly written file."""
    from .. import _core_api

    n_hdus = _core_api.read_num_hdus(str(path))
    for hdu in range(n_hdus):
        _write_checksums_impl(str(path), hdu=hdu)


def write(
    path: str | os.PathLike[str],
    data: Any,
    header: Optional[Header | Dict[str, Any]] = None,
    overwrite: bool = False,
    compress: Union[bool, str] = False,
    quantize: Any = None,
    checksum: bool = False,
    *,
    tile_shape: Optional[Sequence[int]] = None,
    quantize_level: Optional[float] = None,
    quantize_method: Optional[str] = None,
    dither_seed: Optional[int] = None,
    int_to_float: bool = False,
) -> None:
    """Write data to FITS file.

    Args:
        path: Output file path
        data: Data to write (Tensor, table mapping, or HDUList)
        header: Optional FITS header dictionary
        overwrite: Whether to overwrite existing files
        compress: Tile-compress the image HDUs (True is RICE_1); tables
            are written uncompressed, as fpack leaves them without -table.
            With False, the HDUs of an opened file stay as they are,
            compressed or not; "NONE" unpacks the images
        quantize: Opt-in robust int16 packing for float images or table
            columns. ``None`` (default) keeps native float storage.
            For images: ``"robust"`` or ``{"lo_q", "hi_q", "keep_zero"}``.
            For dict tables: ``"robust"`` (all float columns) or
            ``{"col": "robust" | opts}``.
        checksum: When True, compute and write DATASUM/CHECKSUM
            keywords for every HDU after the payload lands (archive-ingest
            friendly). Verify later with :func:`torchfits.verify_checksums`.
        tile_shape: Tile size per image axis for tile-compressed writes, in
            tensor axis order (``(rows, cols)`` for a 2-D image); it covers the
            trailing axes and leading axes get tile size 1. ``-1`` (or a size
            past the axis length) means the whole axis. Default: one image row
            per tile (16 rows for ``HCOMPRESS_1``). Requires ``compress=``.
        quantize_level: Quantization of floating-point images in a
            tile-compressed write (``fpack -q``): ``> 0`` sets the step to
            the tile noise sigma divided by the level, ``< 0`` sets an
            absolute step of ``abs(level)``, ``0`` stores floats losslessly
            (``GZIP_1``/``GZIP_2`` only). Default: lossless for ``GZIP_1``,
            4.0 otherwise. Integer images are never quantized.
        quantize_method: ``"subtractive_dither_1"`` (CFITSIO default),
            ``"subtractive_dither_2"`` (also keeps exact zeros) or
            ``"no_dither"`` (default level 16).
        dither_seed: Dither seed in 1..10000 for reproducible quantization
            (default: one from the clock).
        int_to_float: Compress integer images as quantized float32, like
            ``fpack -i2f``: physical values (after ``BSCALE``/``BZERO``,
            ``BLANK`` -> NaN) are quantized at ``quantize_level`` (default
            4.0). Lossy; the stored image becomes ``BITPIX = -32``.

    Image tensors on non-CPU devices are detached and copied to CPU before
    the writer runs (in-memory input tensors are not modified).
    """
    path = guard_write_path(path)
    if str(path).rstrip().lower().endswith(".bz2"):
        # A plain FITS file under this name would mislead every reader.
        raise ValueError(
            "Writing bzip2-wrapped FITS files ('.bz2') is not supported; "
            "use compress='BZIP2_1' for tile compression inside the file."
        )
    path_exists = _check_target(path, overwrite)
    options = compression_options(
        compress,
        tile_shape=tile_shape,
        quantize_level=quantize_level,
        quantize_method=quantize_method,
        dither_seed=dither_seed,
        int_to_float=int_to_float,
    )
    unpack = isinstance(compress, str) and canonical_algorithm(compress) == "NONE"
    if unpack:
        # No tile compression: the plain write of compress=False. The
        # compressed writer would put an empty primary HDU before the pixels.
        compress = False

    # Always write a fresh temp file and publish it afterwards: a failed write
    # then never creates or deletes anything at ``path``, and overwrite=False
    # never clobbers a file that another writer created meanwhile.
    write_to = partial(
        _write_new_file,
        data=data,
        header=header,
        compress=compress,
        quantize=quantize,
        checksum=checksum,
        options=options,
        unpack=unpack,
    )
    with hdus_written_again(path, data):
        _write_and_publish(path, data, write_to, overwrite, compress, path_exists)


def _write_and_publish(
    path: str,
    data: Any,
    write_to: Callable[..., None],
    overwrite: bool,
    compress: Union[bool, str],
    path_exists: bool,
) -> None:
    if _is_one_native_call(path, data, compress):
        _write_at_once(path, data, partial(write_to, replace=overwrite))
        return
    # A new file (nothing at ``path``, not even a dangling symlink) is
    # published at ``path`` itself: its directory is resolved by the kernel,
    # so only an existing name needs the realpath walk.
    target = (
        path if not path_exists and not os.path.islink(path) else os.path.realpath(path)
    )
    with atomic_write_target(path, overwrite, target=target) as temp_path:
        _write_checked(temp_path, data, write_to, name=path)
    # After the rename, never before: see atomic_write_target.
    _invalidate_written_target(path, target)


def write_plain_table(
    path: str, data: Dict[str, Any], *, overwrite: bool, checksum: bool
) -> bool:
    """:func:`write` for columns that :func:`plain_layout` knows, without all that
    it does for other data. The caller has checked the name of the file. False,
    and nothing done, if the file is to be a ``.gz``."""
    if path.lower().endswith(".gz"):
        return False
    _check_target(path, overwrite)
    write_to = partial(
        _write_plain_columns, data=data, checksum=checksum, replace=overwrite
    )
    _write_at_once(path, data, write_to)
    return True


def _check_target(path: str, overwrite: bool) -> bool:
    """Whether there is something at ``path``. Raises if it has to stay."""
    if not os.path.exists(path):
        return False
    if not overwrite:
        raise FileExistsError(
            f"File '{path}' already exists. Use overwrite=True to overwrite."
        )
    if os.path.isdir(path):
        raise IsADirectoryError(path)
    return True


def _write_at_once(path: str, data: Any, write_to: Callable[[str], None]) -> None:
    """:func:`_write_checked` for a single native call, which publishes the file
    too, and what comes after each write."""
    try:
        with another_file(path):
            _write_checked(path, data, write_to, publishes=True)
    except FileExistsError:
        raise already_exists(path) from None
    except OSError:
        _require_writable_parent(path, None)  # which says what is wrong with it
        raise
    _reclaim_stale_temps(os.path.dirname(path) or ".")
    invalidate_path_caches(path)


def _is_one_native_call(path: str, data: Any, compress: Union[bool, str]) -> bool:
    """Whether a single native call writes all of the file, so that it can
    publish it too."""
    return not (
        compress
        or isinstance(data, HDUList)
        or is_random_groups_payload(data)
        or path.lower().endswith(".gz")
    )


def _write_checked(
    path: str,
    data: Any,
    write_to: Callable[[str], None],
    *,
    publishes: bool = False,
    name: Optional[str] = None,
) -> None:
    """``write_to(path)`` with the errors that :func:`write` documents; they
    call the file ``name``."""
    try:
        write_to(path)
    except (FileChangedError, TruncatedFITSError):
        raise  # about the file from which an HDU comes
    except (ValueError, TypeError):
        # Argument errors (non-ASCII text, bad quantize=, a compress= of the
        # wrong type, ...) are documented as ValueError / TypeError; wrapping
        # them hid the contract from callers.
        raise
    except Exception as e:
        if publishes and isinstance(e, OSError):
            raise  # about ``path`` itself
        reason = _unsupported_image_dtype(data) or str(e)
        raise RuntimeError(
            f"Failed to write FITS file '{name or path}': {reason}"
        ) from e


def _write_plain_columns(
    path: str, data: Dict[str, Any], checksum: bool, replace: Optional[bool]
) -> None:
    """Write columns that :func:`plain_layout` knows."""
    from torchfits import _native

    _native.write_table(
        path,
        _normalize_cpp_table_data(data, fixed_strings=True),
        checksum=checksum,
        replace=replace,
        lasts=durable(),
    )


def _write_dict_table(
    path: str,
    data: Dict[str, Any],
    header: Optional[Header | Dict[str, Any]],
    quantize: Any,
    checksum: bool = False,
    replace: Optional[bool] = None,
) -> None:
    """Write a dict table through the native table writer."""
    from torchfits import _native

    data = with_typed_lists(data)
    not_packed = quantize is None or quantize is False
    if not_packed and not header and plain_layout(data) is not None:
        _write_plain_columns(path, data, checksum, replace)
        return
    data = join_rows(data, can=not_packed)
    # A header that names its columns annotates the columns of those names.
    header = _aligned_table_header(header, list(data))
    # The caller's TZEROn decides an unsigned column's storage, as in
    # table.write: a TZERO1 = 0 was overridden by the convention offset.
    given = dict(data)
    from .._table._cell_shape import shape_rows_for_write

    data, cell_schema = shape_rows_for_write(data)
    data, table_schema, _ = _prepare_unsigned_table_data_for_write(
        data, cell_schema, header=header
    )
    unpacked = dict(data)
    data, q_schema, q_changed = _prepare_quantized_table_data_for_write(
        data, quantize, table_schema, given=given
    )
    if q_changed:
        table_schema = q_schema
        # The quantizer writes the packed columns' TNULL/TSCAL/TZERO: a
        # caller TNULL1 = 0 made the NaN code read back as a number.
        from .quantize import without_quantized_column_cards

        packed = {n for n in data if data[n] is not unpacked.get(n)}
        header = without_quantized_column_cards(header, list(data), packed)
    data = encode_logical_nulls(data)
    if not _can_use_cpp_table_writer(data):
        raise unwritable_columns_error(data)
    data, nulls = split_logical_nulls(
        _normalize_cpp_table_data(data, fixed_strings=True)
    )
    header_obj = _without_unfit_column_cards(
        _write_boundary_header(header), data, table_schema, source=header
    )
    # The full card list and the checksums go in through the creating handle.
    _native.write_table(
        path,
        data,
        schema=table_schema,
        cards=_replay_cards(header_obj),
        checksum=checksum,
        logical_nulls=nulls,
        replace=replace,
        lasts=durable(),
        unnamed=is_unnamed_table(header),
    )


_IMAGE_DTYPES = frozenset(
    {
        "uint8",
        "int8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
        "float32",
        "float64",
    }
)


def _unsupported_image_dtype(data: Any) -> str | None:
    """A sentence for an image payload whose dtype FITS cannot store, else None.

    Run only after a write failed: names the dtype, lists what FITS images
    hold and how to convert (the native writer only says "Unsupported").
    """
    items = data if isinstance(data, (list, tuple)) else [data]
    for item in items:
        if isinstance(item, dict):
            item = item.get("data")
        dtype = getattr(item, "dtype", None)
        if dtype is None:
            continue
        name = getattr(dtype, "name", None) or str(dtype).removeprefix("torch.")
        if name in _IMAGE_DTYPES:
            continue
        if "complex" in name:
            fix = "store the real and imaginary parts, e.g. torch.view_as_real(x)"
        elif name == "bool":
            fix = "convert it, e.g. x.to(torch.uint8)"
        else:
            fix = "convert it, e.g. x.to(torch.float32)"
        return (
            f"a {name} image cannot be stored in FITS (images hold uint8, int8, "
            f"int16, uint16, int32, uint32, int64, uint64, float32 or float64); {fix}"
        )
    return None


def _write_new_file(
    path: str,
    data: Any,
    header: Optional[Header | Dict[str, Any]],
    compress: Union[bool, str],
    quantize: Any,
    checksum: bool,
    options: Optional[CompressionOptions] = None,
    replace: Optional[bool] = None,
    unpack: bool = False,
) -> None:
    """write() body: ``path`` is a temp path that does not exist yet, or with
    ``replace`` True or False the file itself, which the native writer then
    publishes when it is complete (:func:`_is_one_native_call`).

    The inputs are coerced into HDUs by ``_write_coerce``; this function only
    picks the writer, runs it, and stamps checksums.
    """
    overwrite = False
    from torchfits import _native

    if isinstance(data, HDUList) and not compress:
        refuse_quantize(quantize)
        write_hdus(path, data._hdus, header, checksum=checksum, unpack=unpack)
        return

    if is_random_groups_payload(data):
        from .groups_write import write_random_groups

        write_random_groups(path, data, header, checksum=checksum, compress=compress)
        return

    columns = _normalize_table_input(data, ragged=not compress)
    # An Arrow / pandas / polars / astropy table is a table whatever its
    # column names: only a plain dict can be the image form {"data", "header"}.
    as_table = columns is not data
    if isinstance(columns, dict) and (as_table or "data" not in columns):
        from .._table.described import header_of, units_of, with_unit_cards

        header = header_of(header, data)
        header = with_unit_cards(header, units_of(data), list(columns))
    data = columns

    if compress:
        _write_hdus_with_optional_compression(
            path,
            compressed_hdus_for_write(data, header, quantize, as_table=as_table),
            compress=compress,
            overwrite=overwrite,
            options=options,
        )
        if checksum:
            _write_all_checksums(path)
        invalidate_path_caches(path)
        return

    if isinstance(data, dict) and (as_table or "data" not in data):
        _write_dict_table(path, data, header, quantize, checksum, replace)
        return

    # One native call writes every HDU's cards, pixels and checksums.
    _native.write_file(
        path,
        image_hdu_dicts_for_write(data, header, quantize),
        checksum=checksum,
        replace=replace,
        lasts=durable(),
    )
