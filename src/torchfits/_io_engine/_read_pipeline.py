"""What :func:`torchfits.read` does for everything but a plain image."""

from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING, Any, cast

import torch
from torchfits import _native
from torch import Tensor

from .._errors import (
    HDUNotFoundError,
    HDUTypeError,
    TruncatedFITSError,
    UnknownColumnError,
    path_text,
)
from .._hdu.card import Card
from .._hdu.header import Header
from ._hdu_lookup import (
    raise_hdu_index_error,
    raise_lookup_failure,
    unknown_columns_error,
)
from .caches import (
    cache_lock,
    cache_stats,
    check_read_cache,
    path_version,
    store_cached_read,
)
from .device import batch_to_device, move_table_columns, to_device, validate_device
from .hdu_api import autodetect_hdu
from .one_version import (
    Changed,
    Watch,
    require_open,
    until_same,
)
from .options import ReadOptions
from .paths import (
    coerce_fits_path,
    guard_fits_path,
    is_remote_read_url,
    name_address,
)
from .which_hdu import NamedHDU, as_hdu, is_auto, names_no_hdu, which_hdu

if TYPE_CHECKING:
    from .._table.rows import OpenTable

_log = logging.getLogger(__name__)
_READ_ERRORS = (RuntimeError, OSError, ValueError)


def _reject_negative_hdu(path: str, hdu: Any) -> None:
    """A negative index is an HDUNotFoundError naming the file, on every route."""
    if isinstance(hdu, int) and not isinstance(hdu, bool) and hdu < 0:
        raise_hdu_index_error(path, hdu)


def _validate(
    hdu: Any, device: str, mmap: bool | str, options: ReadOptions
) -> tuple[bool, bool]:
    """(whether only an image will do, whether only a table will do)."""
    if hdu is not None and not isinstance(hdu, (int, str, list, tuple)):
        raise TypeError(
            "hdu must be an int (0-based index), an EXTNAME string, None or "
            f"'auto', or a list of those; got {type(hdu).__name__} {hdu!r}"
        )
    validate_device(device)
    if isinstance(mmap, str) and mmap.strip().lower() != "auto":
        raise ValueError("mmap must be bool or 'auto'")
    if not isinstance(mmap, (bool, str)):
        raise ValueError("mmap must be bool or 'auto'")
    mode = str(options.mode).strip().lower()
    if mode not in {"auto", "image", "table"}:
        raise ValueError("mode must be 'auto', 'image', or 'table'")
    if mode == "image" and _selects_rows(options):
        raise ValueError("mode='image' does not support table row/column options")
    return mode == "image", mode == "table"


def _selects_rows(options: ReadOptions) -> bool:
    return (
        options.columns is not None or options.start_row != 1 or options.num_rows != -1
    )


def _is_plain(options: ReadOptions, force_table: bool) -> bool:
    """Whether images can be read as they are, many at once."""
    return not (
        force_table
        or options.fp16
        or options.bf16
        or options.raw_scale
        or _selects_rows(options)
    )


def read_unified(
    *,
    path: Any,
    hdu: Any,
    device: str,
    mmap: bool | str,
    options: ReadOptions,
    return_header: bool,
    is_no_image: bool = False,
) -> Any:
    """Read whatever ``path`` and ``hdu`` name.

    A failed read of one file is looked at once more: a missing local file
    raises ``FileNotFoundError`` and an absent HDU ``HDUNotFoundError``.
    ``is_no_image`` says that the caller has found no image under this name.
    """
    given = path
    path, hdu = which_hdu(coerce_fits_path(path), hdu)
    is_no_image = is_no_image and path is given
    try:
        return _read(path, hdu, device, mmap, options, return_header, is_no_image)
    except Exception as exc:
        if isinstance(path, str):
            _explain(path, hdu, options, exc)
        raise


def _explain(path: str, hdu: Any, options: ReadOptions, exc: Exception) -> None:
    """Raise what says more about a failed read, if there is such an error."""
    mode = str(options.mode or "auto").strip().lower()
    expect = mode if mode in ("image", "table") else None
    raise_lookup_failure(path, hdu, exc, expect=expect)
    columns = options.columns
    if columns and not isinstance(exc, UnknownColumnError):
        unknown = unknown_columns_error(path, hdu, columns)
        if unknown is not None:
            raise unknown from exc


def _read(
    path: Any,
    hdu: Any,
    device: str,
    mmap: bool | str,
    options: ReadOptions,
    return_header: bool,
    is_no_image: bool,
) -> Any:
    if options.use_cache is not None:
        if not isinstance(options.use_cache, bool):
            raise ValueError("use_cache must be bool when provided")
        options = copy.copy(options)
        if not options.use_cache:
            options.cache_capacity = 0
        elif options.cache_capacity <= 0:
            options.cache_capacity = 10
    device = str(device)

    if not path:
        raise ValueError("Path must be a non-empty string")
    if isinstance(path, (list, tuple)):
        if any(not isinstance(item, str) or not item for item in path):
            raise ValueError("Path must be a string or list of strings")
        for item in path:
            guard_fits_path(item)
        return _read_files(path, hdu, device, mmap, options, return_header)
    if not isinstance(path, str):
        raise ValueError("Path must be a string or list of strings")
    # A file: URL becomes the local file it names.
    path = guard_fits_path(path)
    _reject_negative_hdu(path, hdu)
    if is_remote_read_url(path):
        # Only the headers and the bytes of the HDU (or of the rows) are
        # fetched, and the read below is local.
        from .remote_partial import TooLarge, localize_read, read_fetched

        of_table = _validate(hdu, device, mmap, options)[1] or _selects_rows(options)

        def read(path: str, hdu: Any) -> Any:
            try:
                return _read_local(
                    path, hdu, device, mmap, options, return_header, is_no_image
                )
            except Exception as exc:
                # The caller has the URL, and what is wrong stands in the local copy.
                _explain(path, hdu, options, exc)
                name_address(exc, path, path_text(path) or path)
                raise

        try:
            return read_fetched(
                lambda: localize_read(
                    path,
                    hdu,
                    columns=options.columns,
                    start_row=options.start_row,
                    num_rows=options.num_rows,
                    mode=options.mode,
                    autodetect_hdu=autodetect_hdu,
                    of_table=of_table,
                ),
                read,
            )
        except TooLarge as large:
            found = large.hdu
        from .._table.read import read_torch

        return read_torch(
            path,
            found,
            options.columns,
            options.start_row,
            options.num_rows,
            device,
            return_header=return_header,
        )
    return _read_local(path, hdu, device, mmap, options, return_header, is_no_image)


def _read_local(
    path: str,
    hdu: Any,
    device: str,
    mmap: bool | str,
    options: ReadOptions,
    return_header: bool,
    is_no_image: bool,
) -> Any:
    """Read one or several HDUs of a local file."""
    force_image, force_table = _validate(hdu, device, mmap, options)
    if isinstance(hdu, (list, tuple)):
        return _read_hdus(path, hdu, device, mmap, options, return_header, force_table)

    is_plain_image = not (return_header or force_table or _selects_rows(options))
    if is_no_image:
        is_plain_image = False
    if is_plain_image and not (force_image and is_auto(hdu)):
        image = _read_image(path, hdu, options, force_image)
        if image is not None:
            return image if device == "cpu" else to_device(image, device)
    if (
        force_table
        and not return_header
        and isinstance(hdu, int)
        and options.cache_capacity <= 0
    ):
        from .._table.read import _window_of
        from .._table.rows import open_table

        window = _window_of(options.start_row, options.num_rows)
        return open_table(path, hdu).tensors(options.columns, *window, device=device)
    return _read_hdu(
        path, hdu, device, mmap, options, return_header, force_image, force_table
    )


def _read_files(
    paths: list[str] | tuple[str, ...],
    hdu: Any,
    device: str,
    mmap: bool | str,
    options: ReadOptions,
    return_header: bool,
) -> list[Any]:
    """The same HDU of many files, or with ``hdu=None`` the one of each with data."""
    _reject_negative_hdu(paths[0], hdu)
    _, force_table = _validate(hdu, device, mmap, options)
    of_each = None if is_auto(hdu) else hdu
    if isinstance(of_each, (list, tuple)):
        raise ValueError(
            f"many files are read with one HDU, and not with several: hdu={of_each!r}"
        )

    is_plain = _is_plain(options, force_table) and not return_header
    if is_plain and all(map(names_no_hdu, paths)):
        try:
            images: list[Any] | None = None
            if device.startswith("cuda"):
                images = _native.bring_images(list(paths), of_each, device)
            if images is None:
                images = _native.read_images(list(paths), of_each)
                if device != "cpu":
                    images = batch_to_device(images, device)
            return images
        except _READ_ERRORS as exc:
            # Not all are images, or one of them cannot be read. Its own read
            # says why.
            _log.debug("reading %d images at once failed: %s", len(paths), exc)
    return [
        read_unified(
            path=path,
            hdu=hdu,
            device=device,
            mmap=mmap,
            options=options,
            return_header=return_header,
        )
        for path in paths
    ]


def _read_hdus(
    path: str,
    hdus: list[Any] | tuple[Any, ...],
    device: str,
    mmap: bool | str,
    options: ReadOptions,
    return_header: bool,
    force_table: bool,
) -> list[Any]:
    """Several HDUs of one version of a file."""
    hdus = [as_hdu(hdu) for hdu in hdus]
    names_images = all(
        type(hdu) in (int, NamedHDU)
        or type(hdu) is str
        and hdu.strip()
        and not is_auto(hdu)
        for hdu in hdus
    )
    if names_images and not return_header and _is_plain(options, force_table):
        try:
            images: list[Any] = _native.read_hdus(path, hdus)
            return images if device == "cpu" else batch_to_device(images, device)
        except _READ_ERRORS as exc:
            # E.g. a table among them.
            _log.debug("reading the images of %r at once failed: %s", path, exc)

    def read(file: Any, item: Any) -> Any:
        if isinstance(item, (list, tuple)):
            return [read(file, one) for one in item]
        _reject_negative_hdu(path, item)
        try:
            force = _validate(item, device, mmap, options)
            return _read_hdu(
                path, item, device, mmap, options, return_header, *force, file
            )
        except Exception as exc:
            _explain(path, item, options, exc)
            raise

    def read_all() -> list[Any]:
        try:
            file = _native.FitsFile(path)
        except OSError:
            raise
        except Exception as exc:
            raise _failed(path, exc) from exc
        # Whatever the path leads to later, all of them come from the open file.
        with file, Watch(path, file.version):
            return [read(file, item) for item in hdus]

    return until_same(path, read_all)


def _as_half(image: Tensor, options: ReadOptions) -> Tensor:
    if options.fp16:
        return image.to(torch.float16)
    return image.to(torch.bfloat16) if options.bf16 else image


def _read_image(
    path: str, hdu: Any, options: ReadOptions, force_image: bool
) -> Tensor | None:
    """The pixels in host memory, or None if there is something else in the HDU."""
    read = _native.read_image if force_image else _native.read_if_image
    image = read(path, hdu, raw=options.raw_scale)
    if image is None:
        return None
    count_plain_read()
    return _as_half(image, options)


def count_plain_read() -> None:
    with cache_lock:
        cache_stats["total_requests"] += 1
        cache_stats["misses"] += 1


def _read_hdu(
    path: str,
    hdu: int | str,
    device: str,
    mmap: bool | str,
    options: ReadOptions,
    return_header: bool,
    force_image: bool,
    force_table: bool,
    file: Any = None,
) -> Any:
    """One HDU, with its header if somebody wants it, or from the read cache.

    ``file`` is the open file, for somebody who reads more than one HDU of it."""
    # The mode is part of the cache key: mode='image' must not be answered with
    # the table that a read in auto mode stored.
    hit, cached, key = check_read_cache(
        path=path,
        hdu=hdu,
        device=device,
        fp16=options.fp16,
        bf16=options.bf16,
        columns=options.columns,
        start_row=options.start_row,
        num_rows=options.num_rows,
        return_header=return_header,
        cache_capacity=options.cache_capacity,
        mmap=mmap,
        raw_scale=options.raw_scale,
        mode="image" if force_image else "table" if force_table else "auto",
        version=file.version() if file is not None else None,
    )
    if hit:
        return cached
    if options.start_row < 1:
        raise ValueError("start_row must be >= 1 (FITS uses 1-based indexing)")
    if options.num_rows < -1:
        raise ValueError("num_rows must be >= 0, or -1 for all rows")

    wanted = options, device, return_header, force_image, force_table
    try:
        if file is not None:
            data, header, version = _read_open(file, path, hdu, *wanted)
        else:

            def read() -> tuple[Any, Any, Any]:
                with _native.FitsFile(path) as file, Watch(path, file.version):
                    return _read_open(file, path, hdu, *wanted)

            data, header, version = until_same(path, read)
    except (OSError, HDUNotFoundError, HDUTypeError, Changed):
        raise
    except Exception as exc:
        raise _failed(path, exc) from exc
    if version is None:
        return (data, header) if return_header else data

    # Rows of different lengths are a tensor each, and copying those takes longer than
    # reading them.
    if not (isinstance(data, dict) and any(type(x) is list for x in data.values())):
        store_cached_read(key, (data, header, version), options.cache_capacity)
    if isinstance(data, dict):
        data = move_table_columns(data, device)
    elif device != "cpu":
        data = to_device(data, device)
    return (data, header) if return_header else data


def _read_open(
    file: Any,
    path: str,
    hdu: int | str,
    options: ReadOptions,
    device: str,
    return_header: bool,
    force_image: bool,
    force_table: bool,
) -> tuple[Any, Any, Any]:
    """What an HDU of an open file has, its header if somebody wants it, and the version
    of the file. It is None for random groups, which are on the device already and stay
    out of the cache."""
    number = _number_in(file, path, hdu, force_table or _selects_rows(options))
    kind = file.hdu_type(number)
    if kind == "RANDOM_GROUPS" and not force_table:
        groups, header = _read_random_groups(path, device, options)
        require_open(path, file.version())
        return groups, header, None
    version = file.version() or path_version(path)
    header = None
    data: Any
    if force_table or kind in ("ASCII_TABLE", "BINARY_TABLE") and not force_image:
        table, data = _read_rows(file, path, number, options)
        if return_header:
            header = table.header()
        return data, header, version
    data = _as_half(file.read_image(number, raw=options.raw_scale), options)
    if return_header:
        header = file.header(number, Header, Card)
    return data, header, version


def _failed(path: str, exc: Exception) -> RuntimeError:
    """The documented error of a failed read."""
    return RuntimeError(f"Failed to read FITS file '{path_text(path)}': {exc}")


def _number_in(
    file: Any, path: str, hdu: int | str | None, is_table: bool = False
) -> int:
    if is_auto(hdu) and is_table:
        table = file.first_table()
        if table is None:
            raise HDUTypeError.without_tables(path)
        return cast(int, table)
    if is_auto(hdu):
        # No HDU with data is no error: the first one says so.
        return file.first_with_data() or 0
    if not isinstance(hdu, str):
        return cast(int, hdu)
    try:
        return int(file.find(hdu))
    except RuntimeError as exc:
        raise HDUNotFoundError.for_request(path, hdu, file.num_hdus()) from exc


def _read_rows(
    file: Any, path: str, hdu: int, options: ReadOptions
) -> tuple[OpenTable, dict[str, Any]]:
    """A table, and its columns as tensors."""
    from .._table.read import _window_of
    from .._table.rows import OpenTable

    try:
        table = OpenTable(file.table(hdu), path)
        window = _window_of(options.start_row, options.num_rows)
        return table, table.tensors(options.columns, *window)
    except TruncatedFITSError:
        raise
    except (RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Failed to read table extension: {exc}") from exc


def _read_random_groups(path: str, device: str, options: ReadOptions) -> Any:
    """A random-groups primary HDU as ``RandomGroups``, and its header."""
    from .._hdu.groups import read_random_groups
    from ..io import read_header

    if _selects_rows(options):
        raise ValueError(
            f"{path}: HDU 0 holds random groups; columns=, start_row= and "
            "num_rows= do not apply to it"
        )
    header = read_header(path, 0)
    return read_random_groups(path, header, device=device), header
