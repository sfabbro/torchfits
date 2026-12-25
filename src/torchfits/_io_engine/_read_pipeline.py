"""What :func:`torchfits.read` does for everything but a plain image."""

from __future__ import annotations

import copy
import logging
from typing import Any

import torch
from bolide import _native
from torch import Tensor

from .._errors import HDUNotFoundError, UnknownColumnError, path_text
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
from .hdu_api import autodetect_hdu, header_with_comments
from .options import ReadOptions
from .paths import coerce_fits_path, guard_fits_path, is_remote_read_url

_log = logging.getLogger(__name__)
_READ_ERRORS = (RuntimeError, OSError, ValueError)


def _is_auto(hdu: Any) -> bool:
    return hdu is None or (isinstance(hdu, str) and hdu.strip().lower() == "auto")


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
) -> Any:
    """Read whatever ``path`` and ``hdu`` name.

    A failed read of one file is looked at once more: a missing local file
    raises ``FileNotFoundError`` and an absent HDU ``HDUNotFoundError``.
    """
    try:
        return _read(path, hdu, device, mmap, options, return_header)
    except Exception as exc:
        path = coerce_fits_path(path)
        if isinstance(path, str):
            mode = str(options.mode or "auto").strip().lower()
            expect = mode if mode in ("image", "table") else None
            raise_lookup_failure(path, hdu, exc, expect=expect)
            columns = options.columns
            if columns and not isinstance(exc, UnknownColumnError):
                unknown = unknown_columns_error(path, hdu, columns)
                if unknown is not None:
                    raise unknown from exc
        raise


def _read(
    path: Any,
    hdu: Any,
    device: str,
    mmap: bool | str,
    options: ReadOptions,
    return_header: bool,
) -> Any:
    options = copy.copy(options)
    if options.use_cache is not None and not isinstance(options.use_cache, bool):
        raise ValueError("use_cache must be bool when provided")
    if options.use_cache is False:
        options.cache_capacity = 0
    elif options.use_cache and options.cache_capacity <= 0:
        options.cache_capacity = 10
    device = str(device)

    path = coerce_fits_path(path)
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
    force_image, force_table = _validate(hdu, device, mmap, options)

    if is_remote_read_url(path):
        # Only the headers and the bytes of the HDU (or of the rows) are
        # fetched, and the read below is local.
        from .remote_partial import localize_read

        path, hdu = localize_read(
            path,
            hdu,
            columns=options.columns,
            start_row=options.start_row,
            num_rows=options.num_rows,
            mode=options.mode,
            autodetect_hdu=autodetect_hdu,
        )
    if _is_auto(hdu):
        hdu = autodetect_hdu(path)
    if isinstance(hdu, (list, tuple)):
        return _read_hdus(path, hdu, device, mmap, options, return_header, force_table)

    if not (return_header or force_table or _selects_rows(options)):
        image = _read_image(path, hdu, options, force_image)
        if image is not None:
            return image if device == "cpu" else to_device(image, device)
    if not force_image:
        # A tile-compressed table (ZTABLE) reads from a decoded copy holding
        # the requested rows and columns.
        from .._table import ztable

        path, hdu = ztable.localize(
            path,
            hdu,
            columns=options.columns,
            start_row=options.start_row,
            num_rows=options.num_rows,
        )
    if (
        force_table
        and not return_header
        and isinstance(hdu, int)
        and options.cache_capacity <= 0
    ):
        from .table_api import _thin_read_table_torch

        return _thin_read_table_torch(
            path,
            hdu=hdu,
            columns=options.columns,
            start_row=options.start_row,
            num_rows=options.num_rows,
            device=device,
            mmap=mmap,
        )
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
    is_local = not any(is_remote_read_url(path) for path in paths)
    of_all = hdu
    if _is_auto(hdu):
        # In one go only if every file has its data in the same HDU.
        picks = {autodetect_hdu(path) for path in paths} if is_local else set()
        of_all = picks.pop() if len(picks) == 1 else None
    elif not isinstance(hdu, int):
        raise ValueError("Batch read requires a single integer HDU")

    is_plain = _is_plain(options, force_table) and not return_header
    if is_local and of_all is not None and is_plain:
        try:
            images: list[Any] = _native.read_images(list(paths), of_all)
            return images if device == "cpu" else batch_to_device(images, device)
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
    names_images = all(
        type(hdu) is int or type(hdu) is str and hdu.strip() and not _is_auto(hdu)
        for hdu in hdus
    )
    if names_images and not return_header and _is_plain(options, force_table):
        try:
            images: list[Any] = _native.read_hdus(path, list(hdus))
            return images if device == "cpu" else batch_to_device(images, device)
        except _READ_ERRORS as exc:
            # E.g. a table among them.
            _log.debug("reading the images of %r at once failed: %s", path, exc)
    # Again when another program replaces the file meanwhile, but not for ever:
    # one that writes to it all the time would hold this up.
    for _ in range(3):
        version = path_version(path)
        result = [
            read_unified(
                path=path,
                hdu=hdu,
                device=device,
                mmap=mmap,
                options=options,
                return_header=return_header,
            )
            for hdu in hdus
        ]
        if not isinstance(version, tuple) or version == path_version(path):
            break
    return result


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
) -> Any:
    """One HDU, with its header if somebody wants it, or from the read cache."""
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
    )
    if hit:
        return cached
    if options.start_row < 1:
        raise ValueError("start_row must be >= 1 (FITS uses 1-based indexing)")
    if options.num_rows < -1:
        raise ValueError("num_rows must be >= 0, or -1 for all rows")

    try:
        with _native.FitsFile(path) as file:
            # The pixels, the header and what the cache keeps belong to the
            # version of the file that is open.
            version = file.version() or path_version(path)
            number = _number_in(file, path, hdu)
            kind = file.hdu_type(number)
            if kind == "RANDOM_GROUPS" and not force_table:
                return _read_random_groups(path, device, options, return_header)
            is_table = kind in ("ASCII_TABLE", "BINARY_TABLE") and not force_image
            if is_table or force_table:
                data, version = _read_rows(file, path, number, mmap, options, version)
            else:
                data = file.read_image(number, raw=options.raw_scale)
                data = _as_half(data, options)
            header = None
            if return_header:
                header = header_with_comments(file.header_text(number))
    except (OSError, HDUNotFoundError):
        raise
    except Exception as exc:
        # The documented RuntimeError for a failed read.
        raise RuntimeError(
            f"Failed to read FITS file '{path_text(path)}': {exc}"
        ) from exc

    if options.cache_capacity > 0 and key is not None:
        store_cached_read(key, (data, header, version), options.cache_capacity)
    if isinstance(data, dict):
        data = move_table_columns(data, device)
    elif device != "cpu":
        data = to_device(data, device)
    return (data, header) if return_header else data


def _number_in(file: Any, path: str, hdu: int | str) -> int:
    if not isinstance(hdu, str):
        return hdu
    try:
        return int(file.find(hdu))
    except RuntimeError as exc:
        raise HDUNotFoundError.for_request(path, hdu, file.num_hdus()) from exc


def _read_rows(
    file: Any, path: str, hdu: int, mmap: bool | str, options: ReadOptions, version: Any
) -> tuple[dict[str, Any], Any]:
    """Columns as tensors, and the version of the file that they come from."""
    import torchfits._C as cpp

    from .table_api import _squeeze_scalar_columns

    try:
        for _ in range(3):
            data = cpp.read_fits_table_rows(
                path,
                hdu,
                options.columns or [],
                options.start_row,
                options.num_rows,
                bool(mmap),
            )
            now = path_version(path)
            if now == version or not isinstance(now, tuple):
                break
            version = now
    except (RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Failed to read table extension: {exc}") from exc
    return _squeeze_scalar_columns(data), version


def _read_random_groups(
    path: str, device: str, options: ReadOptions, return_header: bool
) -> Any:
    """A random-groups primary HDU as ``RandomGroups``."""
    from .._hdu.groups import read_random_groups
    from ..io import read_header

    if _selects_rows(options):
        raise ValueError(
            f"{path}: HDU 0 holds random groups; columns=, start_row= and "
            "num_rows= do not apply to it"
        )
    header = read_header(path, 0)
    groups = read_random_groups(path, header, device=device)
    return (groups, header) if return_header else groups
