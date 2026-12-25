"""Fallback read paths for the unified FITS read dispatcher.

Extracted from ``_read_pipeline.py`` as part of the A2 strategy refactor (0.6.0).
These are the slow-but-reliable paths used when fast-path conditions are not met.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import torch

from .._errors import HDUNotFoundError, path_text
from ..hdu import Header
from .device import move_table_columns, to_device, validate_device
from ._read_pipeline import (
    _coerce_bit_table_columns,
    _coerce_unsigned_table_columns,
)
from .caches import (
    get_cached_handle,
    handle_version,
    UNSET_SIGNATURE,
    path_signature,
    path_version,
    set_cached_hdu_type,
    store_cached_read,
)

_log = logging.getLogger(__name__)


def _read_random_groups(
    path: str,
    *,
    device: str,
    return_header: bool,
    columns: Any,
    start_row: int,
    num_rows: int,
) -> Any:
    """A random-groups primary HDU as ``RandomGroups``."""
    from .._hdu.groups import read_random_groups
    from ..io import read_header as read_header_api

    if columns is not None or start_row != 1 or num_rows != -1:
        raise ValueError(
            f"{path}: HDU 0 holds random groups; columns=, start_row= and "
            "num_rows= do not apply to it"
        )
    header = read_header_api(path, 0)
    validate_device(device)
    groups = read_random_groups(path, header, device=device)
    return (groups, header) if return_header else groups


def read_fallback(
    *,
    cpp_module: Any,
    path: str,
    hdu: Any,
    device: str,
    mmap: bool | str,
    fp16: bool,
    bf16: bool,
    cache_capacity: int,
    fast_header: bool,
    return_header: bool,
    force_image: bool,
    force_table: bool,
    hdu_type_hint: Any,
    columns: Any,
    start_row: int,
    num_rows: int,
    read_check_cache: Callable[..., tuple[bool, Any, Any]],
    read_header: Callable[[Any, int, bool], Any],
    raw_scale: bool = False,
) -> Any:
    """Generic fallback read path for image/table HDUs."""
    # The mode is part of the cache key: an explicit mode='image'/'table'
    # must not be answered with an entry an auto-mode read stored (a table
    # dict for mode='image'), but repeated explicit-mode reads still hit.
    hit, cached_res, cache_key = read_check_cache(
        path,
        hdu,
        device,
        fp16,
        bf16,
        columns,
        start_row,
        num_rows,
        return_header,
        cache_capacity,
        mmap,
        raw_scale,
        "image" if force_image else "table" if force_table else "auto",
    )
    if hit:
        return cached_res

    if isinstance(hdu, int) and hdu < 0:
        raise ValueError("HDU index must be non-negative")
    if start_row < 1:
        raise ValueError("start_row must be >= 1 (FITS uses 1-based indexing)")
    if num_rows < -1:
        raise ValueError("num_rows must be >= 0, or -1 for all rows")
    validate_device(device)

    # File identity *before* reading: the HDU-type hints cached below are
    # keyed on it, so a rewrite landing mid-read invalidates rather than gets
    # pinned.
    signature = path_signature(path)
    version_before = path_version(path)
    try:
        file_handle, cached_handle = get_cached_handle(path)
        try:
            # The data cache is keyed on the version of the file this handle
            # actually reads (its descriptor), not on a stat taken around it:
            # a result read from a rewritten file must never be stored under
            # the rewrite's identity unless it came from the rewrite.
            cache_version = handle_version(cpp_module, file_handle, version_before)
            if isinstance(hdu, str):
                hdu_num = None
                try:
                    # Resolve the EXTNAME on the handle that reads the data,
                    # so the index belongs to the same file (a path-level
                    # answer may describe the file before an in-place
                    # rewrite inside the native validation window).
                    hdu_num = int(
                        cpp_module.resolve_hdu_name_on_handle(file_handle, hdu)
                    )
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    _log.debug(
                        "resolve_hdu_name_on_handle(%r, %r) failed: %s",
                        path,
                        hdu,
                        exc,
                    )
                    hdu_num = None

                num_hdus = None
                if hdu_num is None:
                    num_hdus = cpp_module.get_num_hdus(file_handle)
                    wanted = hdu.strip().upper()
                    for i in range(num_hdus):
                        try:
                            # read_header returns (key, value, comment) cards.
                            cards = cpp_module.read_header(file_handle, i)
                        except (RuntimeError, TypeError, ValueError):
                            continue
                        extname = next(
                            (
                                str(c[1])
                                for c in cards
                                if str(c[0]).upper() == "EXTNAME"
                            ),
                            None,
                        )
                        if (
                            extname is not None
                            and extname.strip(" '").upper() == wanted
                        ):
                            hdu_num = i
                            break

                if hdu_num is None:
                    raise HDUNotFoundError.for_request(path, hdu, num_hdus)
            else:
                hdu_num = hdu

            header = None
            header_data = None
            hdu_type = hdu_type_hint if isinstance(hdu_num, int) else None
            if isinstance(hdu_num, int) and hdu_type is None:
                try:
                    hdu_type = cpp_module.get_hdu_type(file_handle, hdu_num)
                    set_cached_hdu_type(path, hdu_num, hdu_type, signature)
                except (RuntimeError, TypeError, ValueError):
                    hdu_type = None

            if hdu_type == "RANDOM_GROUPS" and not force_table:
                return _read_random_groups(
                    path,
                    device=device,
                    return_header=return_header,
                    columns=columns,
                    start_row=start_row,
                    num_rows=num_rows,
                )

            is_table_hdu = force_table or (hdu_type in {"ASCII_TABLE", "BINARY_TABLE"})
            if force_image:
                is_table_hdu = False

            if not is_table_hdu:
                try:
                    return read_fallback_image(
                        file_handle=file_handle,
                        path=path,
                        hdu_num=hdu_num,
                        device=device,
                        fp16=fp16,
                        bf16=bf16,
                        cache_capacity=cache_capacity,
                        fast_header=fast_header,
                        return_header=return_header,
                        cache_key=cache_key,
                        use_cache=cache_capacity > 0,
                        read_header=read_header,
                        raw_scale=raw_scale,
                        signature=signature,
                        cache_version=cache_version,
                    )
                except (RuntimeError, TypeError):
                    if force_image:
                        raise
                    if isinstance(hdu_num, int):
                        try:
                            hdu_type = cpp_module.get_hdu_type(file_handle, hdu_num)
                            set_cached_hdu_type(path, hdu_num, hdu_type, signature)
                        except (RuntimeError, TypeError, ValueError):
                            hdu_type = None
                    is_table_hdu = force_table or (
                        hdu_type in {"ASCII_TABLE", "BINARY_TABLE"}
                    )
                    if not is_table_hdu:
                        raise

            try:
                return read_fallback_table(
                    cpp_module=cpp_module,
                    file_handle=file_handle,
                    path=path,
                    hdu_num=hdu_num,
                    device=device,
                    mmap=mmap,
                    cache_capacity=cache_capacity,
                    fast_header=fast_header,
                    return_header=return_header,
                    cache_key=cache_key,
                    use_cache=cache_capacity > 0,
                    columns=columns,
                    start_row=start_row,
                    num_rows=num_rows,
                    header_data=header_data,
                    header=header,
                    read_header=read_header,
                    signature=signature,
                    cache_version=cache_version,
                )
            except (RuntimeError, TypeError, ValueError) as exc:
                raise RuntimeError(f"Failed to read table extension: {exc}") from exc

        finally:
            if not cached_handle:
                try:
                    file_handle.close()
                except (OSError, ValueError, RuntimeError):
                    # Cleanup only: never mask the in-flight error.
                    pass

    except (OSError, HDUNotFoundError):
        # IO and lookup errors surface typed; wrapping them in RuntimeError
        # would hide FileNotFoundError/PermissionError from callers.
        raise
    except Exception as exc:
        # Translation boundary: the documented RuntimeError for a failed read.
        raise RuntimeError(
            f"Failed to read FITS file '{path_text(path)}': {exc}"
        ) from exc


def read_fallback_image(
    *,
    file_handle: Any,
    path: str,
    hdu_num: Any,
    device: str,
    fp16: bool,
    bf16: bool,
    cache_capacity: int,
    fast_header: bool,
    return_header: bool,
    cache_key: Any,
    use_cache: bool,
    read_header: Callable[[Any, int, bool], Any],
    raw_scale: bool = False,
    signature: Any = UNSET_SIGNATURE,
    cache_version: Any = UNSET_SIGNATURE,
) -> Any:
    """Read an image HDU in the generic fallback path."""
    if signature is UNSET_SIGNATURE:
        signature = path_signature(path)
    if cache_version is UNSET_SIGNATURE:
        cache_version = path_version(path)
    header = None
    header_data = None
    # The header is consumed only when the caller asked for it (cache keys
    # include return_header, so discarding it here loses nothing): skip the
    # read+parse otherwise.
    if return_header and isinstance(hdu_num, int) and not (fp16 or bf16):
        try:
            header_data = read_header(file_handle, hdu_num, fast_header)
            header = Header(header_data)
        except (RuntimeError, TypeError, ValueError):
            header = None
    data = file_handle.read_tensor(hdu_num, raw=raw_scale)

    if fp16:
        data = data.to(torch.float16)
    elif bf16:
        data = data.to(torch.bfloat16)

    # The cache keeps the host tensor as read: copying the device result
    # back with .cpu() cost a synchronizing device-to-host transfer per read
    # (P11). The table path below already caches before its device move.
    host_data = data
    if str(device) != "cpu":
        data = to_device(data, device)

    if return_header:
        if header is None:
            header_data = read_header(file_handle, hdu_num, fast_header)
            header = Header(header_data)

    if use_cache and cache_key is not None:
        store_cached_read(cache_key, (host_data, header, cache_version), cache_capacity)

    if isinstance(hdu_num, int):
        set_cached_hdu_type(path, hdu_num, "IMAGE", signature)
    return (data, header) if return_header else data


def read_fallback_table(
    *,
    cpp_module: Any,
    file_handle: Any,
    path: str,
    hdu_num: Any,
    device: str,
    mmap: bool | str,
    cache_capacity: int,
    fast_header: bool,
    return_header: bool,
    cache_key: Any,
    use_cache: bool,
    columns: Any,
    start_row: int,
    num_rows: int,
    header_data: Any,
    header: Any,
    read_header: Callable[[Any, int, bool], Any],
    signature: Any = UNSET_SIGNATURE,
    cache_version: Any = UNSET_SIGNATURE,
) -> Any:
    """Read a table HDU in the generic fallback path."""
    if signature is UNSET_SIGNATURE:
        signature = path_signature(path)
    if cache_version is UNSET_SIGNATURE:
        cache_version = path_version(path)
    if (return_header or isinstance(hdu_num, str)) and header_data is None:
        header_data = read_header(file_handle, hdu_num, fast_header)
        header = Header(header_data)

    col_list = columns if columns else []
    args = (hdu_num, col_list, start_row, num_rows, bool(mmap))
    try:
        table_data = cpp_module.read_fits_table_rows_from_handle(file_handle, *args)
    except (RuntimeError, TypeError, ValueError):
        # The file may have been replaced since the handle was opened. If not,
        # this raises the same error.
        table_data = cpp_module.read_fits_table_rows(path, *args)
    # C++ already applies BIT→bool and unsigned TZERO offsets. Skip the extra
    # header round-trip unless the caller asked for the header.
    if return_header:
        if header is None:
            try:
                header = Header(read_header(file_handle, hdu_num, fast_header))
            except (RuntimeError, TypeError, ValueError):
                header = None
        table_data = _coerce_bit_table_columns(table_data, header)
        table_data = _coerce_unsigned_table_columns(table_data, header)
    elif header is not None:
        table_data = _coerce_bit_table_columns(table_data, header)
        table_data = _coerce_unsigned_table_columns(table_data, header)

    # Reader-boundary normalization: FITS scalar columns surface as (N, 1);
    # hand every consumer (and the cache) rank-1 columns instead.
    from .table_api import _squeeze_scalar_columns

    table_data = _squeeze_scalar_columns(table_data)

    if use_cache and cache_key is not None:
        store_cached_read(
            cache_key,
            (table_data, header, cache_version),
            cache_capacity,
        )

    table_data = move_table_columns(table_data, device)

    if isinstance(hdu_num, int):
        set_cached_hdu_type(path, hdu_num, "BINARY_TABLE", signature)
    return (table_data, header) if return_header else table_data
