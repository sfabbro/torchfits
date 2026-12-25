"""Private read dispatch helpers for root FITS I/O."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import fields
from typing import Any, cast

import torch
from torch import Tensor

from ..fits_schema import bit_column_names, unsigned_column_dtypes_from_header
from ..hdu import Header
from .device import to_device, validate_device
from .._errors import UnknownColumnError
from ._hdu_lookup import (
    raise_hdu_index_error,
    raise_lookup_failure,
    unknown_columns_error,
)
from .paths import coerce_fits_path, is_remote_read_url
from .options import ReadOptions
from .caches import (
    cache_stats,
    cache_lock,
    get_cached_hdu_type,
    path_version,
)

_READ_OPTION_FIELD_NAMES: frozenset[str] = frozenset(
    f.name for f in fields(ReadOptions)
)


def _bit_columns_from_header(header: Header | None) -> set[str]:
    if not header:
        return set()
    return bit_column_names(header)


def _unsigned_columns_from_header(header: Header | None) -> dict[str, torch.dtype]:
    if not header:
        return {}
    return unsigned_column_dtypes_from_header(header)


def _coerce_bit_table_columns(table_data: Any, header: Header | None) -> Any:
    if not isinstance(table_data, dict):
        return table_data
    bit_columns = _bit_columns_from_header(header)
    if not bit_columns:
        return table_data
    out = dict(table_data)
    for name in bit_columns:
        value = out.get(name)
        if isinstance(value, torch.Tensor) and value.dtype == torch.uint8:
            out[name] = value.to(dtype=torch.bool)
    return out


def _coerce_unsigned_table_columns(table_data: Any, header: Header | None) -> Any:
    if not isinstance(table_data, dict):
        return table_data
    unsigned_columns = _unsigned_columns_from_header(header)
    if not unsigned_columns:
        return table_data
    out = dict(table_data)
    for name, dtype in unsigned_columns.items():
        value = out.get(name)
        if isinstance(value, torch.Tensor) and (
            value.dtype.is_floating_point
            or value.dtype == torch.int32
            or value.dtype == torch.int64
        ):
            out[name] = value.to(dtype=dtype)
    return out


# ---------------------------------------------------------------------------
# Option parsing and validation (extracted from read_unified — A2 refactor)
# ---------------------------------------------------------------------------


def _parse_read_options(
    options: ReadOptions | None, kwargs: dict[str, Any]
) -> ReadOptions:
    """Merge an explicit ReadOptions with kwargs into a single options object."""
    unknown = sorted(set(kwargs) - _READ_OPTION_FIELD_NAMES)
    if unknown:
        raise TypeError(
            "read() got unexpected keyword argument(s): "
            + ", ".join(repr(k) for k in unknown)
        )
    if options is not None:
        colliding = set(kwargs) & _READ_OPTION_FIELD_NAMES
        if colliding:
            raise TypeError(
                "Pass either options= or individual read kwargs, not both; "
                f"collision on: {sorted(colliding)}"
            )
        opts = copy.copy(options)
    else:
        opts = ReadOptions()
    for field_name in _READ_OPTION_FIELD_NAMES:
        if field_name in kwargs:
            setattr(opts, field_name, kwargs[field_name])
    return opts


def _validate_read_params(
    hdu: Any, device: str, mmap: bool | str, mode: str
) -> tuple[bool, bool]:
    """Validate hdu/device/mmap/mode; return (force_image, force_table).

    Split out of :func:`_validate_single_path_params` because the list-of-paths
    dispatch runs before that function is reached, and so used to apply none of
    these checks: ``read([a, b], mode='bogus')`` returned data where
    ``read(a, mode='bogus')`` raises. Every check here is per-request rather
    than per-path, so a list can and must run them too.
    """
    if isinstance(hdu, int) and hdu < 0:
        raise ValueError("HDU index must be a non-negative integer")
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
    mode = str(mode).strip().lower()
    if mode not in {"auto", "image", "table"}:
        raise ValueError("mode must be 'auto', 'image', or 'table'")
    return mode == "image", mode == "table"


def _validate_single_path_params(
    path: str, hdu: Any, device: str, mmap: bool | str, mode: str
) -> tuple[bool, bool]:
    """Validate path/hdu/device/mmap/mode; return (force_image, force_table)."""
    if not isinstance(path, str):
        raise ValueError("Path must be a string or list of strings")
    _reject_negative_hdu(path, hdu)
    return _validate_read_params(hdu, device, mmap, mode)


def _reject_negative_hdu(path: str, hdu: Any) -> None:
    """A negative index is an HDUNotFoundError naming the file, on every route."""
    if isinstance(hdu, int) and not isinstance(hdu, bool) and hdu < 0:
        raise_hdu_index_error(path, hdu)


# ---------------------------------------------------------------------------
# read_unified — the main unified read dispatcher
# ---------------------------------------------------------------------------


def read_unified(**kwargs: Any) -> Any:
    """Unified root FITS read dispatcher.

    A failed single-path read is re-checked once: a missing local file raises
    ``FileNotFoundError`` and an absent HDU raises ``HDUNotFoundError``
    instead of the CFITSIO-flavoured RuntimeError of whichever strategy ran.
    """
    try:
        return _read_unified(**kwargs)
    except Exception as exc:
        path = coerce_fits_path(kwargs.get("path"))
        if isinstance(path, str):
            # The request's mode/columns: from the keyword dict (io.read) or
            # the parsed ReadOptions (the per-file loop of a list read).
            options = dict(kwargs.get("kwargs") or {})
            parsed = kwargs.get("options")
            for name in ("mode", "columns"):
                if name not in options and parsed is not None:
                    options[name] = getattr(parsed, name, None)
            mode = str(options.get("mode") or "auto").strip().lower()
            expect = mode if mode in ("image", "table") else None
            raise_lookup_failure(path, kwargs.get("hdu"), exc, expect=expect)
            columns = options.get("columns")
            if columns and not isinstance(exc, UnknownColumnError):
                unknown = unknown_columns_error(path, kwargs.get("hdu"), columns)
                if unknown is not None:
                    raise unknown from exc
        raise


def _read_unified(
    *,
    cpp_module: Any,
    path: Any,
    hdu: Any,
    device: str,
    mmap: bool | str,
    options: ReadOptions | None,
    return_header: bool,
    kwargs: dict[str, Any],
    autodetect_hdu: Callable[[str], int],
    batch_to_device: Callable[[list[Tensor], str], list[Tensor]],
    read_check_cache: Callable[..., tuple[bool, Any, Any]],
    read_header: Callable[[Any, int, bool], Any],
    read_exc_types: tuple[type[BaseException], ...],
    logger: Any,
    plan_sink: list[bool] | None = None,
) -> Any:
    """Unified root FITS read dispatcher implementation (see read_unified).

    *plan_sink*, when given, receives ``True`` if the read was served by the
    plain CPU image fast path (or, for a list of HDU indices, by the native
    multi-HDU read), so the caller can replay the same native call for
    repeated reads of the file (see ``io.read``).
    """
    # --- parse options ---
    opts = _parse_read_options(options, kwargs)
    device = str(device)

    if opts.use_cache is not None and not isinstance(opts.use_cache, bool):
        raise ValueError("use_cache must be bool when provided")
    if opts.use_cache is True:
        if opts.cache_capacity <= 0:
            opts.cache_capacity = 10
    elif opts.use_cache is False:
        opts.cache_capacity = 0

    fp16 = opts.fp16
    bf16 = opts.bf16
    raw_scale = opts.raw_scale
    scale_on_device = opts.scale_on_device
    columns = opts.columns
    start_row = opts.start_row
    num_rows = opts.num_rows
    cache_capacity = opts.cache_capacity
    fast_header = opts.fast_header
    mode = opts.mode

    # --- validate ---
    # Accept os.PathLike here rather than rejecting it: the write side already
    # normalizes with os.fspath, and a `for p in root.glob('*.fits')` loop is
    # the common caller.
    path = coerce_fits_path(path)
    if not path:
        raise ValueError("Path must be a non-empty string")

    from .paths import guard_fits_path

    if isinstance(path, (list, tuple)):
        if any(not isinstance(item_path, str) or not item_path for item_path in path):
            raise ValueError("Path must be a string or list of strings")
        for item_path in path:
            guard_fits_path(item_path)
        return _read_batch_paths(
            cpp_module=cpp_module,
            path=path,
            hdu=hdu,
            device=device,
            mmap=mmap,
            options=opts,
            return_header=return_header,
            autodetect_hdu=autodetect_hdu,
            batch_to_device=batch_to_device,
            read_check_cache=read_check_cache,
            read_header=read_header,
            read_exc_types=read_exc_types,
            logger=logger,
        )

    if not isinstance(path, str):
        raise ValueError("Path must be a string or list of strings")
    # A file: URL becomes the local file it names: Python-side readers
    # (random groups, the existence checks) open the path, not the URL.
    path = guard_fits_path(path)

    # Fixed: pass hdu then device (matches function signature order)
    force_image, force_table = _validate_single_path_params(
        path, hdu, device, mmap, mode
    )
    if force_image and (columns is not None or start_row != 1 or num_rows != -1):
        raise ValueError("mode='image' does not support table row/column options")

    if is_remote_read_url(path):
        # Partial remote read: only the headers and the requested HDU's
        # bytes (or table rows) are fetched; the read below is local.
        from .remote_partial import localize_read

        path, hdu = localize_read(
            path,
            hdu,
            columns=columns,
            start_row=start_row,
            num_rows=num_rows,
            mode=mode,
            autodetect_hdu=autodetect_hdu,
        )

    # --- resolve HDU ---
    if hdu is None or (isinstance(hdu, str) and hdu.strip().lower() == "auto"):
        hdu = autodetect_hdu(path)

    hdu_type_hint = get_cached_hdu_type(path, hdu) if isinstance(hdu, int) else None
    if (
        not force_image
        and isinstance(hdu, (int, str))
        and hdu_type_hint in (None, "BINARY_TABLE")
    ):
        # A tile-compressed table (ZTABLE) reads from a decoded copy holding
        # the requested rows and columns (torchfits._table.ztable).
        from .._table import ztable

        local, hdu = ztable.localize(
            path, hdu, columns=columns, start_row=start_row, num_rows=num_rows
        )
        if local is not path:
            path = local
            hdu_type_hint = get_cached_hdu_type(path, hdu)
    # An explicit mode='image' wins over a cached table type.
    is_cached_table_hdu = force_table or (
        not force_image and hdu_type_hint in {"ASCII_TABLE", "BINARY_TABLE"}
    )

    # --- batch HDUs ---
    if (
        isinstance(hdu, (list, tuple))
        and not return_header
        and columns is None
        and start_row == 1
        and num_rows == -1
    ):
        return _read_batch_hdus(
            cpp_module=cpp_module,
            path=path,
            hdu=hdu,
            mode=mode,
            device=device,
            mmap=mmap,
            fp16=fp16,
            bf16=bf16,
            raw_scale=raw_scale,
            scale_on_device=scale_on_device,
            columns=columns,
            start_row=start_row,
            num_rows=num_rows,
            cache_capacity=cache_capacity,
            fast_header=fast_header,
            return_header=return_header,
            batch_to_device=batch_to_device,
            autodetect_hdu=autodetect_hdu,
            read_check_cache=read_check_cache,
            read_header=read_header,
            read_exc_types=read_exc_types,
            logger=logger,
            plan_sink=plan_sink,
        )

    if (
        force_table
        and not return_header
        and isinstance(hdu, int)
        and cache_capacity <= 0
    ):
        from .table_api import _thin_read_table_torch

        return _thin_read_table_torch(
            path,
            hdu=hdu,
            columns=columns,
            start_row=start_row,
            num_rows=num_rows,
            device=device,
            mmap=mmap,
        )

    # --- strategy 1: one native read of the whole image ---
    if (
        not return_header
        and isinstance(hdu, int)
        and columns is None
        and start_row == 1
        and num_rows == -1
        and not is_cached_table_hdu
        # The fallback has the reader of random groups.
        and hdu_type_hint != "RANDOM_GROUPS"
    ):
        result = _read_whole_image(
            cpp_module=cpp_module,
            path=path,
            hdu=hdu,
            fp16=fp16,
            bf16=bf16,
            raw_scale=raw_scale,
            force_image=force_image,
            read_exc_types=read_exc_types,
            logger=logger,
        )
        if result is not None:
            if plan_sink is not None:
                plan_sink.append(True)
            return result if device == "cpu" else to_device(result, device)

    # --- strategy 2: full fallback ---
    from ._read_pipeline_fallback import read_fallback

    return read_fallback(
        cpp_module=cpp_module,
        path=path,
        hdu=hdu,
        device=device,
        mmap=mmap,
        fp16=fp16,
        bf16=bf16,
        cache_capacity=cache_capacity,
        fast_header=fast_header,
        return_header=return_header,
        force_image=force_image,
        force_table=force_table,
        hdu_type_hint=hdu_type_hint,
        columns=columns,
        start_row=start_row,
        num_rows=num_rows,
        read_check_cache=read_check_cache,
        read_header=read_header,
        raw_scale=raw_scale,
    )


# ---------------------------------------------------------------------------
# Batch dispatch helpers
# ---------------------------------------------------------------------------


def _read_batch_paths(
    *,
    cpp_module: Any,
    path: list[str] | tuple[str, ...],
    hdu: Any,
    device: str,
    mmap: bool | str,
    options: ReadOptions,
    return_header: bool,
    autodetect_hdu: Callable[[str], int],
    batch_to_device: Callable[[list[Tensor], str], list[Tensor]],
    read_check_cache: Callable[..., tuple[bool, Any, Any]],
    read_header: Callable[[Any, int, bool], Any],
    read_exc_types: tuple[type[BaseException], ...],
    logger: Any,
) -> list[Any]:
    """Dispatch a list of FITS paths through batch C++ or recursive reads.

    A batch-path failure always degrades to the per-file loop, which
    attributes the error to a concrete path. There is no ``strict`` knob
    here (unlike :func:`torchfits._io_engine.batch.read_batch`): ``read()``
    takes no such option, and ``_parse_read_options`` rejects unknown
    keywords before this point, so a ``strict`` forwarded through ``kwargs``
    could never be anything but ``False``.

    The list form runs the same per-request validation as a single path, and
    takes the C++ fast path only for a plain whole-image read, so that mode,
    column selection and row windows reach the per-file loop instead of being
    dropped on the floor.
    """
    _reject_negative_hdu(path[0], hdu)
    force_image, force_table = _validate_read_params(hdu, device, mmap, options.mode)
    if force_image and (
        options.columns is not None or options.start_row != 1 or options.num_rows != -1
    ):
        raise ValueError("mode='image' does not support table row/column options")

    hdu_batch = hdu
    if hdu_batch is None or (
        isinstance(hdu_batch, str) and hdu_batch.strip().lower() == "auto"
    ):
        if not path:
            raise ValueError("Batch read requires a non-empty path list")
        # Each file has its own payload HDU: the per-file loop below
        # autodetects it, and the one-call batch read is taken only when
        # every local file picks the same HDU.
        hdu_batch = None
        if not any(is_remote_read_url(item) for item in path):
            picks = {autodetect_hdu(item) for item in path}
            if len(picks) == 1:
                hdu_batch = picks.pop()
    elif not isinstance(hdu_batch, int):
        raise ValueError("Batch read requires a single integer HDU")

    # The batch C++ fast path has no fp16/bf16/raw_scale support; route
    # around it so list inputs honor the same conversion contract as single
    # reads instead of silently returning differently-scaled data.
    #
    # It also has no notion of mode, column selection or a row window. Take it
    # only for a plain whole-image read and let the per-file loop handle
    # everything else, where it applies the full contract.
    plain_image_read = (
        not force_table and not return_header and options == ReadOptions()
    )
    # URLs take the per-file loop: each is then read partially (only its
    # headers and the HDU's bytes) instead of downloaded whole.
    if (
        plain_image_read
        and hdu_batch is not None
        and not any(is_remote_read_url(item) for item in path)
    ):
        try:
            data_list = cpp_module.read_images_batch(list(path), hdu_batch)
            if len(data_list) != len(path):
                # Contract enforcement: never surface a silently shrunken or
                # misaligned batch; per-file reads below attribute
                # any failure to its path.
                raise RuntimeError(
                    f"read_images_batch returned {len(data_list)} of "
                    f"{len(path)} results for {list(path)!r}"
                )
            if device != "cpu":
                data_list = batch_to_device(data_list, device)
            return cast(list[Any], data_list)
        except read_exc_types as exc:
            logger.debug(
                "read_images_batch failed, falling back per file: %s",
                exc,
                exc_info=True,
            )

    data_list = []
    for item_path in path:
        data_list.append(
            read_unified(
                cpp_module=cpp_module,
                path=item_path,
                hdu=hdu,
                device=device,
                mmap=mmap,
                options=options,
                return_header=return_header,
                kwargs={},
                autodetect_hdu=autodetect_hdu,
                batch_to_device=batch_to_device,
                read_check_cache=read_check_cache,
                read_header=read_header,
                read_exc_types=read_exc_types,
                logger=logger,
            )
        )
    return data_list


def _read_batch_hdus(
    *,
    cpp_module: Any,
    path: str,
    hdu: list[int] | tuple[int, ...],
    mode: str,
    device: str,
    mmap: bool | str,
    fp16: bool,
    bf16: bool,
    raw_scale: bool,
    scale_on_device: bool,
    columns: Any,
    start_row: int,
    num_rows: int,
    cache_capacity: int,
    fast_header: bool,
    return_header: bool,
    batch_to_device: Callable[[list[Tensor], str], list[Tensor]],
    autodetect_hdu: Callable[[str], int],
    read_check_cache: Callable[..., tuple[bool, Any, Any]],
    read_header: Callable[[Any, int, bool], Any],
    read_exc_types: tuple[type[BaseException], ...],
    logger: Any,
    plan_sink: list[bool] | None = None,
) -> Any:
    """Dispatch multiple HDUs from one FITS path."""
    # The native batch reads images only, all from one version of the file.
    # Tables, an HDU to detect and mode='table' go through the per-HDU loop,
    # which also honors mode.
    native_ok = (
        not (fp16 or bf16 or raw_scale)
        and str(mode).strip().lower() != "table"
        and all(
            isinstance(h, int)
            and not isinstance(h, bool)
            or isinstance(h, str)
            and h.strip().lower() not in ("", "auto")
            for h in hdu
        )
    )
    if native_ok:
        data = None
        try:
            data = cpp_module.read_hdus_batch(path, list(hdu))
        except read_exc_types as exc:
            # e.g. a table among the HDUs: the per-HDU loop handles it
            # (and raises per HDU for mode='image').
            logger.debug("read_hdus_batch failed (%s); falling back per HDU", exc)
        if data is not None:
            if len(data) != len(hdu):
                # Never pair tensors with the wrong HDUs: fall
                # through to the per-HDU loop, which attributes failures.
                logger.debug(
                    "read_hdus_batch returned %d of %d results; falling back per HDU",
                    len(data),
                    len(hdu),
                )
            else:
                if plan_sink is not None:
                    plan_sink.append(True)
                if device != "cpu":
                    data = batch_to_device(data, device)
                return data
    # Again when another program replaces the file meanwhile, but not for ever:
    # one that writes to it all the time would hold this up.
    for _ in range(3):
        version = path_version(path)
        result = [
            read_unified(
                cpp_module=cpp_module,
                path=path,
                hdu=item_hdu,
                device=device,
                mmap=mmap,
                options=None,
                return_header=return_header,
                kwargs=dict(
                    fp16=fp16,
                    bf16=bf16,
                    raw_scale=raw_scale,
                    scale_on_device=scale_on_device,
                    columns=columns,
                    start_row=start_row,
                    num_rows=num_rows,
                    cache_capacity=cache_capacity,
                    fast_header=fast_header,
                    mode=mode,
                ),
                autodetect_hdu=autodetect_hdu,
                batch_to_device=batch_to_device,
                read_check_cache=read_check_cache,
                read_header=read_header,
                read_exc_types=read_exc_types,
                logger=logger,
            )
            for item_hdu in hdu
        ]
        if not isinstance(version, tuple) or version == path_version(path):
            break
    return result


# ---------------------------------------------------------------------------
# Whole images
# ---------------------------------------------------------------------------


def _read_whole_image(
    *,
    cpp_module: Any,
    path: str,
    hdu: int,
    fp16: bool,
    bf16: bool,
    raw_scale: bool,
    force_image: bool,
    read_exc_types: tuple[type[BaseException], ...],
    logger: Any,
) -> Tensor | None:
    """The image as a tensor in host memory, or None when the fallback has to
    find out what is in the HDU."""
    try:
        data = cast(Tensor, cpp_module.read_full(path, hdu, raw=raw_scale))
    except read_exc_types as exc:
        if force_image:
            raise
        logger.debug(
            "read: no plain image in %r hdu=%s: %s", path, hdu, exc, exc_info=True
        )
        return None
    if fp16:
        data = data.to(torch.float16)
    elif bf16:
        data = data.to(torch.bfloat16)
    with cache_lock:
        cache_stats["total_requests"] += 1
        cache_stats["misses"] += 1
    return data
