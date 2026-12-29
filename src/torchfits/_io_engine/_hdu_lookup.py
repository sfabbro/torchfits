"""Typed HDU-lookup and missing-file errors for every read/edit route.

_native reports a missing file, an unknown EXTNAME and an HDU index past the
end as RuntimeError or OSError with route-specific text. Rather than match that text, the routes call
:func:`raise_lookup_failure` from their ``except`` block: it *re-checks* the
request (the file exists, the index is below the HDU count, the name resolves)
and raises :class:`FileNotFoundError` or :class:`HDUNotFoundError` only when
that check fails. The successful path pays nothing; an unrelated I/O error
(corrupt data, permissions) re-raises unchanged because the probe passes.

Torch-free: only the metadata core is touched, and only on a failure.
"""

from __future__ import annotations

import os
from typing import Any, Callable, NoReturn, TypeVar

from .. import _posix
from torchfits import _native

from .._compression import READABLE, wrapper_of
from .._errors import (
    FITSFileNotFoundError,
    FITSFormatError,
    FITSPermissionError,
    HDUNotFoundError,
    HDUTypeError,
    TruncatedFITSError,
    UnknownColumnError,
    path_text,
)
from .paths import (
    FetchedCopy,
    has_url_scheme,
    is_remote_read_url,
    local_read_path,
    name_address,
)

_T = TypeVar("_T")


def is_local_fits_path(path: Any) -> bool:
    """True for the name of a file on disk: no URL, no VOSpace path."""
    return (
        isinstance(path, str)
        and path != ""
        and not has_url_scheme(path)
        and not is_remote_read_url(path)
    )


def missing_file_error(path: Any) -> FITSFileNotFoundError | None:
    """``FileNotFoundError`` for a local path that does not exist, else ``None``."""
    if not is_local_fits_path(path):
        return None
    if os.path.exists(local_read_path(path)):
        return None
    return FITSFileNotFoundError(f"FITS file not found: {path}")


def format_error(path: Any, hdu: Any = None) -> FITSFormatError | None:
    """:class:`FITSFormatError` when a local ``path`` is not readable FITS.

    Run only after a native call failed: an empty file, one that does not
    start with ``SIMPLE``, or one that ends inside a header or data unit
    (:class:`TruncatedFITSError`) is reported as such instead of the
    text of the native error. A truncation past an integer ``hdu`` is not blamed for a
    failure on that HDU. A file compressed as a whole in a format that _native
    cannot decompress (zip, pack, LZH) is named as such. Returns ``None``
    when the file looks fine, is compressed in a format that _native decompresses
    (the probe does not decompress), is remote, or cannot be opened.
    """
    if not is_local_fits_path(path):
        return None
    from .._fits_structure import FitsStructureError, iter_fits_hdus

    base = local_read_path(path)
    shown = path if isinstance(path, FetchedCopy) else base
    if os.path.isdir(base):
        return FITSFormatError.for_path(shown, "is a directory, not a FITS file")
    try:
        with _posix.open_file(base) as handle:
            size = os.fstat(handle.fileno()).st_size
            head = handle.read(80)
            if size == 0:
                return FITSFormatError.for_path(
                    shown, "is empty (0 bytes), not a FITS file"
                )
            wrapper = wrapper_of(head)
            if wrapper in READABLE:
                return None
            if wrapper is not None:
                return FITSFormatError.for_path(
                    shown,
                    f"is {wrapper}-compressed as a whole, which torchfits cannot "
                    "read; decompress it first",
                )
            if not head.startswith(b"SIMPLE  ="):
                return FITSFormatError.for_path(
                    shown,
                    "is not a FITS file: it does not start with a 'SIMPLE  =' card "
                    f"(first bytes: {head[:20]!r})",
                )
            handle.seek(0)
            walked = 0
            try:
                for extent in iter_fits_hdus(handle, size):
                    walked = extent.index + 1
            except FitsStructureError as exc:
                if isinstance(hdu, int) and not isinstance(hdu, bool) and hdu < walked:
                    return None  # the requested HDU is intact
                text = str(exc)
                if "truncated" in text or "ends before" in text:
                    error = TruncatedFITSError.for_path(
                        shown,
                        f"is truncated ({text}; the file has {size} bytes): it is "
                        "shorter than its headers declare, usually an interrupted "
                        "download or copy; fetch or copy it again",
                    )
                    error.hdu = walked
                    return error
                return FITSFormatError.for_path(
                    shown, f"has an invalid FITS header ({text})"
                )
    except OSError:
        return None
    return None


def require_existing_file(path: Any) -> None:
    """Raise ``FileNotFoundError`` when a local ``path`` does not exist."""
    error = missing_file_error(path)
    if error is not None:
        raise error


def count_hdus(path: str) -> int | None:
    """HDU count of a local file, or ``None`` when it cannot be read."""
    if not is_local_fits_path(path):
        return None
    try:
        from .. import _core_api

        return int(_core_api.read_num_hdus(path))
    except Exception:
        # Diagnostic only (it sizes an error message): an unreadable file
        # has no count, and the caller's own error is the one raised.
        return None


def raise_hdu_index_error(path: str, hdu: int) -> NoReturn:
    """Raise the standard error for an integer ``hdu`` that is not in ``path``.

    A negative index is wrong for every file, so it is reported without
    first checking that ``path`` exists (an argument error comes first).
    """
    if hdu >= 0:
        require_existing_file(path)
    raise HDUNotFoundError.for_request(path, hdu, count_hdus(path))


_TABLE_TYPES = frozenset({"BINARY_TABLE", "ASCII_TABLE"})


def hdu_kind_error(path: Any, hdu: Any, expected: str) -> HDUTypeError | None:
    """:class:`HDUTypeError` when ``hdu`` of ``path`` is not an ``expected`` HDU.

    ``expected`` is ``"table"`` or ``"image"``. Run only after a call that
    needs that kind failed; returns ``None`` when the HDU is the expected
    kind or its type cannot be read (the caller re-raises its own error).
    """
    if isinstance(hdu, bool) or not isinstance(path, str):
        return None
    try:
        from .. import _core_api

        if isinstance(hdu, int):
            index = hdu
        elif isinstance(hdu, str) and hdu.strip().lower() != "auto":
            from .hdu_api import _resolve_hdu_index, autodetect_hdu

            index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
        else:
            return None
        actual = str(_core_api.read_hdu_type(path, index))
    except Exception:
        return None
    is_table = actual in _TABLE_TYPES
    if expected == "table" and not is_table and actual != "UNKNOWN":
        hint = (
            f"read it with torchfits.read(path, hdu={index}), or pass the index or "
            "EXTNAME of a table HDU (torchfits info lists them)"
        )
    elif expected == "image" and is_table:
        hint = (
            f"read it with torchfits.table.read(path, hdu={index}) or "
            f"torchfits.read(path, hdu={index}) without mode='image'"
        )
    else:
        return None
    label: Any = hdu if isinstance(hdu, int) else f"{index} ({hdu!r})"
    return HDUTypeError.for_hdu(path, label, actual, expected, hint=hint)


def no_image_error(path: str, hdu: Any, axes: int) -> HDUTypeError | None:
    """:class:`HDUTypeError` when the array of ``hdu`` has fewer than ``axes`` axes.

    A ``.fits.fz`` file begins with an empty HDU, so the message says where the
    first image is. ``None`` when the HDU has enough axes or cannot be read.
    """
    from .. import _core_api
    from .hdu_api import autodetect_hdu

    try:
        found = len(_core_api.read_shape(path, hdu)[1])
    except Exception:
        return None
    if found >= axes:
        return None
    hint = ""
    try:
        image = autodetect_hdu(path)
        if len(_core_api.read_shape(path, image)[1]) >= axes:
            hint = f"the first image is in HDU {image}: pass hdu={image}"
    except Exception:
        pass  # no image in this file
    if found == 0:
        return HDUTypeError.for_hdu(path, hdu, "empty", "image", hint=hint)
    return HDUTypeError.for_hdu(
        path, hdu, "an array with one axis", "an image with two axes", hint=hint
    )


def unknown_columns_error(
    path: Any, hdu: Any, columns: Any
) -> UnknownColumnError | None:
    """:class:`UnknownColumnError` when ``columns`` names a column the table lacks.

    Run only after a projected read failed; ``None`` when every name exists
    or the table's columns cannot be listed.
    """
    if not is_local_fits_path(path) or isinstance(hdu, (bool, list, tuple)):
        return None
    try:
        from .. import _core_api
        from .hdu_api import _resolve_hdu_index, autodetect_hdu

        index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
        names = [str(n) for n in _core_api.read_colnames(path, index)]
    except Exception:
        return None
    missing = [str(c) for c in columns if str(c) not in names]
    if not missing:
        return None
    return UnknownColumnError.for_names(missing, names, path=path, hdu=index)


def raise_lookup_failure(
    path: Any, hdu: Any, exc: BaseException, *, expect: str | None = None
) -> None:
    """From an ``except`` block: re-raise a lookup failure with its own type.

    Raises ``FileNotFoundError`` when ``path`` is a missing local file, and
    :class:`HDUNotFoundError` when ``hdu`` (index or EXTNAME) is verifiably
    absent. Returns normally when neither holds, so the caller re-raises the
    original exception. Remote paths are never probed.
    """
    if isinstance(exc, (HDUNotFoundError, FileNotFoundError)):
        return
    if isinstance(exc, FITSPermissionError):
        raise exc  # as it is, and not as the RuntimeError of the caller
    # Only the native layer's error types can hide a lookup failure; a
    # TypeError/ValueError is an argument error and keeps its type.
    if not isinstance(exc, (RuntimeError, OSError)):
        return
    if not is_local_fits_path(path):
        return
    error = missing_file_error(path)
    if error is None and "(os error 2)" in str(exc):
        # It was not there, and another program has written it since.
        error = FITSFileNotFoundError(f"FITS file not found: {path}")
    if error is not None:
        raise error from exc
    if isinstance(exc, FITSFormatError) and not isinstance(exc, TruncatedFITSError):
        return
    format_problem = format_error(path, hdu)
    if format_problem is not None:
        raise format_problem from exc
    if isinstance(exc, TruncatedFITSError):  # a file that is packed as a whole
        shown = str(path_text(path))
        name_address(exc, path, shown)
        if shown not in str(exc):
            raise TruncatedFITSError.for_path(path, f"is incomplete ({exc})") from exc
        exc.path = shown
        raise exc
    if expect is not None and not isinstance(exc, HDUTypeError):
        kind_problem = hdu_kind_error(path, hdu, expect)
        if kind_problem is not None:
            raise kind_problem from exc
    if isinstance(hdu, bool):
        return
    if isinstance(hdu, int):
        n_hdus = count_hdus(path)
        if hdu < 0 or (n_hdus is not None and hdu >= n_hdus):
            raise HDUNotFoundError.for_request(path, hdu, n_hdus) from exc
        return
    if isinstance(hdu, str) and hdu.strip().lower() != "auto":
        from .hdu_api import _resolve_hdu_index, autodetect_hdu

        try:
            _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
        except HDUNotFoundError as lookup:
            raise lookup from exc
        except Exception:
            return  # the re-check failed too: the caller re-raises *exc*


def call_with_lookup(
    path: Any,
    hdu: Any,
    func: Callable[..., _T],
    *args: Any,
    expect: str | None = None,
) -> _T:
    """``func(*args)``, translating a lookup failure via :func:`raise_lookup_failure`.

    ``expect="table"`` / ``"image"`` also reports an HDU of the other kind as
    :class:`HDUTypeError`.
    """
    try:
        return func(*args)
    except Exception as exc:
        raise_lookup_failure(path, hdu, exc, expect=expect)
        raise


def resolve_hdu_name(path: str, name: str) -> int:
    """Native EXTNAME/HDUNAME lookup with typed missing-file / missing-HDU errors."""
    return int(call_with_lookup(path, name, _native.find_hdu, path, name))


def raise_lookup_failures(path: Any, hdus: Any, exc: BaseException) -> None:
    """:func:`raise_lookup_failure` for each of several requested HDUs."""
    for hdu in hdus:
        raise_lookup_failure(path, hdu, exc)
