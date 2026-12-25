"""HDU/header access helpers for root FITS I/O."""

from __future__ import annotations

import os
from typing import Any, Callable, Union

from bolide import _native

from .. import _core_api
from ..hdu import Card, HDUList, Header
from ..header_parser import fast_parse_header
from .._errors import (
    FITSFileNotFoundError,
    FITSFormatError,
    HDUNotFoundError,
    KeywordNotFoundError,
    path_text,
)
from ._hdu_lookup import (
    call_with_lookup,
    raise_hdu_index_error,
    require_existing_file,
)
from .paths import (
    coerce_fits_path,
    fetch_whole,
    guard_fits_path,
    local_read_path,
)

# Whether a name is the path of a local file and nothing else. The functions
# below ask for what they need at once then, and go the long way for all other
# names, for HDUs without a number, and to find out what was wrong.
is_plain = _native.is_plain


def localize_metadata(path: Any, hdu: Any = None) -> tuple[Any, Any]:
    """Serve a header-only read of a remote URL from ranged header fetches.

    See :func:`remote_partial.localize_metadata`; local paths return at once
    without importing the remote machinery.
    """
    from .paths import is_remote_read_url

    if not is_remote_read_url(path):
        return path, hdu
    from .remote_partial import localize_metadata as _localize

    return _localize(path, hdu)


def header_with_comments(text: str) -> Header:
    """The header that read(return_header=True) returns: read_header's values,
    and the comment of each card as ``KEY_COMMENT``.
    """
    return Header(fast_parse_header(text))


def autodetect_hdu(path: str) -> int:
    """Return the first HDU with payload, preferring image/compressed-image HDUs."""
    # No HDU with data is no error: the first one says so.
    return _core_api.first_with_data(coerce_fits_path(path)) or 0


def open_hdulist(path: str, mode: str = "r", *, inherit: bool = False) -> HDUList:
    """Open a FITS file for reading/writing."""
    path = coerce_fits_path(path)
    path = guard_fits_path(path)
    if mode == "r":
        # An HDUList reads its HDUs through one open file handle, so it cannot
        # fetch byte ranges on demand.
        path = fetch_whole(path)
    if mode == "r" and not os.path.exists(local_read_path(path)):
        raise FITSFileNotFoundError(f"FITS file not found: {path}")

    try:
        return HDUList.fromfile(path, mode, inherit=inherit)
    except PermissionError:
        raise PermissionError(f"Permission denied accessing file: {path}")
    except (ValueError, FileNotFoundError, KeyError, FITSFormatError):
        # Argument errors (unsupported mode=, bad path) keep their type.
        raise
    except Exception as exc:
        prefix = f"Failed to open FITS file '{path_text(path)}'"
        if isinstance(exc, RuntimeError) and str(exc).startswith(prefix):
            raise  # HDUList.fromfile already said it; do not repeat the prefix
        raise RuntimeError(f"{prefix}: {exc}") from exc


def _resolve_hdu_index(
    path: str,
    hdu: Union[int, str, None],
    *,
    autodetect_hdu: Callable[[str], int],
) -> int:
    """Resolve ``hdu`` to a 0-based index (supports ``None`` / ``\"auto\"`` / EXTNAME)."""
    path = coerce_fits_path(path)
    guard_fits_path(path)
    if hdu is None or (isinstance(hdu, str) and hdu.strip().lower() == "auto"):
        return int(call_with_lookup(path, None, autodetect_hdu, path))
    if isinstance(hdu, int):
        # A negative index is never valid: say so up front, with the same
        # HDUNotFoundError every route raises for an index past the end.
        if hdu < 0:
            raise_hdu_index_error(path, hdu)
        return int(hdu)
    if not isinstance(hdu, str):
        raise TypeError(f"hdu must be int, str, None, or 'auto', got {type(hdu)!r}")

    try:
        return _core_api.find_hdu(path, hdu)
    except Exception:
        # A missing or unreadable file must not be reported as a missing HDU.
        require_existing_file(path)
        n_hdus = _core_api.read_num_hdus(path)
    raise HDUNotFoundError.for_request(path, hdu, n_hdus)


def read_nrows(path: str, hdu: Union[int, str, None] = 1) -> int:
    """Return table row count via CFITSIO ``fits_get_num_rows`` (no full header).

    Default ``hdu=1`` (first extension). Raises if the HDU is not a table.
    """
    if type(hdu) is int and is_plain(path):
        try:
            return _native.read_nrows(path, hdu)
        except Exception:
            pass  # the long way says what is wrong
    path = coerce_fits_path(path)
    path, hdu = localize_metadata(path, hdu)
    hdu_index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
    return call_with_lookup(
        path, hdu_index, _core_api.read_nrows, path, hdu_index, expect="table"
    )


def read_keys(
    path: str,
    keys: list[str] | tuple[str, ...],
    hdu: Union[int, str, None] = 0,
) -> dict[str, Any]:
    """Read named header keywords as read_header gives them (no full parse).

    Missing keys raise ``KeywordNotFoundError`` (also a ``RuntimeError``).
    Default ``hdu=0`` matches ``read_header``.
    """
    if type(hdu) is int and type(keys) is list and keys and is_plain(path):
        try:
            return _native.read_keys(path, hdu, keys)
        except Exception:
            pass  # the long way says what is wrong
    if not keys:
        raise ValueError("keys must be a non-empty sequence of keyword names")
    path = coerce_fits_path(path)
    path, hdu = localize_metadata(path, hdu)
    key_list = [str(k) for k in keys]
    hdu_index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
    try:
        return call_with_lookup(
            path, hdu_index, _core_api.read_keys, path, hdu_index, key_list
        )
    except RuntimeError as exc:
        if isinstance(exc, (HDUNotFoundError, FITSFormatError)):
            raise
        missing_error = _missing_keywords_error(path, hdu_index, key_list)
        if missing_error is None:
            raise
        raise missing_error from exc


def _missing_keywords_error(
    path: str, hdu_index: int, keys: list[str]
) -> KeywordNotFoundError | None:
    """Re-check a failed ``read_keys``: which of ``keys`` are absent, if any."""
    try:
        found = _core_api.read_keys(path, hdu_index, keys, missing_ok=True)
        cards = _core_api.read_header_dict(path, hdu_index)
    except Exception:
        return None  # diagnostic only: the caller re-raises its own error
    present = {str(k).upper() for k in found}
    missing = [k for k in keys if k.upper() not in present]
    if not missing:
        return None
    error = KeywordNotFoundError.for_keys(
        missing,
        [card[0] for card in cards],
        path=path,
        hdu=hdu_index,
        hint="read the header (torchfits.read_header) and use header.get(key) "
        "for an optional keyword",
    )
    return error


def read_shape(
    path: str, hdu: Union[int, str, None] = 0
) -> tuple[int, tuple[int, ...]]:
    """Return ``(bitpix, shape)`` via CFITSIO image params (no full header).

    ``shape`` is torch / row-major order (reversed NAXISn). Default ``hdu=0``.
    """
    if type(hdu) is int and is_plain(path):
        try:
            return _native.read_shape(path, hdu)
        except Exception:
            pass  # the long way says what is wrong
    path = coerce_fits_path(path)
    path, hdu = localize_metadata(path, hdu)
    hdu_index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
    try:
        return call_with_lookup(
            path, hdu_index, _core_api.read_shape, path, hdu_index, expect="image"
        )
    except RuntimeError as exc:
        if hdu_index != 0 or "GROUPS=T" not in str(exc):
            raise
    # A random-groups primary: the shape of RandomGroups.data.
    from .._hdu.groups import groups_geometry

    geometry = groups_geometry(get_header(path, 0, autodetect_hdu=autodetect_hdu))
    return geometry.bitpix, geometry.shape


def read_hdu_type(path: str, hdu: Union[int, str, None] = 0) -> str:
    """Return HDU type string (``IMAGE`` / ``BINARY_TABLE`` / …) without full header.

    A random-groups primary (``GROUPS = T``, ``NAXIS1 = 0``) is
    ``RANDOM_GROUPS``.
    """
    if type(hdu) is int and is_plain(path):
        try:
            return _native.read_hdu_type(path, hdu)
        except Exception:
            pass  # the long way says what is wrong
    path = coerce_fits_path(path)
    path, hdu = localize_metadata(path, hdu)
    hdu_index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
    return call_with_lookup(path, hdu_index, _core_api.read_hdu_type, path, hdu_index)


def read_num_hdus(path: str) -> int:
    """Return number of HDUs in the file (one open; no header dump)."""
    if is_plain(path):
        try:
            return _native.read_num_hdus(path)
        except Exception:
            pass  # the long way says what is wrong
    path = coerce_fits_path(path)
    path, _ = localize_metadata(path)
    guard_fits_path(path)
    return call_with_lookup(path, None, _core_api.read_num_hdus, path)


def read_colnames(path: str, hdu: Union[int, str, None] = 1) -> list[str]:
    """Return table column names (TTYPEn) without materializing the full header."""
    if type(hdu) is int and is_plain(path):
        try:
            return _native.read_colnames(path, hdu)
        except Exception:
            pass  # the long way says what is wrong
    path = coerce_fits_path(path)
    path, hdu = localize_metadata(path, hdu)
    hdu_index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
    return call_with_lookup(
        path, hdu_index, _core_api.read_colnames, path, hdu_index, expect="table"
    )


def read_extname(path: str, hdu: Union[int, str, None] = 0) -> str | None:
    """Return EXTNAME for an HDU, or None if absent."""
    path = coerce_fits_path(path)
    path, hdu = localize_metadata(path, hdu)
    hdu_index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
    # missing_ok: an HDU without EXTNAME is the common case (most primaries),
    # so it must not go through an exception and the lookup re-check.
    values = call_with_lookup(
        path, hdu_index, _core_api.read_keys, path, hdu_index, ["EXTNAME"], True
    )
    return values.get("EXTNAME")


def read_table_info(path: str, hdu: Union[int, str, None] = 1) -> dict[str, Any]:
    """One-open table metadata: ``nrows``, ``colnames``, ``tforms``."""
    if type(hdu) is int and is_plain(path):
        try:
            return _native.read_table_info(path, hdu)
        except Exception:
            pass  # the long way says what is wrong
    path = coerce_fits_path(path)
    path, hdu = localize_metadata(path, hdu)
    hdu_index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
    return call_with_lookup(
        path, hdu_index, _core_api.read_table_info, path, hdu_index, expect="table"
    )


def get_header(
    path: str,
    hdu: Union[int, str, None] = None,
    *,
    autodetect_hdu: Callable[[str], int],
) -> Header:
    """Get the header of a FITS file."""
    if type(hdu) is int and is_plain(path):
        try:
            return _native.read_header(path, hdu, Header, Card)
        except Exception:
            pass  # the long way says what is wrong
    path = coerce_fits_path(path)
    path, hdu = localize_metadata(path, hdu)
    if isinstance(hdu, str) and hdu.strip().lower() != "auto":
        # The name is looked up in the file that the header is read from,
        # because another program can replace the file at any time.
        try:
            return _core_api.read_header(path, hdu)
        except (RuntimeError, OSError, ValueError):
            pass  # the way by number says what is wrong
    hdu_index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)

    def read(path: str, hdu_index: int) -> Header:
        try:
            return _core_api.read_header(path, hdu_index)
        except RuntimeError as exc:
            # The documented error for a file that cannot be read.
            raise OSError(str(exc)) from exc

    return call_with_lookup(path, hdu_index, read, path, hdu_index)
