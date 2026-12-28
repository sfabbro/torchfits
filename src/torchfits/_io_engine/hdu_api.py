"""HDU/header access helpers for root FITS I/O."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, Callable, TypeVar, TypeGuard

from torchfits import _native

from .. import _core_api
from ..hdu import Card, HDUList, Header
from .._hdu.header import _COMMENTARY_KEYS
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
from .one_version import of_one_version
from .paths import (
    coerce_fits_path,
    fetch_whole,
    guard_fits_path,
    local_read_path,
)
from .which_hdu import is_auto, which_hdu, whole_file

# Whether a name is the path of a local file and nothing else. The functions
# below ask for what they need at once then, and go the long way for all other
# names, for the first HDU with data, and to find out what was wrong.
is_plain = _native.is_plain

_T = TypeVar("_T")


def _is_exact(hdu: Any) -> TypeGuard[int | str]:
    """Whether this is the number or the name of an HDU, and does not ask for the first
    one with data."""
    return type(hdu) is int or type(hdu) is str and hdu.strip().lower() != "auto"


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
    """The header that read(return_header=True) returns: the cards of
    read_header, with the comment of the card that a keyword shows as
    ``KEY_COMMENT``.
    """
    cards: list[Card] = []
    # The comment of the last line of COMMENT and HISTORY, which almost none has.
    of_lines: dict[str, str] = {}
    seen = set()
    for card in _native.parse_header(text, Card, {}):
        key, value, comment = card
        if key in _COMMENTARY_KEYS:
            of_lines[key] = comment
        elif key not in seen:
            seen.add(key)
            if comment:
                cards.append(Card(key, value))
                card = Card(f"{key}_COMMENT", comment)
        cards.append(card)
    cards += (Card(f"{key}_COMMENT", last) for key, last in of_lines.items() if last)
    return Header._from_cards(cards)


def autodetect_hdu(path: str) -> int:
    """Return the first HDU with payload, preferring image/compressed-image HDUs."""
    # No HDU with data is no error: the first one says so.
    return _core_api.first_with_data(coerce_fits_path(path)) or 0


def open_hdulist(path: str, mode: str = "r", *, inherit: bool = False) -> HDUList:
    """Open a FITS file for reading/writing."""
    path = guard_fits_path(whole_file(coerce_fits_path(path), "open"))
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
    hdu: int | str | tuple[str, int] | None,
    *,
    autodetect_hdu: Callable[[str], int],
) -> int:
    """Resolve ``hdu`` to a 0-based index (supports ``None`` / ``\"auto\"`` / EXTNAME)."""
    path = coerce_fits_path(path)
    guard_fits_path(path)
    if is_auto(hdu):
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


def _ask(path: Any, hdu: Any, ask: Callable[[str, int], _T], usual: int = 0) -> _T:
    """``ask(path, index)`` for the HDU with this name or number, in the version of the
    file in which it has this index. *usual* is the default of the caller's ``hdu=``."""
    path, hdu = which_hdu(coerce_fits_path(path), hdu, usual)
    path, hdu = localize_metadata(path, hdu)

    def find_and_ask() -> _T:
        return ask(path, _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu))

    return of_one_version(path, find_and_ask)


def read_nrows(path: str, hdu: int | str | tuple[str, int] | None = 1) -> int:
    """Return table row count (no full header).

    Default ``hdu=1`` (first extension). Raises if the HDU is not a table.
    """
    if is_plain(path) and _is_exact(hdu):
        try:
            return _native.read_nrows(path, hdu)
        except Exception:
            pass  # the long way says what is wrong

    def ask(path: str, index: int) -> int:
        read = _core_api.read_nrows
        return call_with_lookup(path, index, read, path, index, expect="table")

    return _ask(path, hdu, ask, usual=1)


def read_keys(
    path: str,
    keys: list[str] | tuple[str, ...],
    hdu: int | str | tuple[str, int] | None = 0,
) -> dict[str, Any]:
    """Read named header keywords as read_header gives them (no full parse).

    Missing keys raise ``KeywordNotFoundError`` (also a ``RuntimeError``).
    Default ``hdu=0`` matches ``read_header``.
    """
    if is_plain(path) and _is_exact(hdu) and type(keys) is list and keys:
        try:
            return _native.read_keys(path, hdu, keys)
        except Exception:
            pass  # the long way says what is wrong
    if not keys:
        raise ValueError("keys must be a non-empty sequence of keyword names")
    names = [str(k) for k in keys]

    def ask(path: str, index: int) -> dict[str, Any]:
        try:
            return call_with_lookup(
                path, index, _core_api.read_keys, path, index, names
            )
        except RuntimeError as exc:
            if isinstance(exc, (HDUNotFoundError, FITSFormatError)):
                raise
            missing_error = _missing_keywords_error(path, index, names)
            if missing_error is None:
                raise
            raise missing_error from exc

    return _ask(path, hdu, ask)


def read_keys_of_files(
    paths: Sequence[str], keys: Sequence[str], hdu: Any = 0
) -> list[dict[str, Any]]:
    """What :func:`read_keys` gives for each of many files, which are read at the same
    time if all of them are plain local files."""
    if _is_exact(hdu) and all(map(is_plain, paths)):
        found = _native.read_keys_of_files(paths, hdu, keys)
        if found is not None:
            return found
        # One of them is wrong, and its own read says why.
    return [read_keys(path, list(keys), hdu) for path in paths]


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
    path: str, hdu: int | str | tuple[str, int] | None = 0
) -> tuple[int, tuple[int, ...]]:
    """Return ``(bitpix, shape)`` (no full header).

    ``shape`` is torch / row-major order (reversed NAXISn). Default ``hdu=0``.
    """
    if is_plain(path) and _is_exact(hdu):
        try:
            return _native.read_shape(path, hdu)
        except Exception:
            pass  # the long way says what is wrong
    return _ask(path, hdu, _shape_of)


def _shape_of(path: str, index: int) -> tuple[int, tuple[int, ...]]:
    try:
        return call_with_lookup(
            path, index, _core_api.read_shape, path, index, expect="image"
        )
    except RuntimeError as exc:
        if index != 0 or "GROUPS=T" not in str(exc):
            raise
    # A random-groups primary: the shape of RandomGroups.data.
    from .._hdu.groups_header import groups_geometry

    geometry = groups_geometry(get_header(path, 0, autodetect_hdu=autodetect_hdu))
    return geometry.bitpix, geometry.shape


def read_hdu_type(path: str, hdu: int | str | tuple[str, int] | None = 0) -> str:
    """Return HDU type string (``IMAGE`` / ``BINARY_TABLE`` / …) without full header.

    A random-groups primary (``GROUPS = T``, ``NAXIS1 = 0``) is
    ``RANDOM_GROUPS``.
    """
    if is_plain(path) and _is_exact(hdu):
        try:
            return _native.read_hdu_type(path, hdu)
        except Exception:
            pass  # the long way says what is wrong

    def ask(path: str, index: int) -> str:
        return call_with_lookup(path, index, _core_api.read_hdu_type, path, index)

    return _ask(path, hdu, ask)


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


def read_colnames(path: str, hdu: int | str | tuple[str, int] | None = 1) -> list[str]:
    """Return table column names (TTYPEn) without materializing the full header."""
    if is_plain(path) and _is_exact(hdu):
        try:
            return _native.read_colnames(path, hdu)
        except Exception:
            pass  # the long way says what is wrong

    def ask(path: str, index: int) -> list[str]:
        read = _core_api.read_colnames
        return call_with_lookup(path, index, read, path, index, expect="table")

    return _ask(path, hdu, ask, usual=1)


def read_extname(path: str, hdu: int | str | tuple[str, int] | None = 0) -> str | None:
    """Return EXTNAME for an HDU, or None if absent."""
    if is_plain(path) and _is_exact(hdu):
        try:
            return _native.read_keys(path, hdu, ["EXTNAME"], True).get("EXTNAME")
        except Exception:
            pass  # the long way says what is wrong

    def ask(path: str, index: int) -> str | None:
        # missing_ok: an HDU without EXTNAME is the common case (most primaries),
        # so it must not go through an exception and the lookup re-check.
        values = call_with_lookup(
            path, index, _core_api.read_keys, path, index, ["EXTNAME"], True
        )
        return values.get("EXTNAME")

    return _ask(path, hdu, ask)


def read_table_info(
    path: str, hdu: int | str | tuple[str, int] | None = 1
) -> dict[str, Any]:
    """One-open table metadata: ``nrows``, ``colnames``, ``tforms``."""
    if is_plain(path) and _is_exact(hdu):
        try:
            return _native.read_table_info(path, hdu)
        except Exception:
            pass  # the long way says what is wrong

    def ask(path: str, index: int) -> dict[str, Any]:
        read = _core_api.read_table_info
        return call_with_lookup(path, index, read, path, index, expect="table")

    return _ask(path, hdu, ask, usual=1)


def get_header(
    path: str,
    hdu: int | str | tuple[str, int] | None = None,
    *,
    autodetect_hdu: Callable[[str], int],
) -> Header:
    """Get the header of a FITS file."""
    if is_plain(path) and _is_exact(hdu):
        try:
            header: Header = _native.read_header(path, hdu, Header, Card)
            return header
        except Exception:
            pass  # the long way says what is wrong
    path, hdu = which_hdu(coerce_fits_path(path), hdu)
    path, hdu = localize_metadata(path, hdu)

    def read(path: str, index: int) -> Header:
        try:
            return _core_api.read_header(path, index)
        except RuntimeError as exc:
            # The documented error for a file that cannot be read.
            raise OSError(str(exc)) from exc

    def find_and_read() -> Header:
        index = _resolve_hdu_index(path, hdu, autodetect_hdu=autodetect_hdu)
        return call_with_lookup(path, index, read, path, index)

    return of_one_version(path, find_and_read)
